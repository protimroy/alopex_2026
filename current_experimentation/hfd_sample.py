"""Manual calibration of 16-example JVP prior learning, full batch128 updates."""
import argparse
import copy
import gc
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import time
from types import SimpleNamespace
import torch
import hfd_half as half
import hfd_fair as fair
import hfd_graph as graph
from hfd_sample_core import SampleGraphHFDOptimizer,decode_and_learn,measurement_cache
from hfd_half_core import HalfGraphHFDOptimizer,HalfTransport

g=fair.g
BASE_IDENTITY=half.identity
BASE_MAKE=fair.make
CAL_SEEDS=[1519,1520]
CAL_EPOCHS=20


def identity():
    value=BASE_IDENTITY()
    value['sources'].update({n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()
                            for n in ['hfd_sample.py','hfd_sample_core.py']})
    value.update(backend='hfd_jp_sample16_experimental',measurement_examples=16,training_examples=128,
                 sampling='uniform without replacement, independent RNG, fresh each step',
                 calibration={'seeds':CAL_SEEDS,'epochs':CAL_EPOCHS,'maximum_degradation_vs_full_hfd_pp':1.0},
                 estimator='biased learned credit predictor; unbiased subsample mean of current minibatch prior measurement only')
    return value


def make(method,model,seed=1519):
    if method=='hfd_graph':return SampleGraphHFDOptimizer(model,g.base.EXPECTED,seed)
    if method=='hfd_previous':return HalfGraphHFDOptimizer(model,g.base.EXPECTED,seed)
    return BASE_MAKE(method,model,seed)


def provenance():
    path=g.s.ROOT/'hfd_half_results/audit.json'
    record=json.loads(path.read_text())
    expected=BASE_IDENTITY()
    if not torch.cuda.is_available():expected['gpu']=record['identity']['gpu']
    assert record['passed'] and record['identity']==expected,'Full-batch FP16 audit is stale or failed'
    for n,h in record['identity']['sources'].items():
        assert hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()==h,n
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check():
    g.base.verify_frozen();provenance();torch.set_num_threads(2);torch.manual_seed(1519)
    model=g.c.ResidualMLP(32,3);model.requires_grad_(False)
    cfg={**g.base.EXPECTED,'rank':4}
    credit=g.c.SparseForwardCredit(model,cfg,1519)
    for p in credit.priors:p.normal_()
    cache=g.c.primal_cache(model,torch.randn(4,3072),torch.tensor([0,1,2,3]))
    directions=credit.directions(4);measurements=[torch.randn(4,4,10) for _ in directions]
    expected=[cache['head_ln'][1]*(cache['lossgrad']@p.T) for p in credit.priors]
    original=[p.clone() for p in credit.priors];full=copy.deepcopy(credit)
    with g.c.forward_only_guard():
        ref=full.decode(cache,directions,measurements)
        candidate=copy.deepcopy(credit)
        got=decode_and_learn(candidate,cache,directions,measurements,torch.arange(4))
        assert all(torch.equal(a,b) for a,b in zip(ref,got))
        assert all(torch.equal(a,b) for a,b in zip(full.priors,candidate.priors))
        updates=[]
        for subset in itertools.combinations(range(4),2):
            indices=torch.tensor(subset);candidate=copy.deepcopy(credit)
            got=decode_and_learn(candidate,cache,directions,[m[indices] for m in measurements],indices)
            assert all(torch.equal(a,b) for a,b in zip(expected,got)),'Current measurements leaked into prediction'
            updates.append([p-o for p,o in zip(candidate.priors,original)])
        for i in range(len(original)):
            torch.testing.assert_close(torch.stack([u[i] for u in updates]).mean(0),full.priors[i]-original[i],atol=1e-6,rtol=1e-5)
        sampled=measurement_cache(cache,torch.tensor([0,2]))
        assert sampled['logits'].shape[0]==2 and cache['logits'].shape[0]==4
    print('PASS: full-sample equivalence, old-prior decoding for all examples, exhaustive unbiased subset-mean check and guard.')


def audit_case(measurement_examples=16,checkpoint=None,steps=6):
    data=g.load_batches(batch=128,count=4);g.s.seed_all(1519)
    model=g.c.ResidualMLP(512,32).cuda()
    if checkpoint:model.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True)['model'])
    q=SampleGraphHFDOptimizer(model,g.base.EXPECTED,1519,measurement_examples=measurement_examples)
    e=SampleGraphHFDOptimizer(copy.deepcopy(model),g.base.EXPECTED,1519,measurement_examples=measurement_examples,replay=False)
    ref=HalfGraphHFDOptimizer(copy.deepcopy(model),g.base.EXPECTED,1519) if measurement_examples==128 else None
    state=g.s.digest(graph.state(q));rng=q.sample_rng.get_state().clone();direction_rng=q.credit.rng.get_state().clone()
    q.prepare(*data[0])
    assert g.s.digest(graph.state(q))==state
    assert torch.equal(q.sample_rng.get_state(),rng) and torch.equal(q.credit.rng.get_state(),direction_rng)
    sample_rng=torch.Generator(device='cuda').manual_seed(1519+314159)
    rows=[]
    with g.c.forward_only_guard():
        # Subset transport must equal selecting the same examples from full transport.
        x,y=data[0];cache=g.c.primal_cache(model,x,y);directions=q.credit.directions(128)
        q.credit.rng.set_state(direction_rng)
        indices=torch.arange(16,device='cuda')
        full=HalfTransport()(model,cache,directions)
        sub=HalfTransport()(model,measurement_cache(cache,indices),directions)
        measurement_errors=[g.s.comparison(a,b.index_select(0,indices)) for a,b in zip(sub,full)]
        assert max(r['relative_error'] for r in measurement_errors)<1e-4,measurement_errors
        del full,sub,cache
        for t in range(steps):
            x,y=data[t%len(data)];lr=[.001,.0004,0.,.0008][t%4]
            bq=g.flat(q.model.parameters());be=g.flat(e.model.parameters())
            q.step(x,y,lr);e.step(x,y,lr)
            expected=torch.randperm(128,device='cuda',generator=sample_rng)[:measurement_examples] if measurement_examples<128 else torch.arange(128,device='cuda')
            assert torch.equal(q.static_indices,expected) and torch.equal(q.static_indices,e.static_indices)
            assert torch.equal(q.credit.rng.get_state(),e.credit.rng.get_state())
            metrics={'update':g.s.comparison(g.flat(q.model.parameters())-bq,g.flat(e.model.parameters())-be),
                     'priors':g.s.comparison(g.flat(q.credit.priors),g.flat(e.credit.priors)),
                     'moments':g.s.comparison(g.flat(q.actuator.m+q.actuator.v),g.flat(e.actuator.m+e.actuator.v))}
            assert all(m['relative_error']<1e-4 for m in metrics.values()),metrics
            if ref:
                br=g.flat(ref.model.parameters());ref.step(x,y,lr)
                metrics['full_sample_anchor']=g.s.comparison(g.flat(q.model.parameters())-bq,g.flat(ref.model.parameters())-br)
                assert metrics['full_sample_anchor']['relative_error']<1e-4,metrics
            assert all(torch.isfinite(v).all() for v in graph.state(q))
            rows.append({'step':t+1,'indices':q.static_indices.cpu().tolist(),'metrics':metrics})
    return {'measurement_examples':measurement_examples,'rows':rows,'measurement_errors':measurement_errors,
            'capture_state_preserved':True,'sampling_sequence_verified':True,'forward_guard_active':True,
            'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint else None}


def audit():
    g.s.save('audit.json',{'identity':identity(),'passed':False,'status':'running'})
    source=provenance();cases=[]
    checkpoint=g.s.ROOT/'hfd_jp_fp32_depth_results/depth32_hfd_1523_final.pt'
    if not checkpoint.exists():raise FileNotFoundError(checkpoint)
    for n,ckpt in [(128,None),(16,None),(16,checkpoint)]:
        gc.collect();torch.cuda.empty_cache();cases.append(audit_case(n,ckpt))
    g.s.save('audit.json',{'identity':identity(),'passed':True,'cases':cases,'parent_audit_sha256':source,
        'scope':'Implementation correctness; subsampling is intentionally not required to match full-batch training trajectories'})
    print('PASS: subset transport, full-sample anchor, sampled graph/eager trajectories, fresh subsets, trained checkpoint.')


def require_audit():
    a=g.base.read('audit.json');assert a['passed'] and a['identity']==identity()
    assert a['parent_audit_sha256']==provenance()


def calibrate():
    require_audit();benchmark=g.base.read('benchmark.json');assert benchmark['identity']==identity()
    results=[]
    for seed in CAL_SEEDS:
        for method in ['hfd_previous','hfd_graph','adamw_graph']:
            name=f'calibration_{method}_{seed}.json';path=g.s.OUT/name
            if path.exists():
                result=json.loads(path.read_text());assert result['identity']==identity() and result['status']=='complete'
                results.append(result);continue
            gc.collect();torch.cuda.empty_cache();g.s.seed_all(seed)
            train,validation=g.s.loaders(seed,calibration=True)
            model=g.c.ResidualMLP(512,32).cuda();initial=g.s.digest(model.parameters());opt=make(method,model,seed)
            curve=[];step=0;first=None
            for epoch in range(1,CAL_EPOCHS+1):
                g.s.sync('cuda');start=time.perf_counter()
                for x,y in train:
                    if first is None:first=g.s.digest([x,y])
                    x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True);step+=1
                    logits=opt.step(x,y,g.c.cosine_lr(.001,step,CAL_EPOCHS*len(train)))
                    if not torch.isfinite(logits).all():raise FloatingPointError('Nonfinite calibration logits')
                g.s.sync('cuda');elapsed=time.perf_counter()-start
                metrics=g.s.evaluate(model,validation,'cuda')
                if not math.isfinite(metrics['loss']):raise FloatingPointError('Nonfinite calibration loss')
                curve.append({'epoch':epoch,'training_seconds':elapsed,**metrics})
                g.s.save(name.replace('.json','_progress.json'),{'identity':identity(),'curve':curve})
                print(method,seed,epoch,metrics,flush=True)
            result={'identity':identity(),'status':'complete','seed':seed,'method':method,'curve':curve,
                    'initial_sha256':initial,'first_batch_sha256':first,'accuracy':curve[-1]['accuracy']}
            g.s.save(name,result);results.append(result);del opt,model,train,validation,logits
    pairs=[]
    for seed in CAL_SEEDS:
        by={r['method']:r for r in results if r['seed']==seed}
        for key in ['initial_sha256','first_batch_sha256']:assert len({r[key] for r in by.values()})==1
        pairs.append({'seed':seed,'sample_degradation_pp':100*(by['hfd_previous']['accuracy']-by['hfd_graph']['accuracy']),
                      'sample_adamw_gap_pp':100*(by['adamw_graph']['accuracy']-by['hfd_graph']['accuracy'])})
    degradation=statistics.mean(p['sample_degradation_pp'] for p in pairs)
    passed=degradation<=1.0 and benchmark['speedup_vs_previous']>1.0
    g.s.save('calibration.json',{'identity':identity(),'runs':results,'pairs':pairs,'mean_degradation_pp':degradation,
        'benchmark_sha256':hashlib.sha256((g.s.OUT/'benchmark.json').read_bytes()).hexdigest(),
        'passed':passed,'gate':'Mean degradation <=1 pp versus full-batch FP16 HFD and faster full-step median. This is not the final <=5 pp AdamW criterion.',
        'official_test_used':False})
    print('Calibration gate:',passed,'mean degradation pp:',degradation)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['check','audit','benchmark','calibrate','train'])
    parser.add_argument('--steps',type=int,default=50);args=parser.parse_args()
    if args.steps<1:parser.error('--steps must be positive')
    g.base.verify_frozen();g.c.TANGENT_DTYPE=torch.float32
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    g.s.OUT=g.s.ROOT/'hfd_sample_results';g.s.OUT.mkdir(exist_ok=True)
    try:
        if args.command=='check':check();return
        if not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU required')
        if args.command=='audit':audit()
        elif args.command=='calibrate':calibrate()
        elif args.command=='benchmark':
            half.identity=identity;half.make=make;half.require_audit=require_audit;half.benchmark(args)
        else:
            require_audit();cal=g.base.read('calibration.json')
            assert cal['identity']==identity() and cal['passed'],'Calibration gate has not passed'
            assert cal['benchmark_sha256']==hashlib.sha256((g.s.OUT/'benchmark.json').read_bytes()).hexdigest(),'Recompute calibration summary after changing benchmark'
            assert g.base.read('benchmark.json')['best_hfd']=='hfd_graph','Sampled implementation did not win timing'
            fair.identity=identity;fair.make=make;fair.require_audit=require_audit;fair.train()
    except Exception as exc:
        g.s.save(args.command+'_failure.json',{'identity':identity(),'error':str(exc),'type':type(exc).__name__});raise


if __name__=='__main__':main()
