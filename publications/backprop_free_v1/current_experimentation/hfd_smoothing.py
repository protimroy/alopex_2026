"""Prior-rate experiment: frozen-weight noise audit then forward-only calibration."""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import statistics
import time
import torch
from torch.utils.data import DataLoader
import hfd_batched as backend
from hfd_batched_core import BatchedGraphHFDOptimizer,batched_gradients_and_learn
from hfd_tiles_core import TileTransport
from hfd_adamw_systems import AdamWSystem  # Explicit reverse-mode baseline only.

g=backend.g
RATES=[1.,.25]
SEEDS=[1519,1520]
POINTS=[0,32,128,512]


def identity():
    r=backend.identity();r['sources']['hfd_smoothing.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for name in ['hfd_prior_diagnostic.py','hfd_prior_oracle.py']:
        r['sources'][name]=hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    r.update(experiment='prior_smoothing_025',rates=RATES,seeds=SEEDS,epochs=20,
             frozen_epochs=[5,20],frozen_steps=512,frozen_points=POINTS,
             success_criterion='Calibration mean improvement >=0.5 pp over eta1 and neither seed worsens; final AdamW 5 pp criterion unchanged',
             official_test_used=False)
    return r


def provenance():
    p=g.s.ROOT/'hfd_batched_results/audit.json';a=json.loads(p.read_text());expected=backend.identity()
    if not torch.cuda.is_available():expected['gpu']=a['identity']['gpu']
    assert a['passed'] and a['identity']==expected
    for n,h in a['identity']['sources'].items():
        assert hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()==h,n
    assert a['parent_audit_sha256']==backend.provenance()
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make(model,seed,rate,replay=True):
    return BatchedGraphHFDOptimizer(model,{**g.base.EXPECTED,'prior_rate':rate},seed,replay=replay)


def local_check(device):
    torch.manual_seed(1519);model=g.c.ResidualMLP(32,3).to(device).requires_grad_(False)
    cache=g.c.primal_cache(model,torch.randn(7,3072,device=device),torch.arange(7,device=device))
    cfg={**g.base.EXPECTED,'rank':4};credit=g.c.SparseForwardCredit(model,cfg,1519)
    directions=credit.directions(7);indices=torch.tensor([6,1,3],device=device)
    measurements=[torch.randn(3,4,10,device=device) for _ in directions]
    initial=torch.randn(3,32,10,device=device);results=[]
    with g.c.forward_only_guard():
        for rate in RATES:
            estimator=copy.deepcopy(credit);estimator.config={**cfg,'prior_rate':rate};bank=initial.clone()
            gradients=batched_gradients_and_learn(model,estimator,bank,cache,directions,measurements,indices,emulate_cpu=device=='cpu')
            results.append((bank,gradients))
        assert all(torch.equal(a,b) for a,b in zip(results[0][1],results[1][1])),'Rate changed current-step credit'
        torch.testing.assert_close(results[1][0]-initial,.25*(results[0][0]-initial),rtol=1e-5,atol=1e-6)
    return {'same_current_gradients':True,'quarter_prior_increment':True}


def check():
    provenance();g.base.verify_frozen();torch.set_num_threads(2);local_check('cpu')
    print('PASS: smoothing changes only the prior increment, not current-step prediction; CPU check only.')


def audit():
    g.s.save('audit.json',{'identity':identity(),'passed':False});parent=provenance();local=local_check('cuda')
    data=g.load_batches(batch=128,count=4);g.s.seed_all(1519)
    model=g.c.ResidualMLP(512,32).cuda();q=make(model,1519,.25);e=make(copy.deepcopy(model),1519,.25,replay=False)
    def state(opt):return list(opt.model.parameters())+opt.credit.priors+opt.actuator.m+opt.actuator.v
    before=g.s.digest(state(q));rng=q.credit.rng.get_state().clone();srng=q.sample_rng.get_state().clone()
    q.prepare(*data[0]);assert g.s.digest(state(q))==before
    assert torch.equal(rng,q.credit.rng.get_state()) and torch.equal(srng,q.sample_rng.get_state())
    rows=[]
    for t in range(25):
        x,y=data[t%4];lr=[.001,.0004,0.,.0008][t%4]
        q.step(x,y,lr);e.step(x,y,lr)
        assert all(torch.equal(a,b) for a,b in zip(q.static_directions,e.static_directions))
        assert torch.equal(q.static_indices,e.static_indices)
        groups={}
        for name,a,b in [('parameters',list(q.model.parameters()),list(e.model.parameters())),
                         ('priors',q.credit.priors,e.credit.priors),
                         ('first_moments',q.actuator.m,e.actuator.m),
                         ('second_moments',q.actuator.v,e.actuator.v)]:
            groups[name]=g.s.comparison(g.flat(a),g.flat(b))
            assert groups[name]['relative_error']<1e-5,(name,groups[name])
        assert all(torch.isfinite(v).all() for v in state(q))
        rows.append({'step':t+1,'groups':groups})
    g.s.save('audit.json',{'identity':identity(),'passed':True,'local':local,'graph_eager':rows,'parent_audit_sha256':parent})
    print('PASS: eta0.25 graph/eager trajectory and queue-refill audit.')


def require_audit():
    a=g.base.read('audit.json');assert a['passed'] and a['identity']==identity()
    assert a['parent_audit_sha256']==provenance()


@torch.no_grad()
def frozen_score(banks,heldout,fits,layers,snapshot,model,oracle):
    result={}
    for rate,bank in zip(RATES,banks):
        layer_scores=[]
        for layer,data,fit in zip(layers,heldout,fits):
            exact=(data['jacobian']*data['gz'][:,None,:]).sum(-1)
            predicted=data['scale']*(data['gz']@bank[layer].T)
            updates=[];gradients=[]
            for lo in range(0,len(exact),128):
                chunk={k:v[lo:lo+128] for k,v in data.items()}
                a=oracle.parameter_grads(chunk,predicted[lo:lo+128],layer)
                b=oracle.parameter_grads(chunk,exact[lo:lo+128],layer)
                gradients.append(g.s.comparison(g.flat(a),g.flat(b)))
                params=list(model.parameters())[2*layer:2*layer+2]
                moments=zip(snapshot['m'][2*layer:2*layer+2],snapshot['v'][2*layer:2*layer+2])
                da=[];db=[]
                for p,ga,gb,(m,v) in zip(params,a,b,moments):
                    da.append(oracle.shadow_update(p,ga,m,v,snapshot['steps']+1,.001))
                    db.append(oracle.shadow_update(p,gb,m,v,snapshot['steps']+1,.001))
                updates.append(g.s.comparison(g.flat(da),g.flat(db)))
            layer_scores.append({'layer':layer,'hidden':g.s.comparison(predicted,exact),
                'prior_vs_clean_fresh_mean':g.s.comparison(bank[layer],fit['fresh_mean']),
                'parameter_gradient':gradients,'adam_update':updates})
        result[str(rate)]=layer_scores
    return result


def frozen():
    # Lazy imports keep oracle instrumentation out of calibration training.
    import hfd_prior_diagnostic as diagnostic
    import hfd_prior_oracle as oracle
    require_audit();results=[];folder=g.s.ROOT/'hfd_prior_diagnostic_results'
    for seed in SEEDS:
        for epoch in [5,20]:
            checkpoint=folder/f'calibration_{seed}_epoch{epoch}.pt'
            snapshot=torch.load(checkpoint,map_location='cuda',weights_only=True)
            assert snapshot['identity']==diagnostic.identity(),'Diagnostic checkpoint is stale'
            ckhash=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            name=f'frozen_{seed}_epoch{epoch}.json';path=g.s.OUT/name
            if path.exists():
                saved=json.loads(path.read_text());assert saved['identity']==identity() and saved['checkpoint_sha256']==ckhash
                results.append(saved);del snapshot;continue
            model=g.c.ResidualMLP(512,32).cuda();model.load_state_dict(snapshot['model']);model.requires_grad_(True)
            clean,validation=g.s.loaders(seed,calibration=True,clean_train=True,workers=0)
            fitted,fit_meta=diagnostic.collect(model,clean.dataset,1024,seed+12345)
            heldout,eval_meta=diagnostic.collect(model,validation.dataset,512,seed+54321)
            fits=[oracle.fit_predictors(d) for d in fitted];del fitted
            model.requires_grad_(False);model_hash=g.s.digest(model.parameters());streams={}
            augmented,_=g.s.loaders(seed,calibration=True,clean_train=False,workers=0)
            for stream,dataset in [('clean',clean.dataset),('augmented',augmented.dataset)]:
                g.s.seed_all(seed+7000)
                loader=DataLoader(dataset,batch_size=128,shuffle=True,drop_last=True,num_workers=0,
                                  generator=torch.Generator().manual_seed(seed+888))
                iterator=iter(loader);credit=g.c.SparseForwardCredit(model,g.base.EXPECTED,seed+777)
                sampler=torch.Generator(device='cuda').manual_seed(seed+999)
                banks=[torch.stack(snapshot['priors']).clone() for _ in RATES];transport=TileTransport()
                records=[{'step':0,'scores':frozen_score(banks,heldout,fits,oracle.LAYERS,snapshot,model,oracle)}]
                with g.c.forward_only_guard():
                    for step in range(1,513):
                        try:x,y=next(iterator)
                        except StopIteration:iterator=iter(loader);x,y=next(iterator)
                        x,y=x.cuda(),y.cuda();cache=g.c.primal_cache(model,x,y)
                        directions=credit.directions(len(y));indices=torch.randperm(len(y),device='cuda',generator=sampler)[:16]
                        measurements=transport(model,cache,directions,indices);frames=torch.stack(directions)
                        scale=cache['head_ln'][1].index_select(0,indices)
                        observed=(torch.stack(measurements)/scale[None,:,:,None]).mean(1)
                        for rate,bank in zip(RATES,banks):
                            bank.add_(torch.bmm(frames,observed-torch.bmm(frames.transpose(1,2),bank)),alpha=rate)
                        if step in POINTS:
                            assert all(torch.isfinite(b).all() for b in banks),'Nonfinite frozen prior'
                            records.append({'step':step,'scores':frozen_score(banks,heldout,fits,oracle.LAYERS,snapshot,model,oracle)})
                assert g.s.digest(model.parameters())==model_hash,'Frozen experiment changed model weights'
                streams[stream]=records;print('Frozen',seed,epoch,stream,'complete',flush=True)
                del banks,bank,credit,transport,loader,iterator,cache,measurements,observed,frames,directions
            result={'identity':identity(),'seed':seed,'epoch':epoch,'checkpoint_sha256':ckhash,
                    'streams':streams,'fit_subset':fit_meta,'heldout_subset':eval_meta,'weights_verified_frozen':True,
                    'oracle_use':'heldout scoring and clean fresh-mean reference only; updates use sparse forward JVPs'}
            g.s.save(name,result);results.append(result)
            del model,snapshot,heldout,fit_meta,eval_meta,clean,validation,augmented;gc.collect();torch.cuda.empty_cache()
    g.s.save('frozen_results.json',{'identity':identity(),'status':'complete','results':results,
        'scope':'Both rates receive identical measurements; clean and augmented streams separated; shared checkpoint initialization and saved moments. No temporal weight drift.'})


def calibrate():
    require_audit();f=g.base.read('frozen_results.json');assert f['identity']==identity() and f['status']=='complete'
    runs=[]
    for seed in SEEDS:
        for method,rate in [('eta1',1.),('eta025',.25),('adamw',None)]:
            name=f'calibration_{method}_{seed}.json';path=g.s.OUT/name
            if path.exists():
                result=json.loads(path.read_text());assert result['identity']==identity() and result['status']=='complete'
                runs.append(result);continue
            gc.collect();torch.cuda.empty_cache();g.s.seed_all(seed)
            train,validation=g.s.loaders(seed,calibration=True)
            model=g.c.ResidualMLP(512,32).cuda();initial=g.s.digest(model.parameters());first=None
            opt=AdamWSystem(model,replay=True,fused=True) if rate is None else make(model,seed,rate)
            curve=[];steps=0
            for epoch in range(1,21):
                g.s.sync('cuda');start=time.perf_counter();loss_sum=0.;seen=0;correct=0
                for x,y in train:
                    if first is None:first=g.s.digest([x,y])
                    x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True);steps+=1
                    logits=opt.step(x,y,g.c.cosine_lr(.001,steps,20*len(train)))
                    with torch.no_grad():
                        loss=torch.nn.functional.cross_entropy(logits,y,label_smoothing=.05)
                        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite calibration loss')
                        loss_sum+=loss.item()*len(y);correct+=(logits.argmax(-1)==y).sum().item();seen+=len(y)
                g.s.sync('cuda');seconds=time.perf_counter()-start;metrics=g.s.evaluate(model,validation,'cuda')
                curve.append({'epoch':epoch,'training_seconds':seconds,'train_loss':loss_sum/seen,'train_accuracy':correct/seen,**metrics})
                g.s.save(name.replace('.json','_progress.json'),{'identity':identity(),'curve':curve})
                print(method,seed,epoch,metrics,flush=True)
            result={'identity':identity(),'status':'complete','method':method,'seed':seed,'rate':rate,'curve':curve,
                    'initial_sha256':initial,'first_batch_sha256':first,'accuracy':curve[-1]['accuracy'],
                    'uses_reverse_mode_credit':method=='adamw'}
            g.s.save(name,result);runs.append(result);del model,opt,train,validation,logits;gc.collect();torch.cuda.empty_cache()
    pairs=[]
    for seed in SEEDS:
        by={r['method']:r for r in runs if r['seed']==seed}
        for key in ['initial_sha256','first_batch_sha256']:assert len({r[key] for r in by.values()})==1
        pairs.append({'seed':seed,'improvement_pp':100*(by['eta025']['accuracy']-by['eta1']['accuracy']),
                      'adamw_gap_pp':100*(by['adamw']['accuracy']-by['eta025']['accuracy'])})
    improvement=statistics.mean(p['improvement_pp'] for p in pairs)
    passed=improvement>=.5 and all(p['improvement_pp']>=0 for p in pairs)
    g.s.save('smoothing_results.json',{'identity':identity(),'status':'complete','runs':runs,'pairs':pairs,
        'mean_improvement_pp':improvement,'calibration_gate_passed':passed,
        'scope':'Fixed eta0.25 versus eta1, matched AdamW, final epoch20 calibration only; not final holdout validation'})
    print('Calibration improvement:',improvement,'pp; fixed gate passed:',passed)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['check','audit','frozen','calibrate'])
    args=p.parse_args();g.base.verify_frozen();g.c.TANGENT_DTYPE=torch.float32
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    g.s.OUT=g.s.ROOT/'hfd_smoothing_results';g.s.OUT.mkdir(exist_ok=True)
    try:
        if args.command=='check':check();return
        if not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU required')
        globals()[args.command]()
    except Exception as exc:
        g.s.save(args.command+'_failure.json',{'identity':identity(),'error':str(exc)});raise


if __name__=='__main__':main()
