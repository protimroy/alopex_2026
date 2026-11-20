"""Manual fused HFD actuator audit and refill-inclusive optimized AdamW comparison."""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import torch
import hfd_lookahead as previous
import hfd_half as half
import hfd_graph as graph
from hfd_graph_core import TensorControlledAdam
from hfd_lookahead_core import LookaheadGraphHFDOptimizer
from hfd_actuator_core import FusedHFDAdam,ActuatorGraphHFDOptimizer,offline_compile

g=previous.g
BASE_IDENTITY=previous.identity
BASE_MAKE=previous.make


def identity():
    r=BASE_IDENTITY()
    r['sources'].update({n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()
                        for n in ['hfd_actuator.py','hfd_actuator_core.py']})
    r.update(backend='lookahead8_fused_fp32_actuator',actuator='one Triton kernel per parameter tensor, FP32 state and correctly rounded div/sqrt, contraction disabled')
    return r


def provenance():
    path=g.s.ROOT/'hfd_lookahead_results/audit.json';a=json.loads(path.read_text());expected=BASE_IDENTITY()
    if not torch.cuda.is_available():expected['gpu']=a['identity']['gpu']
    assert a['passed'] and a['identity']==expected,'Lookahead audit stale or failed'
    for n,h in a['identity']['sources'].items():
        assert hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()==h,n
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make(method,model,seed=1519):
    if method=='hfd_graph':return ActuatorGraphHFDOptimizer(model,g.base.EXPECTED,seed)
    if method=='hfd_previous':return LookaheadGraphHFDOptimizer(model,g.base.EXPECTED,seed)
    return BASE_MAKE(method,model,seed)


def actuator_case(device):
    torch.manual_seed(1519);model=g.c.ResidualMLP(32,3).to(device).requires_grad_(False)
    ref=TensorControlledAdam(model);got=FusedHFDAdam(copy.deepcopy(model),emulate_cpu=device=='cpu');rows=[]
    with g.c.forward_only_guard():
        for t in range(1,33):
            lr=[.001,.0004,0.,.0008][(t-1)%4]
            # Small, zero and large gradients exercise epsilon, moments and decay.
            scale=[1e-10,.02,0.,10.][(t-1)%4]
            gradients=[torch.randn_like(p)*scale for p in ref.params]
            br=g.flat(ref.params);bq=g.flat(got.params)
            ref.set_controls(t,lr);got.set_controls(t,lr);ref.apply(gradients);got.apply(gradients)
            row={'step':t,'lr':lr,'gradient_scale':scale,
                 'update':g.s.comparison(g.flat(got.params)-bq,g.flat(ref.params)-br),
                 'm':g.s.comparison(g.flat(got.m),g.flat(ref.m)),
                 'v':g.s.comparison(g.flat(got.v),g.flat(ref.v))}
            assert row['update']['relative_error']<.001,row
            assert max(row[k]['relative_error'] for k in ['m','v'])<1e-5,row
            rows.append(row)
    return rows


def check():
    g.base.verify_frozen();provenance();torch.set_num_threads(2)
    rows=actuator_case('cpu');offline_compile()
    print('PASS: CPU actuator emulation, changing/zero LR, small/zero/large gradients; max update error',max(r['update']['relative_error'] for r in rows))
    print('CUDA numerical and performance validation remain pending.')


def trajectory(checkpoint=None):
    data=g.load_batches(batch=128,count=4);g.s.seed_all(1519)
    model=g.c.ResidualMLP(512,32).cuda()
    if checkpoint:model.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True)['model'])
    old=LookaheadGraphHFDOptimizer(model,g.base.EXPECTED,1519)
    new=ActuatorGraphHFDOptimizer(copy.deepcopy(model),g.base.EXPECTED,1519)
    initial=g.s.digest(graph.state(new));rng=new.credit.rng.get_state().clone();srng=new.sample_rng.get_state().clone()
    new.prepare(*data[0])
    assert g.s.digest(graph.state(new))==initial
    assert torch.equal(new.credit.rng.get_state(),rng) and torch.equal(new.sample_rng.get_state(),srng)
    rows=[]
    with g.c.forward_only_guard():
        for t in range(25):
            x,y=data[t%4];lr=[.001,.0004,0.,.0008][t%4]
            br=g.flat(old.model.parameters());bq=g.flat(new.model.parameters())
            old.step(x,y,lr);new.step(x,y,lr)
            assert all(torch.equal(a,b) for a,b in zip(old.static_directions,new.static_directions))
            assert torch.equal(old.static_indices,new.static_indices)
            assert torch.equal(old.sample_rng.get_state(),new.sample_rng.get_state())
            assert torch.equal(old.credit.rng.get_state(),new.credit.rng.get_state())
            row={'step':t+1,'update':g.s.comparison(g.flat(new.model.parameters())-bq,g.flat(old.model.parameters())-br),
                 'parameters':g.s.comparison(g.flat(new.model.parameters()),g.flat(old.model.parameters())),
                 'priors':g.s.comparison(g.flat(new.credit.priors),g.flat(old.credit.priors)),
                 'm':g.s.comparison(g.flat(new.actuator.m),g.flat(old.actuator.m)),
                 'v':g.s.comparison(g.flat(new.actuator.v),g.flat(old.actuator.v)),
                 'logits':g.s.comparison(new.logits,old.logits)}
            assert row['update']['relative_error']<.002,row
            assert row['parameters']['relative_error']<1e-5,row
            assert max(row[k]['relative_error'] for k in ['priors','m','v','logits'])<.001,row
            assert all(torch.isfinite(t).all() for t in graph.state(new))
            rows.append(row)
    return {'rows':rows,'capture_state_preserved':True,'directions_and_sampling_exact':True,
            'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint else None}


def audit():
    g.s.save('audit.json',{'identity':identity(),'passed':False})
    parent=provenance();isolated=actuator_case('cuda');cases=[trajectory()]
    gc.collect();torch.cuda.empty_cache()
    checkpoint=g.s.ROOT/'hfd_jp_fp32_depth_results/depth32_hfd_1523_final.pt'
    if not checkpoint.exists():raise FileNotFoundError(checkpoint)
    cases.append(trajectory(checkpoint))
    g.s.save('audit.json',{'identity':identity(),'passed':True,'isolated_actuator':isolated,'cases':cases,
        'parent_audit_sha256':parent,'thresholds':{'isolated_update':.001,'isolated_moments':1e-5,
         'trajectory_update':.002,'trajectory_parameters':1e-5,'trajectory_priors_moments_logits':.001},
        'scope':'Short numerical trajectories, not proof of full-training accuracy equality'})
    print('PASS: fused FP32 actuator and 25-step graph trajectories including trained checkpoint and queue refills.')


def require_audit():
    a=g.base.read('audit.json');assert a['passed'] and a['identity']==identity()
    assert a['parent_audit_sha256']==provenance()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['check','audit','benchmark','profile'])
    p.add_argument('--steps',type=int,default=128);args=p.parse_args()
    if args.steps<8 or args.steps%8:p.error('--steps must be a positive multiple of eight')
    g.base.verify_frozen();g.c.TANGENT_DTYPE=torch.float32
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    g.s.OUT=g.s.ROOT/'hfd_actuator_results';g.s.OUT.mkdir(exist_ok=True)
    try:
        if args.command=='check':check();return
        if not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU required')
        if args.command=='audit':audit()
        elif args.command=='benchmark':
            half.identity=identity;half.make=make;half.require_audit=require_audit;half.benchmark(args)
        else:
            previous.identity=identity;previous.make=make;previous.require_audit=require_audit;previous.profile()
    except Exception as exc:
        g.s.save(args.command+'_failure.json',{'identity':identity(),'error':str(exc)});raise


if __name__=='__main__':main()
