"""Manual audit of direct indexed tangent reads versus gathered sample caches."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import torch
import hfd_actuator as previous
import hfd_half as half
from hfd_actuator_core import ActuatorGraphHFDOptimizer
from hfd_half_core import HalfTransport
from hfd_sample_core import measurement_cache
from hfd_indexed_core import IndexedTransport,IndexedGraphHFDOptimizer,offline_compile

g=previous.g
BASE_IDENTITY=previous.identity
BASE_MAKE=previous.make


def identity():
    r=BASE_IDENTITY()
    r['sources'].update({n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()
                        for n in ['hfd_indexed.py','hfd_indexed_core.py']})
    r.update(backend='lookahead8_fused_actuator_indexed_transport',
             sampled_cache='direct indexed residual LN and GELU derivative reads; head normalization retains two small gathers')
    return r


def provenance():
    path=g.s.ROOT/'hfd_actuator_results/audit.json';a=json.loads(path.read_text());expected=BASE_IDENTITY()
    if not torch.cuda.is_available():expected['gpu']=a['identity']['gpu']
    assert a['passed'] and a['identity']==expected,'Actuator audit stale or failed'
    for n,h in a['identity']['sources'].items():
        assert hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()==h,n
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make(method,model,seed=1519):
    if method=='hfd_graph':return IndexedGraphHFDOptimizer(model,g.base.EXPECTED,seed)
    if method=='hfd_previous':return ActuatorGraphHFDOptimizer(model,g.base.EXPECTED,seed)
    return BASE_MAKE(method,model,seed)


def check():
    provenance();g.base.verify_frozen();torch.set_num_threads(2);torch.manual_seed(1519)
    # Exercise flattening across channels and unsorted/nonconsecutive sample rows.
    B,W,K=7,32,5
    x=torch.randn(B,W);scale=torch.rand(B,1);derivative=torch.randn(B,W)
    for indices in [torch.tensor([6,0,4]),torch.tensor([3]),torch.arange(B)]:
        S=len(indices);t=torch.randn(K,S,W);row=torch.arange(K*S);source=indices[row%S]
        direct_x=x[source].reshape(K,S,W);direct_scale=scale[source].reshape(K,S,1)
        torch.testing.assert_close(direct_x,x[indices].expand(K,-1,-1),rtol=0,atol=0)
        torch.testing.assert_close(derivative[source].reshape(K,S,W),derivative[indices].expand(K,-1,-1),rtol=0,atol=0)
        direct=direct_scale*(t-t.mean(-1,keepdim=True)-direct_x*(t*direct_x).mean(-1,keepdim=True))
        gathered=scale[indices]*(t-t.mean(-1,keepdim=True)-x[indices]*(t*x[indices]).mean(-1,keepdim=True))
        assert torch.equal(direct,gathered)
    offline_compile()
    print('PASS: CPU indexed row/channel mapping and normalization algebra; CUDA numerical audit pending.')


@torch.no_grad()
def measurements(checkpoint=None):
    data=g.load_batches(batch=128,count=4);g.s.seed_all(1519)
    model=g.c.ResidualMLP(512,32).cuda().requires_grad_(False)
    if checkpoint:model.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True)['model'])
    credit=g.c.SparseForwardCredit(model,g.base.EXPECTED,1519)
    old=HalfTransport();new=IndexedTransport();rows=[]
    generator=torch.Generator(device='cuda').manual_seed(314159)
    with g.c.forward_only_guard():
        for batch,(x,y) in enumerate(data):
            cache=g.c.primal_cache(model,x,y);directions=credit.directions(len(y))
            indices=torch.randperm(len(y),device='cuda',generator=generator)[:16]
            expected=old(model,measurement_cache(cache,indices),directions)
            got=new(model,cache,directions,indices)
            for layer,(a,b) in enumerate(zip(got,expected)):
                metric=g.s.comparison(a,b)
                assert torch.isfinite(a).all() and metric['relative_error']<1e-4,metric
                rows.append({'batch':batch,'layer':layer,**metric})
    return {'rows':rows,'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint else None}


def audit():
    g.s.save('audit.json',{'identity':identity(),'passed':False})
    parent=provenance();checkpoint=g.s.ROOT/'hfd_jp_fp32_depth_results/depth32_hfd_1523_final.pt'
    if not checkpoint.exists():raise FileNotFoundError(checkpoint)
    measurement_cases=[];cases=[]
    # Reuse the existing varied-LR/refill trajectory harness with both controls
    # explicitly replaced. Its source and all old result files remain unchanged.
    old_ref=previous.LookaheadGraphHFDOptimizer;old_candidate=previous.ActuatorGraphHFDOptimizer
    previous.LookaheadGraphHFDOptimizer=ActuatorGraphHFDOptimizer
    previous.ActuatorGraphHFDOptimizer=IndexedGraphHFDOptimizer
    try:
        for ckpt in [None,checkpoint]:
            gc.collect();torch.cuda.empty_cache();measurement_cases.append(measurements(ckpt))
            gc.collect();torch.cuda.empty_cache();cases.append(previous.trajectory(ckpt))
    finally:
        previous.LookaheadGraphHFDOptimizer=old_ref;previous.ActuatorGraphHFDOptimizer=old_candidate
    g.s.save('audit.json',{'identity':identity(),'passed':True,'measurements':measurement_cases,'cases':cases,
        'parent_audit_sha256':parent,'thresholds':{'measurements':1e-4,'trajectory_update':.002,
          'trajectory_parameters':1e-5,'trajectory_priors_moments_logits':.001},
        'scope':'Same-cache indexed/gathered measurement comparison and 25-step full optimizer trajectories, initialization and trained checkpoint'})
    print('PASS: indexed measurements and optimizer trajectories, fresh sample indices and queue refills.')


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
    g.s.OUT=g.s.ROOT/'hfd_indexed_results';g.s.OUT.mkdir(exist_ok=True)
    try:
        if args.command=='check':check();return
        if not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU required')
        if args.command=='audit':audit()
        elif args.command=='benchmark':
            half.identity=identity;half.make=make;half.require_audit=require_audit;half.benchmark(args)
        else:
            harness=previous.previous
            harness.identity=identity;harness.make=make;harness.require_audit=require_audit;harness.profile()
    except Exception as exc:
        g.s.save(args.command+'_failure.json',{'identity':identity(),'error':str(exc)});raise


if __name__=='__main__':main()
