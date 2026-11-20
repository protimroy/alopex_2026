"""Manual local credit-product fusion audit and matched systems benchmark."""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import torch
import hfd_indexed as previous
import hfd_actuator as trajectory_harness
import hfd_lookahead as profile_harness
import hfd_half as half
from hfd_indexed_core import IndexedGraphHFDOptimizer
from hfd_sample_core import decode_and_learn
from hfd_credit_core import CreditGraphHFDOptimizer,local_gradients_and_learn,offline_compile

g=previous.g
BASE_IDENTITY=previous.identity
BASE_MAKE=previous.make


def identity():
    r=BASE_IDENTITY()
    r['sources'].update({n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()
                        for n in ['hfd_credit.py','hfd_credit_core.py']})
    r.update(backend='indexed_transport_fused_credit_products',
             local_credit='inplace FP32 scale, GELU derivative and residual product; unchanged prediction and reconstruction GEMMs')
    return r


def provenance():
    p=g.s.ROOT/'hfd_indexed_results/audit.json';a=json.loads(p.read_text());expected=BASE_IDENTITY()
    if not torch.cuda.is_available():expected['gpu']=a['identity']['gpu']
    assert a['passed'] and a['identity']==expected,'Indexed audit stale or failed'
    for n,h in a['identity']['sources'].items():
        assert hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()==h,n
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make(method,model,seed=1519):
    if method=='hfd_graph':return CreditGraphHFDOptimizer(model,g.base.EXPECTED,seed)
    if method=='hfd_previous':return IndexedGraphHFDOptimizer(model,g.base.EXPECTED,seed)
    return BASE_MAKE(method,model,seed)


def local_case(device):
    torch.manual_seed(1519);model=g.c.ResidualMLP(32,3).to(device).requires_grad_(False)
    cfg={**g.base.EXPECTED,'rank':4};credit=g.c.SparseForwardCredit(model,cfg,1519)
    for p in credit.priors:p.normal_()
    cache=g.c.primal_cache(model,torch.randn(7,3072,device=device),torch.arange(7,device=device))
    directions=credit.directions(7);indices=torch.tensor([6,0,4],device=device)
    measurements=[torch.randn(3,4,10,device=device) for _ in directions]
    old=copy.deepcopy(credit);new=copy.deepcopy(credit);alternative=copy.deepcopy(credit)
    with g.c.forward_only_guard():
        predicted=decode_and_learn(old,cache,directions,measurements,indices)
        expected=g.c.gradients_from_hidden_credit(model,cache,predicted)
        got=local_gradients_and_learn(model,new,cache,directions,measurements,indices,emulate_cpu=device=='cpu')
        # Measurements must change future priors, never the current gradients.
        other=local_gradients_and_learn(model,alternative,cache,directions,[m*3 for m in measurements],indices,emulate_cpu=device=='cpu')
        assert all(torch.equal(a,b) for a,b in zip(got,other)),'Current-step measurement leakage'
        assert any(not torch.equal(a,b) for a,b in zip(new.priors,alternative.priors))
        errors=[g.s.comparison(a,b) for a,b in zip(got,expected)]
        assert max(r['relative_error'] for r in errors)<1e-5,errors
        assert all(torch.equal(a,b) for a,b in zip(new.priors,old.priors))
    return {'gradient_errors':errors,'priors_exact':True,'old_prior_ordering_verified':True}


def check():
    g.base.verify_frozen();provenance();torch.set_num_threads(2)
    case=local_case('cpu');offline_compile()
    print('PASS: CPU local reconstruction and no measurement leakage; max error',max(r['relative_error'] for r in case['gradient_errors']))
    print('CUDA audit and performance remain unverified.')


def audit():
    g.s.save('audit.json',{'identity':identity(),'passed':False})
    parent=provenance();local=local_case('cuda');cases=[]
    checkpoint=g.s.ROOT/'hfd_jp_fp32_depth_results/depth32_hfd_1523_final.pt'
    if not checkpoint.exists():raise FileNotFoundError(checkpoint)
    old_ref=trajectory_harness.LookaheadGraphHFDOptimizer;old_new=trajectory_harness.ActuatorGraphHFDOptimizer
    trajectory_harness.LookaheadGraphHFDOptimizer=IndexedGraphHFDOptimizer
    trajectory_harness.ActuatorGraphHFDOptimizer=CreditGraphHFDOptimizer
    try:
        for ckpt in [None,checkpoint]:
            gc.collect();torch.cuda.empty_cache();cases.append(trajectory_harness.trajectory(ckpt))
    finally:
        trajectory_harness.LookaheadGraphHFDOptimizer=old_ref;trajectory_harness.ActuatorGraphHFDOptimizer=old_new
    g.s.save('audit.json',{'identity':identity(),'passed':True,'local_reconstruction':local,'cases':cases,
        'parent_audit_sha256':parent,'thresholds':{'local_gradients':1e-5,'trajectory_update':.002,
          'trajectory_parameters':1e-5,'trajectory_priors_moments_logits':.001},
        'scope':'Local reconstruction/ordering and 25-step numerical trajectory checks; not full-run accuracy validation'})
    print('PASS: CUDA local credit fusion and 25-step trajectories including trained checkpoint/refills.')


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
    g.s.OUT=g.s.ROOT/'hfd_credit_results';g.s.OUT.mkdir(exist_ok=True)
    try:
        if args.command=='check':check();return
        if not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU required')
        if args.command=='audit':audit()
        elif args.command=='benchmark':
            half.identity=identity;half.make=make;half.require_audit=require_audit;half.benchmark(args)
        else:
            profile_harness.identity=identity;profile_harness.make=make;profile_harness.require_audit=require_audit;profile_harness.profile()
    except Exception as exc:
        g.s.save(args.command+'_failure.json',{'identity':identity(),'error':str(exc)});raise


if __name__=='__main__':main()
