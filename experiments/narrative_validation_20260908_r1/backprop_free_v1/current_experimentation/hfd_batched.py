"""Manual layer-batched prior experiment with tuned-HFD and optimized AdamW controls."""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import torch
import hfd_tiles as previous
import hfd_actuator as trajectory_harness
import hfd_lookahead as profile_harness
import hfd_half as half
import hfd_tiles_core as tile_core
from hfd_tiles_core import TileGraphHFDOptimizer
from hfd_credit_core import local_gradients_and_learn
from hfd_batched_core import BatchedGraphHFDOptimizer,batched_gradients_and_learn

g=previous.g
BASE_MAKE=previous.make


def identity():
    r=previous.base_identity()
    r['sources'].update({n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()
                        for n in ['hfd_batched.py','hfd_batched_core.py']})
    r.update(backend='batched_layer_prior_prediction_learning',
             tuning_sha256=hashlib.sha256((g.s.ROOT/'hfd_tiles_results/tuning.json').read_bytes()).hexdigest(),
             batching='FP32 bmm for prediction, prior projection and prior update; persistent contiguous prior bank',
             success_criterion='at least 10% full-step time reduction versus tuned HFD; report optimized AdamW ratio separately')
    return r


def provenance():
    folder=g.s.ROOT/'hfd_tiles_results';path=folder/'audit.json';a=json.loads(path.read_text())
    expected=previous.base_identity()
    expected['tuning_sha256']=hashlib.sha256((folder/'tuning.json').read_bytes()).hexdigest()
    if not torch.cuda.is_available():expected['gpu']=a['identity']['gpu']
    assert a['passed'] and a['identity']==expected,'Tuned audit stale or failed'
    for n,h in a['identity']['sources'].items():
        assert hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()==h,n
    tuning=json.loads((folder/'tuning.json').read_text())
    base=previous.base_identity()
    if not torch.cuda.is_available():base['gpu']=tuning['identity']['gpu']
    assert tuning['status']=='complete' and tuning['identity']==base
    tile_core.SELECTED.clear();tile_core.SELECTED.update(tuning['selected'])
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make(method,model,seed=1519):
    if method=='hfd_graph':return BatchedGraphHFDOptimizer(model,g.base.EXPECTED,seed)
    if method=='hfd_previous':return TileGraphHFDOptimizer(model,g.base.EXPECTED,seed)
    return BASE_MAKE(method,model,seed)


def local_case(device,width=32,depth=3,batch=7,rank=4):
    torch.manual_seed(1519);model=g.c.ResidualMLP(width,depth).to(device).requires_grad_(False)
    cfg={**g.base.EXPECTED,'rank':rank};credit=g.c.SparseForwardCredit(model,cfg,1519)
    for p in credit.priors:p.normal_()
    cache=g.c.primal_cache(model,torch.randn(batch,3072,device=device),torch.arange(batch,device=device)%10)
    directions=credit.directions(batch);indices=torch.arange(batch-1,-1,-1,device=device)[:min(16,batch)]
    measurements=[torch.randn(len(indices),rank,10,device=device) for _ in directions]
    old=copy.deepcopy(credit);bank=torch.stack(credit.priors);original_bank=bank.clone()
    with g.c.forward_only_guard():
        expected=local_gradients_and_learn(model,old,cache,directions,measurements,indices,emulate_cpu=device=='cpu')
        got=batched_gradients_and_learn(model,credit,bank,cache,directions,measurements,indices,emulate_cpu=device=='cpu')
        alternative_bank=original_bank.clone()
        alternative=batched_gradients_and_learn(model,credit,alternative_bank,cache,directions,[m*3 for m in measurements],indices,emulate_cpu=device=='cpu')
        assert all(torch.equal(a,b) for a,b in zip(got,alternative)),'Measurement leaked into current prediction'
        assert not torch.equal(bank,alternative_bank)
        errors=[g.s.comparison(a,b) for a,b in zip(got,expected)]
        prior_error=g.s.comparison(bank,torch.stack(old.priors))
        assert max(r['relative_error'] for r in errors)<1e-4,errors
        assert prior_error['relative_error']<1e-4,prior_error
        # Bank views must support canonical snapshot restoration.
        views=list(bank.unbind(0));saved=[v.clone() for v in views]
        bank.zero_()
        for dst,src in zip(views,saved):dst.copy_(src)
        assert torch.equal(bank,torch.stack(saved))
    return {'width':width,'depth':depth,'batch':batch,'gradient_errors':errors,
            'prior_error':prior_error,'old_prior_ordering_verified':True,'bank_views_restore':True}


def check():
    provenance();g.base.verify_frozen();torch.set_num_threads(2)
    result=local_case('cpu')
    print('PASS: CPU batched gradients/priors, no measurement leakage, prior-bank view restoration; max gradient error',max(r['relative_error'] for r in result['gradient_errors']))
    print('GPU bmm numerical fidelity and speed remain unverified.')


def audit():
    g.s.save('audit.json',{'identity':identity(),'passed':False});parent=provenance()
    local=local_case('cuda',512,32,128,16);cases=[]
    checkpoint=g.s.ROOT/'hfd_jp_fp32_depth_results/depth32_hfd_1523_final.pt'
    if not checkpoint.exists():raise FileNotFoundError(checkpoint)
    old_ref=trajectory_harness.LookaheadGraphHFDOptimizer;old_new=trajectory_harness.ActuatorGraphHFDOptimizer
    trajectory_harness.LookaheadGraphHFDOptimizer=TileGraphHFDOptimizer
    trajectory_harness.ActuatorGraphHFDOptimizer=BatchedGraphHFDOptimizer
    try:
        for ckpt in [None,checkpoint]:
            gc.collect();torch.cuda.empty_cache();cases.append(trajectory_harness.trajectory(ckpt))
    finally:
        trajectory_harness.LookaheadGraphHFDOptimizer=old_ref;trajectory_harness.ActuatorGraphHFDOptimizer=old_new
    g.s.save('audit.json',{'identity':identity(),'passed':True,'local_reconstruction':local,'cases':cases,
        'parent_audit_sha256':parent,'thresholds':{'local_gradients_and_priors':1e-4,'trajectory_update':.002,
          'trajectory_parameters':1e-5,'trajectory_priors_moments_logits':.001},
        'scope':'Batched BLAS can change rounding; local fidelity and 25-step graph trajectory gates, not full-training parity'})
    print('PASS: batched prediction/prior learning and graph trajectories including trained checkpoint/refills.')


def require_audit():
    a=g.base.read('audit.json');assert a['passed'] and a['identity']==identity()
    assert a['parent_audit_sha256']==provenance()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['check','audit','benchmark','profile'])
    p.add_argument('--steps',type=int,default=512);args=p.parse_args()
    if args.steps<8 or args.steps%8:p.error('--steps must be a positive multiple of eight')
    g.base.verify_frozen();g.c.TANGENT_DTYPE=torch.float32
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    g.s.OUT=g.s.ROOT/'hfd_batched_results';g.s.OUT.mkdir(exist_ok=True)
    try:
        if args.command=='check':check();return
        if not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU required')
        if args.command=='audit':audit()
        elif args.command=='benchmark':
            half.identity=identity;half.make=make;half.require_audit=require_audit;half.benchmark(args)
            result=g.base.read('benchmark.json');med=result['median_seconds_per_step']
            reduction=1-med['hfd_graph']/med['hfd_previous']
            result.update(time_reduction_fraction=reduction,ten_percent_target_passed=reduction>=.10)
            g.s.save('benchmark.json',result);print('Full-step reduction:',100*reduction,'% ; 10% target passed:',result['ten_percent_target_passed'])
        else:
            profile_harness.identity=identity;profile_harness.make=make;profile_harness.require_audit=require_audit;profile_harness.profile()
    except Exception as exc:
        g.s.save(args.command+'_failure.json',{'identity':identity(),'error':str(exc)});raise


if __name__=='__main__':main()
