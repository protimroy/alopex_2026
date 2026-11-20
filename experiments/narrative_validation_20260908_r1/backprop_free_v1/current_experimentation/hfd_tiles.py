"""Bounded sample16 GEMM tuning; success requires >=10% less full-step time."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import statistics
import torch
import hfd_credit as previous
import hfd_actuator as trajectory_harness
import hfd_lookahead as profile_harness
import hfd_half as half
import hfd_tiles_core as core
from hfd_credit_core import CreditGraphHFDOptimizer

g=previous.g
BASE_IDENTITY=previous.identity
BASE_MAKE=previous.make


def base_identity():
    r=BASE_IDENTITY()
    r['sources'].update({n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()
                        for n in ['hfd_tiles.py','hfd_tiles_core.py']})
    r.update(backend='sample16_single_product_tiled',configs=core.CONFIGS,
             success_criterion='candidate full-step median <=0.90 * current credit-fused HFD median')
    # Normalize tuples for identity comparison after JSON round trip.
    return json.loads(json.dumps(r))


def identity():
    r=base_identity();p=g.s.OUT/'tuning.json'
    r['tuning_sha256']=hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
    return r


def provenance():
    p=g.s.ROOT/'hfd_credit_results/audit.json';a=json.loads(p.read_text());expected=BASE_IDENTITY()
    if not torch.cuda.is_available():expected['gpu']=a['identity']['gpu']
    assert a['passed'] and a['identity']==expected,'Credit audit stale or failed'
    for n,h in a['identity']['sources'].items():
        assert hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()==h,n
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_selection():
    t=g.base.read('tuning.json');assert t['identity']==base_identity() and t['status']=='complete'
    assert set(t['selected'])=={str(256*j) for j in range(1,32)}
    core.SELECTED.clear();core.SELECTED.update(t['selected'])


def make(method,model,seed=1519):
    if method=='hfd_graph':return core.TileGraphHFDOptimizer(model,g.base.EXPECTED,seed)
    if method=='hfd_previous':return CreditGraphHFDOptimizer(model,g.base.EXPECTED,seed)
    return BASE_MAKE(method,model,seed)


def check():
    provenance();g.base.verify_frozen();core.offline_compile()
    print('PASS: all eight single-product configurations compile for sm86; local CUDA tuning/audit pending.')


@torch.no_grad()
def tune():
    provenance();path=g.s.OUT/'tuning.json'
    if path.exists():
        load_selection();print('Reusing frozen compatible tuning.json');return
    torch.manual_seed(1519);selected={};records=[];predicted_old=0.;predicted_new=0.
    for rows in range(256,7937,256):
        high=torch.randn(rows,512,device='cuda').half()*.1
        weight=torch.randn(512,512,device='cuda').half()*.04
        derivative=torch.randn(128,512,device='cuda')*.1
        indices=torch.randperm(128,device='cuda')[:16]
        bank=torch.zeros(rows,512,device='cuda');reference=torch.zeros_like(bank)
        core.launch(high,weight,reference,derivative,indices,rows,16,512,.5,0)
        graphs={};metrics={};times={i:[] for i in range(len(core.CONFIGS))}
        for i in range(len(core.CONFIGS)):
            bank.zero_();core.launch(high,weight,bank,derivative,indices,rows,16,512,.5,i)
            metric=g.s.comparison(bank,reference);metrics[i]=metric
            if not torch.isfinite(bank).all() or metric['relative_error']>=1e-4:continue
            # Replay sixteen GEMMs per launch, reducing host timing overhead.
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(16):core.launch(high,weight,bank,derivative,indices,rows,16,512,.5,i)
            graphs[i]=graph
        assert 0 in graphs,'Baseline numerical check failed'
        for repeat in range(3):
            order=list(graphs);order=order[repeat:]+order[:repeat]
            for i in order:
                bank.zero_();graphs[i].replay();torch.cuda.synchronize()
                start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(4):graphs[i].replay()
                end.record();end.synchronize();times[i].append(start.elapsed_time(end)/64)
        med={i:statistics.median(v) for i,v in times.items() if v}
        best=min(med,key=med.get)
        # Require a small margin to avoid choosing effectively tied launches.
        if med[best]>.97*med[0]:best=0
        selected[str(rows)]=best;predicted_old+=med[0];predicted_new+=med[best]
        record={'rows':rows,'metrics':metrics,'timings_ms':times,'median_ms':med,'selected':best}
        records.append(record);print('rows',rows,'config',best,'kernel speedup',med[0]/med[best],flush=True)
        g.s.save('tuning_progress.json',{'identity':base_identity(),'records':records})
        del graphs,graph,bank,reference,high,weight,derivative,indices;gc.collect();torch.cuda.empty_cache()
    g.s.save('tuning.json',{'identity':base_identity(),'status':'complete','selected':selected,'records':records,
        'predicted_gemm_speedup':predicted_old/predicted_new,
        'scope':'Shape-only kernel selection; no official test data. Kernel gain is not a full-step performance result.'})
    load_selection()


def audit():
    load_selection();g.s.save('audit.json',{'identity':identity(),'passed':False});parent=provenance()
    checkpoint=g.s.ROOT/'hfd_jp_fp32_depth_results/depth32_hfd_1523_final.pt'
    if not checkpoint.exists():raise FileNotFoundError(checkpoint)
    old_ref=trajectory_harness.LookaheadGraphHFDOptimizer;old_new=trajectory_harness.ActuatorGraphHFDOptimizer
    trajectory_harness.LookaheadGraphHFDOptimizer=CreditGraphHFDOptimizer
    trajectory_harness.ActuatorGraphHFDOptimizer=core.TileGraphHFDOptimizer
    try:
        cases=[]
        for ckpt in [None,checkpoint]:
            gc.collect();torch.cuda.empty_cache();cases.append(trajectory_harness.trajectory(ckpt))
    finally:
        trajectory_harness.LookaheadGraphHFDOptimizer=old_ref;trajectory_harness.ActuatorGraphHFDOptimizer=old_new
    g.s.save('audit.json',{'identity':identity(),'passed':True,'cases':cases,'parent_audit_sha256':parent,
        'thresholds':{'trajectory_update':.002,'trajectory_parameters':1e-5,'trajectory_priors_moments_logits':.001},
        'scope':'Frozen launch configuration trajectories on initialization/trained checkpoint; changed reduction tiles may round differently'})
    print('PASS: tuned launch trajectory audit.')


def require_audit():
    load_selection();a=g.base.read('audit.json');assert a['passed'] and a['identity']==identity()
    assert a['parent_audit_sha256']==provenance()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['check','tune','audit','benchmark','profile'])
    p.add_argument('--steps',type=int,default=512);args=p.parse_args()
    if args.steps<8 or args.steps%8:p.error('--steps must be a positive multiple of eight')
    g.base.verify_frozen();g.c.TANGENT_DTYPE=torch.float32
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    g.s.OUT=g.s.ROOT/'hfd_tiles_results';g.s.OUT.mkdir(exist_ok=True)
    try:
        if args.command=='check':check();return
        if not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU required')
        if args.command=='tune':tune()
        elif args.command=='audit':audit()
        elif args.command=='benchmark':
            half.identity=identity;half.make=make;half.require_audit=require_audit;half.benchmark(args)
            result=g.base.read('benchmark.json');med=result['median_seconds_per_step']
            reduction=1-med['hfd_graph']/med['hfd_previous']
            result.update(time_reduction_fraction=reduction,ten_percent_target_passed=reduction>=.10)
            g.s.save('benchmark.json',result)
            print('Full-step time reduction:',100*reduction,'% ; 10% target passed:',result['ten_percent_target_passed'])
        else:
            profile_harness.identity=identity;profile_harness.make=make;profile_harness.require_audit=require_audit;profile_harness.profile()
    except Exception as exc:
        g.s.save(args.command+'_failure.json',{'identity':identity(),'error':str(exc)});raise


if __name__=='__main__':main()
