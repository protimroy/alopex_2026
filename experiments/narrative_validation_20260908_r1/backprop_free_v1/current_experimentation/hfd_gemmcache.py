"""Cache-ordered tangent GEMM experiment; manual local CUDA validation."""
import argparse,copy,gc,hashlib,json,traceback
from pathlib import Path
import torch
import triton
import hfd_primal as previous
import hfd_actuator as harness
from hfd_primal_core import PrimalGraphHFDOptimizer
from hfd_gemmcache_core import CacheGraphHFDOptimizer,launch,offline_compile,mapping_check
from hfd_tiles_core import launch as reference_launch,SELECTED

g=previous.g
BASE_IDENTITY=previous.identity
BASE_MAKE=previous.make


def identity():
    r=BASE_IDENTITY()
    for name in ['hfd_gemmcache.py','hfd_gemmcache_core.py']:
        r['sources'][name]=hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    r.update(backend='cache_ordered_tangent_gemm',gemm_tile_group=8,
             success_criterion='At least 5% full-step time reduction versus audited primal HFD; report fastest AdamW ratio',
             change='Change GEMM tile visitation order only, retaining frozen tile shapes and arithmetic')
    return r


def provenance():
    path=g.s.ROOT/'hfd_primal_results/audit.json';a=json.loads(path.read_text());expected=BASE_IDENTITY()
    if not torch.cuda.is_available():expected['gpu']=a['identity']['gpu']
    assert a['passed'] and a['identity']==expected,'Primal audit failed or stale'
    assert a['parent_audit_sha256']==previous.provenance()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make(method,model,seed=1519):
    if method=='hfd_graph':return CacheGraphHFDOptimizer(model,g.base.EXPECTED,seed)
    if method=='hfd_previous':return PrimalGraphHFDOptimizer(model,g.base.EXPECTED,seed)
    return BASE_MAKE(method,model,seed)


def local_audit():
    torch.manual_seed(1519);rows=[]
    for m in [7,65]+list(range(256,7937,256)):
        high=torch.randn(m,512,device='cuda',dtype=torch.float16)
        weight=torch.randn(512,512,device='cuda',dtype=torch.float16)*.03
        a=torch.randn(m,512,device='cuda');b=a.clone()
        derivative=torch.randn(128,512,device='cuda');indices=torch.randperm(128,device='cuda')[:16]
        config=SELECTED.get(str(m),0)
        reference_launch(high,weight,a,derivative,indices,m,16,512,.5,config)
        launch(high,weight,b,derivative,indices,m,16,512,.5,config)
        row=dict(rows=m,config=config,exact=torch.equal(a,b),metrics=g.s.comparison(b,a),
                 differing_values=(a!=b).sum().item())
        rows.append(row)
        if not row['exact']:raise AssertionError(row)
    return rows


def audit():
    report=dict(identity=identity(),passed=False,stage='provenance')
    def stage(name):
        report['stage']=name;g.s.save('audit.json',report);print('Audit:',name,flush=True)
    old,new=harness.LookaheadGraphHFDOptimizer,harness.ActuatorGraphHFDOptimizer
    try:
        stage('provenance');report['parent_audit_sha256']=provenance()
        stage('gemm_exactness');report['local']=local_audit();report['cases']=[]
        harness.LookaheadGraphHFDOptimizer=PrimalGraphHFDOptimizer
        harness.ActuatorGraphHFDOptimizer=CacheGraphHFDOptimizer
        checkpoint=g.s.ROOT/'hfd_jp_fp32_depth_results/depth32_hfd_1523_final.pt'
        if not checkpoint.exists():raise FileNotFoundError(checkpoint)
        for name,ck in [('initial',None),('trained',checkpoint)]:
            stage(name+'_trajectory');report['cases'].append(harness.trajectory(ck))
            gc.collect();torch.cuda.empty_cache()
        report.update(passed=True,stage='complete');g.s.save('audit.json',report)
        print('PASS: exact local FP32 GEMM outputs and both HFD trajectories.')
    except Exception as exc:
        report.update(error=str(exc),traceback=traceback.format_exc());g.s.save('audit.json',report);raise
    finally:harness.LookaheadGraphHFDOptimizer=old;harness.ActuatorGraphHFDOptimizer=new


def require_audit():
    a=g.base.read('audit.json')
    if not a['passed']:raise RuntimeError('Cache-ordered GEMM audit failed: '+a.get('error','incomplete'))
    assert a['identity']==identity(),'Audit stale; rerun audit'
    assert a['parent_audit_sha256']==provenance()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['check','audit','benchmark','profile'])
    p.add_argument('--steps',type=int,default=512);args=p.parse_args()
    if args.steps<8 or args.steps%8:p.error('--steps must be a positive multiple of eight')
    g.base.verify_frozen();g.c.TANGENT_DTYPE=torch.float32
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    g.s.OUT=g.s.ROOT/'hfd_gemmcache_results';g.s.OUT.mkdir(exist_ok=True)
    if args.command=='check':
        provenance();mapping_check();offline_compile();print('CUDA numerical and timing checks pending.');return
    if not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU required')
    if args.command=='audit':audit()
    elif args.command=='benchmark':
        previous.identity=identity;previous.make=make;previous.require_audit=require_audit
        previous.benchmark(args)
        result=g.base.read('benchmark.json');result['five_percent_target_passed']=result['time_reduction_fraction']>=.05
        med=result['median_seconds_per_step'];adam=min(med[k] for k in med if k.startswith('adamw'))
        result.update(hfd_ms=1000*med['hfd_graph'],adamw_ms=1000*adam,
                      delta_ms=1000*(med['hfd_graph']-adam),
                      reduction_needed_for_2x=max(0.,1-2*adam/med['hfd_graph']))
        g.s.save('benchmark.json',result)
        print('HFD ms:',result['hfd_ms'],'AdamW ms:',result['adamw_ms'],'delta ms:',result['delta_ms'])
        print('5% target passed:',result['five_percent_target_passed'])
    else:
        import hfd_lookahead as profile
        profile.identity=identity;profile.make=make;profile.require_audit=require_audit;profile.profile()


if __name__=='__main__':main()
