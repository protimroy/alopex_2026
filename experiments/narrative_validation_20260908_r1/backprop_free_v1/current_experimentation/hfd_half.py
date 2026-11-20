"""Manual single-product FP16 tangent experiment; unchanged frozen HFD-JP estimator."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import statistics
import time
import torch
import hfd_fair as fair
import hfd_graph as graph_driver
from hfd_gpu_core import GPUTransport
from hfd_graph_core import GraphHFDOptimizer
from hfd_half_core import HalfTransport,HalfHFDOptimizer,HalfGraphHFDOptimizer,offline_compile

g=fair.g
BASE_IDENTITY=fair.identity
BASE_MAKE=fair.make


def identity():
    result=BASE_IDENTITY()
    result['sources'].update({n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()
                             for n in ['hfd_half.py','hfd_half_core.py']})
    result.update(backend='single_fp16_tangent_product',
        policy='FP32 primals, normalization, tangent bank, accumulation, priors and Adam state; FP16 residual GEMM operands only; FP32 head; TF32 off',
        experimental=True)
    return result


def make(method,model,seed=1519):
    if method=='hfd_eager':return HalfHFDOptimizer(model,g.base.EXPECTED,seed)
    if method=='hfd_graph':return HalfGraphHFDOptimizer(model,g.base.EXPECTED,seed)
    if method=='hfd_previous':return GraphHFDOptimizer(model,g.base.EXPECTED,seed)
    return BASE_MAKE(method,model,seed)


class CPUHalfTransport(GPUTransport):
    def linear(self,x,weight):
        return (x.half().float()@weight.half().float().T)


def check():
    fair.check();offline_compile()
    torch.manual_seed(1519);model=g.c.ResidualMLP(64,32);model.requires_grad_(False)
    cfg={**g.base.EXPECTED,'rank':4}
    with g.c.forward_only_guard():
        cache=g.c.primal_cache(model,torch.randn(2,3072),torch.tensor([1,2]))
        directions=g.c.SparseForwardCredit(model,cfg,1519).directions(2)
        ref=GPUTransport('fp32',compiled=False)(model,cache,directions)
        got=CPUHalfTransport('fp32',compiled=False)(model,cache,directions)
    rows=[g.s.comparison(a,b) for a,b in zip(got,ref)]
    assert max(r['relative_error'] for r in rows)<.01,rows
    print('PASS: depth32 CPU FP16 rounding emulation; max measurement error',max(r['relative_error'] for r in rows))
    print('CUDA audit and full-training accuracy remain unverified.')


@torch.no_grad()
def measurement_case(checkpoint=None):
    g.s.seed_all(1519);model=g.c.ResidualMLP(512,32).cuda().requires_grad_(False)
    if checkpoint:model.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True)['model'])
    ref=GPUTransport('fp32',compiled=False);candidate=HalfTransport()
    credit=g.c.SparseForwardCredit(model,g.base.EXPECTED,1519);rows=[]
    with g.c.forward_only_guard():
        for x,y in g.load_batches(batch=8,count=2):
            cache=g.c.primal_cache(model,x,y);directions=credit.directions(len(y))
            expected=ref(model,cache,directions);got=candidate(model,cache,directions)
            for layer,(a,b) in enumerate(zip(got,expected)):
                assert torch.isfinite(a).all(),'FP16 overflow/nonfinite measurement'
                metric=g.s.comparison(a,b);rows.append({'layer':layer,**metric})
                assert metric['relative_error']<.01 and metric['cosine']>.999,rows[-1]
    return {'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint else None,
            'rows':rows,'reference':'audited FP32 forward transport, identical primal cache and directions'}


def audit():
    g.s.save('audit.json',{'identity':identity(),'passed':False,'status':'running'})
    # Require the existing fair AdamW audit, without changing its artifacts.
    old=g.s.OUT;g.s.OUT=g.s.ROOT/'hfd_fair_results'
    try:
        baseline=g.base.read('audit.json')
        assert baseline['passed'] and baseline['identity']==BASE_IDENTITY()
        assert baseline['hfd_graph_audit']==fair.hfd_audit_provenance()
    finally:g.s.OUT=old
    measurements=[measurement_case()]
    checkpoint=g.s.ROOT/'hfd_jp_fp32_depth_results/depth32_hfd_1523_final.pt'
    if not checkpoint.exists():raise FileNotFoundError('Trained HFD checkpoint required: '+str(checkpoint))
    gc.collect();torch.cuda.empty_cache();measurements.append(measurement_case(checkpoint))
    # Existing replay audit compares candidate graph/eager against original fused-v2.
    previous=graph_driver.GraphHFDOptimizer
    graph_driver.GraphHFDOptimizer=HalfGraphHFDOptimizer
    try:
        cases=[]
        for batch,steps,ckpt in [(8,12,None),(8,6,checkpoint),(128,4,None)]:
            gc.collect();torch.cuda.empty_cache()
            cases.append(graph_driver.audit_case(g.load_batches(batch=batch),ckpt,steps))
    finally:graph_driver.GraphHFDOptimizer=previous
    g.s.save('audit.json',{'identity':identity(),'passed':True,'status':'complete',
        'measurements':measurements,'trajectories':cases,
        'thresholds':{'measurement_relative_error':.01,'measurement_cosine_min':.999,
                      'update_vs_previous_relative_error':.02,'prior_relative_error':.01,
                      'graph_vs_candidate_eager_relative_error':1e-4},
        'adamw_audit_sha256':hashlib.sha256((g.s.ROOT/'hfd_fair_results/audit.json').read_bytes()).hexdigest(),
        'scope':'Numerical and replay gate only, not full-training accuracy validation'})
    print('PASS: FP16 measurements, trained checkpoint, optimizer trajectories, graph replay and forward guard.')


def require_audit():
    a=g.base.read('audit.json');assert a['passed'] and a['identity']==identity()
    assert a['adamw_audit_sha256']==hashlib.sha256((g.s.ROOT/'hfd_fair_results/audit.json').read_bytes()).hexdigest()


def benchmark(args):
    require_audit();data=g.load_batches();rows=[];digest=None
    methods=['hfd_previous','hfd_graph','adamw_fused','adamw_graph']
    for repeat in range(len(methods)):
        for method in methods[repeat:]+methods[:repeat]:
            gc.collect();torch.cuda.empty_cache();g.s.seed_all(1519)
            allocated=torch.cuda.memory_allocated()/1024**2
            model=g.c.ResidualMLP(512,32).cuda();h=g.s.digest(model.parameters())
            if digest is None:digest=h
            assert h==digest
            opt=make(method,model);print('Warmup/capture',repeat,method,flush=True)
            g.s.sync('cuda');start=time.perf_counter()
            for i in range(3):opt.step(*data[i],.001)
            g.s.sync('cuda');warmup=time.perf_counter()-start
            torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            for i in range(args.steps):opt.step(*data[i%len(data)],.001)
            g.s.sync('cuda');seconds=(time.perf_counter()-start)/args.steps
            row={'repeat':repeat,'method':method,'seconds_per_step':seconds,'examples_per_second':128/seconds,
                 'warmup_capture_seconds':warmup,'allocated_before_model_mib':allocated,
                 'peak_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,
                 'peak_reserved_mib':torch.cuda.max_memory_reserved()/1024**2,'timed_steps':args.steps}
            rows.append(row);print(row,flush=True);del opt,model
    med={m:statistics.median(r['seconds_per_step'] for r in rows if r['method']==m) for m in methods}
    adam=min(['adamw_fused','adamw_graph'],key=med.get)
    result={'identity':identity(),'rows':rows,'median_seconds_per_step':med,
        'speedup_vs_previous':med['hfd_previous']/med['hfd_graph'],
        'candidate_to_adamw_ratio':med['hfd_graph']/med[adam],
        'best_hfd':'hfd_graph' if med['hfd_graph']<med['hfd_previous'] else 'hfd_previous','best_adamw':adam,
        'initial_parameters_sha256':digest,'batch_hashes':[g.s.digest(b) for b in data],
        'scope':'Resident batches, complete optimizer steps and fresh directions; warmup/capture excluded and separately reported. FP32 primal policy for both algorithms.'}
    g.s.save('benchmark.json',result)
    print('Speedup vs previous:',result['speedup_vs_previous'],'HFD / optimized AdamW:',result['candidate_to_adamw_ratio'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['check','audit','benchmark','profile','train'])
    parser.add_argument('--steps',type=int,default=50);args=parser.parse_args()
    if args.steps<1:parser.error('--steps must be positive')
    g.base.verify_frozen();g.c.TANGENT_DTYPE=torch.float32
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    g.s.OUT=g.s.ROOT/'hfd_half_results';g.s.OUT.mkdir(exist_ok=True)
    try:
        if args.command=='check':check();return
        if not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU required')
        if args.command=='audit':audit()
        elif args.command=='benchmark':benchmark(args)
        else:
            fair.identity=identity;fair.make=make;fair.require_audit=require_audit
            if args.command=='profile':
                fair.profile()
                summary=g.base.read('profile_summary.json')
                for method,values in summary['methods'].items():
                    if method=='hfd_graph':
                        kernels=values['kernel_ms_by_name']
                        values['hfd_gemm_ms']=sum(v for k,v in kernels.items() if 'half_gemm_residual' in k)
                        values['hfd_ln_half_ms']=sum(v for k,v in kernels.items() if 'ln_half_kernel' in k)
                g.s.save('profile_summary.json',summary)
            else:fair.train()
    except Exception as exc:
        g.s.save(args.command+'_failure.json',{'identity':identity(),'error':str(exc),'type':type(exc).__name__})
        raise


if __name__=='__main__':main()
