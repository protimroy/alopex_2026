"""Separate custom-kernel backend: audit and compare against existing GPU HFD."""
import argparse
import hashlib
import json
from pathlib import Path
import gc
import statistics
import time
import torch
import triton
import hfd_gpu as g
from hfd_gpu_core import GPUHFDOptimizer as PreviousOptimizer,normalize,split
from hfd_triton_core import (TritonTransport,TritonHFDOptimizer,offline_compile,
    ln_split_kernel,weight_split_kernel,residual_kernel)

ORIGINAL_SOURCES=g.sources
ORIGINAL_IDENTITY=g.identity
ORIGINAL_STEP=g.step_fn


def sources():
    return {**ORIGINAL_SOURCES(),**{n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()
        for n in ['hfd_custom.py','hfd_triton_core.py']}}


def identity(args):
    return {**ORIGINAL_IDENTITY(args),'backend':'triton_fused_split_v1',
            'triton':triton.__version__,'fp_fusion':False}


def step_fn(method,model,args):
    if method!='previous':return ORIGINAL_STEP(method,model,args)
    optimizer=PreviousOptimizer(model,g.base.EXPECTED,1519,'split_bf16',True)
    return lambda x,y:optimizer.step(x,y,.001)


def kernel_check():
    """Device checks for quantization, reduction/indexing, tails and epilogue."""
    torch.manual_seed(1519)
    with g.c.forward_only_guard():
        n=4099
        weight=torch.randn(n,device='cuda')*torch.logspace(-6,6,n,device='cuda')
        h=torch.empty_like(weight,dtype=torch.bfloat16);l=torch.empty_like(h)
        weight_split_kernel[(triton.cdiv(n,1024),)](weight,h,l,n,1024,enable_fp_fusion=False)
        eh,el=split(weight)
        assert torch.equal(h,eh) and torch.equal(l,el),'Explicit BF16 round trip differs'
        k,b,w=7,3,512
        active=torch.randn(k,b,w,device='cuda');x=torch.randn(b,w,device='cuda')
        x=x/(x.square().mean(-1,keepdim=True).sqrt());inv=torch.rand(b,1,device='cuda')+.5
        high=torch.empty((k*b,w),device='cuda',dtype=torch.bfloat16);low=torch.empty_like(high)
        ln_split_kernel[(k*b,)](active,x,inv,high,low,b,w,w,enable_fp_fusion=False,num_warps=4)
        expected=normalize(active,x,inv).reshape(k*b,w)
        error=g.s.comparison(high.float()+low.float(),expected)
        assert error['relative_error']<3e-5,error
        p0,p1,p2=[torch.randn_like(active) for _ in range(3)]
        deriv=torch.randn(b,w,device='cuda')
        expected=active+((p0+p1)+p2)*deriv[None]*.5
        residual_kernel[(triton.cdiv(active.numel(),1024),)](active,p0,p1,p2,deriv,
            active.numel(),b,w,.5,1024,enable_fp_fusion=False)
        assert torch.allclose(active,expected,rtol=1e-6,atol=1e-6),'Residual epilogue mismatch'
    print('PASS: CUDA kernel rounding, normalization, indexing and masked tails.',flush=True)
    return {'passed':True,'normalized_split_comparison':error}


def benchmark(args):
    g.require_audit(args);batches=g.load_batches();rows=[];initial_hash=None
    methods=['reference','previous','candidate','adamw']
    for repeat in range(4):
        order=methods[repeat:]+methods[:repeat]
        for method in order:
            gc.collect();torch.cuda.empty_cache();g.s.seed_all(1519)
            model=g.c.ResidualMLP(512,32).cuda();digest=g.s.digest(model.parameters())
            if initial_hash is None:initial_hash=digest
            assert digest==initial_hash
            step=step_fn(method,model,args)
            print('Warmup',repeat,method,flush=True)
            g.s.sync('cuda');start=time.perf_counter()
            for i in range(3):step(*batches[i%len(batches)])
            g.s.sync('cuda');warmup=time.perf_counter()-start
            torch.cuda.reset_peak_memory_stats();g.s.sync('cuda');start=time.perf_counter()
            for i in range(args.steps):step(*batches[i%len(batches)])
            g.s.sync('cuda');elapsed=time.perf_counter()-start
            row={'repeat':repeat,'method':method,'warmup_seconds':warmup,'timed_steps':args.steps,
                'seconds_per_step':elapsed/args.steps,'examples_per_second':128*args.steps/elapsed,
                'peak_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,
                'peak_reserved_mib':torch.cuda.max_memory_reserved()/1024**2}
            rows.append(row);print(row,flush=True);del step,model
    times={m:statistics.median([r['seconds_per_step'] for r in rows if r['method']==m]) for m in methods}
    result={'identity':identity(args),'rows':rows,'median_seconds_per_step':times,
        'speedup_vs_fp32_reference':times['reference']/times['candidate'],
        'speedup_vs_previous_gpu_backend':times['previous']/times['candidate'],
        'candidate_to_adamw_time_ratio':times['candidate']/times['adamw'],
        'initial_parameters_sha256':initial_hash,'batch_hashes':[g.s.digest(b) for b in batches],
        'batch_size':128,'rank':16,'depth':32,'width':512,
        'scope':'Full optimizer steps; four rotated rounds. Resident calibration data. Loading/evaluation excluded. Warmup and compilation reported separately.'}
    g.s.save('benchmark.json',result)
    print('Speedup vs previous GPU backend:',result['speedup_vs_previous_gpu_backend'],flush=True)
    print('Speedup vs FP32 reference:',result['speedup_vs_fp32_reference'],flush=True)


def profile(args):
    g.require_audit(args);batches=g.load_batches()
    for method in ['previous','candidate']:
        g.s.seed_all(1519);model=g.c.ResidualMLP(512,32).cuda();step=step_fn(method,model,args)
        for i in range(3):step(*batches[i])
        g.s.sync('cuda')
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA],record_shapes=True,profile_memory=True,
                acc_events=True) as prof:
            for x,y in batches:step(x,y)
            g.s.sync('cuda')
        prof.export_chrome_trace(str(g.s.OUT/f'{method}_trace.json'))
        (g.s.OUT/f'{method}_profile.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=40))
        del step,model,prof
        gc.collect();torch.cuda.empty_cache()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['check','audit','benchmark','profile','train'])
    parser.add_argument('--steps',type=int,default=30)
    args=parser.parse_args();args.mode='split_bf16';args.eager=False
    if args.steps<1:parser.error('--steps must be positive')
    g.base.verify_frozen();g.c.TANGENT_DTYPE=torch.float32
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    g.s.OUT=g.s.ROOT/'hfd_custom_results';g.s.OUT.mkdir(parents=True,exist_ok=True)
    g.sources=sources;g.identity=identity;g.step_fn=step_fn
    g.GPUTransport=TritonTransport;g.GPUHFDOptimizer=TritonHFDOptimizer
    try:
        if args.command=='check':
            offline_compile();return
        if not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU required')
        if args.command=='audit':
            checks=kernel_check();g.audit(args)
            result=g.base.read('audit.json');result['kernel_checks']=checks;g.s.save('audit.json',result)
        elif args.command=='benchmark':benchmark(args)
        elif args.command=='train':
            result=g.base.read('benchmark.json')
            assert result['identity']==identity(args)
            if result['speedup_vs_previous_gpu_backend']<=1:
                raise RuntimeError('Custom kernels did not beat the existing GPU backend; keep the existing implementation')
            g.train(args)
        else:profile(args)
    except Exception as exc:
        g.s.save(args.command+'_failure.json',{'identity':identity(args),'type':type(exc).__name__,'error':str(exc)})
        raise


if __name__=='__main__':main()
