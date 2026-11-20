"""Audit/benchmark two accumulators against validated three-accumulator fused v2."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
import triton
import hfd_custom as previous
from hfd_custom import g
from hfd_fused_core import FusedHFDOptimizer as ThreeAccumulatorOptimizer
import hfd_fused as validated
from hfd_gpu_core import split
from hfd_twoacc_core import TwoAccumulatorTransport,TwoAccumulatorOptimizer,twoacc_gemm_residual,offline_compile,BM,BN,BK

PREVIOUS_SOURCES=validated.sources
PREVIOUS_IDENTITY=validated.identity


def sources():
    return {**PREVIOUS_SOURCES(),**{n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()
        for n in ['hfd_twoacc.py','hfd_twoacc_core.py']}}


def identity(args):
    return {**PREVIOUS_IDENTITY(args),'backend':'triton_two_accumulators_v1',
        'previous_backend':'triton_triple_gemm_v2','accumulator_count':2,'tile':[BM,BN,BK],
        'num_warps':4,'num_stages':3}


def kernel_check():
    checks=previous.kernel_check();rows=[]
    with g.c.forward_only_guard():
        for m,b,w in [(21,3,96),(129,3,512),(2048,128,512)]:
            x=torch.randn(m,w,device='cuda');weight=torch.randn(w,w,device='cuda')/w**.5
            h,l=split(x);wh,wl=split(weight)
            active=torch.randn(m,w,device='cuda');deriv=torch.randn(b,w,device='cuda')
            p0=torch.mm(h,wh.T,out_dtype=torch.float32)
            p1=torch.mm(h,wl.T,out_dtype=torch.float32)
            p2=torch.mm(l,wh.T,out_dtype=torch.float32)
            expanded=deriv[torch.arange(m,device='cuda')%b]
            expected=active+(((p0+p1)+p2)*expanded)*.5
            twoacc_gemm_residual[(triton.cdiv(m,BM),triton.cdiv(w,BN))](
                h,l,wh,wl,active,deriv,m,b,w,.5,BM,BN,BK,
                num_warps=4,num_stages=3,enable_fp_fusion=False)
            error=g.s.comparison(active,expected)
            assert error['relative_error']<1e-4,error
            # Repeated in-place application catches stale outputs/overlap errors.
            twoacc_gemm_residual[(triton.cdiv(m,BM),triton.cdiv(w,BN))](
                h,l,wh,wl,active,deriv,m,b,w,.5,BM,BN,BK,
                num_warps=4,num_stages=3,enable_fp_fusion=False)
            expected=expected+(((p0+p1)+p2)*expanded)*.5
            repeat_error=g.s.comparison(active,expected)
            assert repeat_error['relative_error']<1e-4,repeat_error
            rows.append({'M':m,'B':b,'W':w,'comparison':error,'repeated_comparison':repeat_error})
    print('PASS: fused GEMM, masked tiles and repeated residual updates.',flush=True)
    return {**checks,'fused_gemm':rows}


def resource_summary(args):
    methods={}
    for method in ['previous','candidate']:
        trace=json.loads((g.s.OUT/f'{method}_trace.json').read_text())
        groups={}
        for event in trace['traceEvents']:
            if event.get('cat')!='kernel' or 'gemm_residual' not in event.get('name',''):continue
            a=event.get('args',{});occupancy=a.get('occupancy',{})
            info={'kernel':event['name'],'registers_per_thread':a.get('registers per thread'),
                'shared_memory_bytes':a.get('shared memory'),
                'estimated_occupancy_percent':a.get('est. achieved occupancy %'),
                'limiting_factors':occupancy.get('limitingFactors'),
                'register_block_limit':occupancy.get('blockLimitRegs'),
                'shared_memory_block_limit':occupancy.get('blockLimitSharedMem')}
            key=json.dumps(info,sort_keys=True)
            row=groups.setdefault(key,{**info,'calls':0,'total_kernel_ms':0.})
            row['calls']+=1;row['total_kernel_ms']+=event['dur']/1000
        methods[method]=list(groups.values())
    result={'identity':identity(args),'methods':methods,
        'scope':'Profiler-reported kernel resources and occupancy estimates, not a guarantee of achieved SM utilization. Shared memory can remain the limiting factor after register reduction.'}
    g.s.save('kernel_resources.json',result)
    print(json.dumps(methods,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['check','audit','benchmark','profile','train'])
    parser.add_argument('--steps',type=int,default=30)
    args=parser.parse_args();args.mode='split_bf16';args.eager=False
    if args.steps<1:parser.error('--steps must be positive')
    g.base.verify_frozen();g.c.TANGENT_DTYPE=torch.float32
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    g.s.OUT=g.s.ROOT/'hfd_twoacc_results';g.s.OUT.mkdir(parents=True,exist_ok=True)
    g.sources=sources;g.identity=identity
    previous.identity=identity
    # Compare directly against the validated three-accumulator fused v2.
    previous.PreviousOptimizer=ThreeAccumulatorOptimizer
    g.step_fn=previous.step_fn
    g.GPUTransport=TwoAccumulatorTransport;g.GPUHFDOptimizer=TwoAccumulatorOptimizer
    try:
        if args.command=='check':offline_compile();return
        if not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU required')
        if args.command=='audit':
            checks=kernel_check();g.audit(args)
            result=g.base.read('audit.json');result['kernel_checks']=checks
            small_passed=result['passed']
            result['passed']=False;result['batch128_audit_status']='pending'
            g.s.save('audit.json',result)
            batch=g.load_batches(batch=128,count=1)[0]
            g.s.seed_all(1519);model=g.c.ResidualMLP(512,32).cuda()
            full=g.transport_comparison(model,*batch,args)
            result['batch128_initial_jvps']=full
            result['passed']=small_passed and full['max_relative_error']<.001 and full['min_cosine']>.9999
            result['batch128_audit_status']='complete'
            g.s.save('audit.json',result)
            print('Batch128 JVP max relative error:',full['max_relative_error'],flush=True)
            if not result['passed']:raise RuntimeError('Full-batch audit failed')
        elif args.command=='benchmark':previous.benchmark(args)
        elif args.command=='profile':
            previous.profile(args);resource_summary(args)
        else:
            bench=g.base.read('benchmark.json')
            assert bench['identity']==identity(args)
            if bench['speedup_vs_previous_gpu_backend']<=1:
                raise RuntimeError('Two accumulators did not beat validated fused v2; keep fused v2')
            g.train(args)
    except Exception as exc:
        g.s.save(args.command+'_failure.json',{'identity':identity(args),'error':str(exc),'type':type(exc).__name__})
        raise


if __name__=='__main__':main()
