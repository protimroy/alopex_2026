"""Tune launch geometry only, then audit and benchmark against fused v2."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import torch
import triton
import hfd_fused as fused
from hfd_custom import g
import hfd_custom as harness
from hfd_gpu_core import split
from hfd_fused_core import FusedHFDOptimizer
import hfd_tuned_core as core

BASE_SOURCES=fused.sources
BASE_IDENTITY=fused.identity
TUNING_HASH=None


def sources():
    return {**BASE_SOURCES(),**{n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()
        for n in ['hfd_tuned.py','hfd_tuned_core.py']}}


def hardware_identity(args):
    return {**BASE_IDENTITY(args),'backend':'triton_tuned_geometry_v3',
        'previous_backend':'triton_triple_gemm_v2','tile':None,'num_warps':None,'num_stages':None,
        'configurations':[list(c) for c in core.CONFIGS],
        'geometry':'per channel count; calibrated at batch128, W512',
        'selection_minimum_kernel_speedup':1.03}


def identity(args):
    return {**hardware_identity(args),'tuning_sha256':TUNING_HASH}


def tune(args):
    path=g.s.OUT/'tuning.json'
    if path.exists():
        old=json.loads(path.read_text())
        assert old['identity']==hardware_identity(args),'Incompatible tuning result; preserve it'
        assert old['status']=='complete'
        print('Keeping frozen tuning selection',path,flush=True);return
    all_rows=[];selected={};base_total=0.;chosen_total=0.
    torch.manual_seed(1519)
    with g.c.forward_only_guard():
        for stage in range(1,32):
            channels=stage*16;m=channels*128;b=128;w=512
            x=torch.randn(m,w,device='cuda');weight=torch.randn(w,w,device='cuda')/w**.5
            high,low=split(x);wh,wl=split(weight)
            initial=torch.randn_like(x);active=initial.clone();deriv=torch.randn(b,w,device='cuda')
            operands=(high,low,wh,wl,active,deriv,m,b,w,.5)
            core.launch(*operands,core.CONFIGS[0]);reference=(active-initial).clone()
            records=[]
            for index,cfg in enumerate(core.CONFIGS):
                try:
                    active.copy_(initial);core.launch(*operands,cfg)
                    error=g.s.comparison(active-initial,reference)
                    records.append({'config':index,'passed':error['relative_error']<1e-4,
                                    'delta_comparison':error,'milliseconds':[]})
                except (RuntimeError,triton.runtime.errors.OutOfResources) as exc:
                    if index==0:raise
                    records.append({'config':index,'passed':False,'error':str(exc)})
            for repeat in range(3):
                # Rotate launch order to reduce systematic clock/warmup bias.
                order=records[repeat:]+records[:repeat]
                for record in order:
                    if not record['passed']:continue
                    cfg=core.CONFIGS[record['config']]
                    active.copy_(initial)
                    for _ in range(3):core.launch(*operands,cfg)
                    active.copy_(initial)
                    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(args.kernel_repeats):core.launch(*operands,cfg)
                    end.record();end.synchronize()
                    record['milliseconds'].append(start.elapsed_time(end)/args.kernel_repeats)
            valid=[r for r in records if r['passed']]
            for record in valid:record['median_ms']=statistics.median(record['milliseconds'])
            baseline=next(r for r in valid if r['config']==0)
            best=min(valid,key=lambda r:r['median_ms'])
            if baseline['median_ms']/best['median_ms']<1.03:best=baseline
            selected[str(channels)]=best['config']
            base_total+=baseline['median_ms'];chosen_total+=best['median_ms']
            row={'channels':channels,'M':m,'records':records,'selected_config':best['config']}
            all_rows.append(row)
            g.s.save('tuning_progress.json',{'identity':hardware_identity(args),'rows':all_rows})
            print('stage',stage,'config',best['config'],'kernel speedup',baseline['median_ms']/best['median_ms'],flush=True)
            del x,weight,high,low,wh,wl,initial,active,deriv,operands,reference
    g.s.save('tuning.json',{'identity':hardware_identity(args),'status':'complete','selected':selected,
        'rows':all_rows,'kernel_repeats':args.kernel_repeats,'timing_rounds':3,
        'baseline_sum_kernel_ms':base_total,'selected_sum_kernel_ms':chosen_total,
        'predicted_kernel_only_speedup':base_total/chosen_total,
        'scope':'Synthetic operands at actual 31 residual GEMM shapes; runtime/geometry selection only. No loss, accuracy or test data used. Not a full-step speedup.'})
    print('Predicted GEMM-only speedup:',base_total/chosen_total,flush=True)


def load_tuning(args):
    global TUNING_HASH
    path=g.s.OUT/'tuning.json'
    if not path.exists():raise RuntimeError('Run tune first')
    record=json.loads(path.read_text())
    assert record['identity']==hardware_identity(args) and record['status']=='complete'
    assert set(record['selected'])=={str(i*16) for i in range(1,32)}
    assert all(isinstance(i,int) and 0<=i<len(core.CONFIGS) for i in record['selected'].values())
    core.SELECTED=dict(record['selected'])
    TUNING_HASH=hashlib.sha256(path.read_bytes()).hexdigest()


def audit(args):
    checks=fused.kernel_check()
    # Exercise every selected geometry on a masked output tile as well.
    with g.c.forward_only_guard():
        m,b,w=21,3,96
        x=torch.randn(m,w,device='cuda');weight=torch.randn(w,w,device='cuda')/w**.5
        h,l=split(x);wh,wl=split(weight);initial=torch.randn_like(x);active=initial.clone()
        d=torch.randn(b,w,device='cuda');operands=(h,l,wh,wl,active,d,m,b,w,.5)
        core.launch(*operands,core.CONFIGS[0]);ref=(active-initial).clone();tails=[]
        for index in sorted(set(core.SELECTED.values())):
            active.copy_(initial);core.launch(*operands,core.CONFIGS[index])
            error=g.s.comparison(active-initial,ref)
            assert error['relative_error']<1e-4,error
            tails.append({'config':index,**error})
    g.audit(args)
    result=g.base.read('audit.json');small_passed=result['passed']
    result.update({'passed':False,'batch128_audit_status':'pending','kernel_checks':checks,'selected_geometry_tail_checks':tails})
    g.s.save('audit.json',result)
    batch=g.load_batches(batch=128,count=1)[0]
    g.s.seed_all(1519);model=g.c.ResidualMLP(512,32).cuda()
    full=g.transport_comparison(model,*batch,args)
    result.update({'batch128_initial_jvps':full,'batch128_audit_status':'complete',
        'passed':small_passed and full['max_relative_error']<.001 and full['min_cosine']>.9999})
    g.s.save('audit.json',result)
    if not result['passed']:raise RuntimeError('Full batch numerical gate failed')
    print('Tuned full-batch audit passed:',full['max_relative_error'],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['check','tune','audit','benchmark','profile','train'])
    parser.add_argument('--steps',type=int,default=30)
    parser.add_argument('--kernel-repeats',type=int,default=12)
    args=parser.parse_args();args.mode='split_bf16';args.eager=False
    if args.steps<1 or args.kernel_repeats<1:parser.error('Repeat counts must be positive')
    g.base.verify_frozen();g.c.TANGENT_DTYPE=torch.float32
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    g.s.OUT=g.s.ROOT/'hfd_tuned_results';g.s.OUT.mkdir(parents=True,exist_ok=True)
    g.sources=sources;g.identity=identity;harness.identity=identity
    harness.PreviousOptimizer=FusedHFDOptimizer
    g.step_fn=harness.step_fn
    g.GPUTransport=core.TunedTransport;g.GPUHFDOptimizer=core.TunedHFDOptimizer
    try:
        if args.command=='check':core.offline_compile();return
        if not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU required')
        if args.command=='tune':tune(args);return
        load_tuning(args)
        if args.command=='audit':audit(args)
        elif args.command=='benchmark':harness.benchmark(args)
        elif args.command=='profile':harness.profile(args)
        else:
            bench=g.base.read('benchmark.json')
            assert bench['identity']==identity(args)
            if bench['speedup_vs_previous_gpu_backend']<=1:raise RuntimeError('Tuning did not improve full-step speed; retain fused v2')
            g.train(args)
    except Exception as exc:
        g.s.save(args.command+'_failure.json',{'identity':identity(args),'error':str(exc),'type':type(exc).__name__})
        raise


if __name__=='__main__':main()
