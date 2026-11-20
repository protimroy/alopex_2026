"""Manual GPU optimization audit, benchmark, profiler and guarded training."""
import argparse
import contextlib
import copy
import gc
import hashlib
import json
from pathlib import Path
import statistics
import time
import torch
import torch.nn.functional as F
import hfd_final_core as c
import hfd_final_support as s
import hfd_jp_scaling as base
from hfd_gpu_core import GPUTransport,GPUHFDOptimizer

REFERENCE_OPTIMIZER=c.HFDOptimizer
BASE_SOURCES=base.scaling_sources
ROOT=s.ROOT/'hfd_gpu_results'


def sources():
    return {**BASE_SOURCES(),**{n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()
            for n in ['hfd_gpu.py','hfd_gpu_core.py']}}


def identity(args):
    return {'sources':sources(),'canonical_sources':s.sources(),'mode':args.mode,
            'compiled':not args.eager,'width':512,'depth':32,'rank':16,
            'tf32':False,'bf16_reduced_precision_reduction':False,'torch':str(torch.__version__),
            'gpu':torch.cuda.get_device_name() if torch.cuda.is_available() else None}


def candidate(model,args,emulate_cpu=False):
    return GPUHFDOptimizer(model,base.EXPECTED,1519,args.mode,not args.eager,emulate_cpu)


def flat(tensors):return torch.cat([t.detach().flatten() for t in tensors])


def transport_comparison(model,images,targets,args,emulate_cpu=False):
    with c.forward_only_guard():
        cache=c.primal_cache(model,images,targets)
        credit=c.SparseForwardCredit(model,base.EXPECTED,1519)
        directions=credit.directions(len(targets))
        ref=c.hidden_directional_jacobians(model,cache,directions)
        engine=GPUTransport(args.mode,not args.eager,emulate_cpu)
        got=engine(model,cache,directions)
        rows=[{'layer':i,**s.comparison(g,r)} for i,(g,r) in enumerate(zip(got,ref))]
    return {'layers':rows,'max_relative_error':max(r['relative_error'] for r in rows),
            'min_cosine':min(r['cosine'] for r in rows)}


def trajectory(model,batches,args,steps=8,emulate_cpu=False):
    ref=copy.deepcopy(model);fast=copy.deepcopy(model)
    ro=REFERENCE_OPTIMIZER(ref,base.EXPECTED,1519)
    fo=candidate(fast,args,emulate_cpu);rows=[]
    with c.forward_only_guard():
        for step in range(steps):
            x,y=batches[step%len(batches)]
            before_r=flat(ref.parameters());before_f=flat(fast.parameters())
            _,rg=ro.credit.gradients(x,y);_,fg=fo.credit.gradients(x,y)
            ro.actuator.step(rg,.001);fo.actuator.step(fg,.001)
            after_r=flat(ref.parameters());after_f=flat(fast.parameters())
            rows.append({'step':step+1,'gradient':s.comparison(flat(fg),flat(rg)),
                'update':s.comparison(after_f-before_f,after_r-before_r),
                'trajectory_delta':s.comparison(after_f-initial_f,after_r-initial_r) if step else s.comparison(after_f-before_f,after_r-before_r),
                'parameters':s.comparison(after_f,after_r),
                'priors':s.comparison(flat(fo.credit.priors),flat(ro.credit.priors))})
            if step==0:initial_r=before_r;initial_f=before_f
        assert all(p.grad is None and not p.requires_grad for p in fast.parameters())
    return rows


def check(args):
    torch.set_num_threads(2)
    for mode in ['fp32','split_bf16']:
        opts=copy.copy(args);opts.mode=mode;opts.eager=True
        s.seed_all(1519);model=c.ResidualMLP(32,16)
        batches=[(torch.randn(4,3072),torch.tensor([0,1,2,3])) for _ in range(2)]
        measured=transport_comparison(model,*batches[0],opts,True)
        rows=trajectory(model,batches,opts,4,True)
        assert measured['max_relative_error']<.001,measured
        assert max(r['update']['relative_error'] for r in rows)<.02,rows
        print(mode,'CPU numerical emulation',measured['max_relative_error'],rows[-1]['update'],flush=True)
    # Regression for compiler elision of BF16 round trips in a fused split.
    opts=copy.copy(args);opts.mode='split_bf16';opts.eager=False
    measured=transport_comparison(model,*batches[0],opts,True)
    assert measured['max_relative_error']<.001,measured
    print('Compiled pointwise / explicit split CPU emulation',measured['max_relative_error'],flush=True)
    with c.forward_only_guard():
        try:torch.ones(1,requires_grad=True).backward()
        except RuntimeError as exc:assert 'prohibited' in str(exc)
        else:raise AssertionError('Guard failed')
    print('PASS: layout, split-product algebra, compiled CPU regression, short optimizer trajectories and guard. CUDA kernels still require local audit.')


def load_batches(batch=128,count=4):
    s.seed_all(1519);loader,_=s.loaders(1519,calibration=True,batch=batch)
    result=[]
    for x,y in loader:
        result.append((x.cuda(),y.cuda()))
        if len(result)==count:break
    return result


def audit(args):
    batches=load_batches(batch=8)
    s.seed_all(1519);model=c.ResidualMLP(512,32).cuda()
    initial=transport_comparison(model,*batches[0],args)
    rows=trajectory(model,batches,args)
    checkpoint=s.ROOT/'hfd_jp_fp32_depth_results/depth32_hfd_1523_final.pt'
    trained=None
    if checkpoint.exists():
        model.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True)['model'])
        trained={'checkpoint':str(checkpoint),'sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                 **transport_comparison(model,*batches[1],args)}
    passed=initial['max_relative_error']<.001 and initial['min_cosine']>.9999
    if trained:passed=passed and trained['max_relative_error']<.001 and trained['min_cosine']>.9999
    passed=passed and all(r['gradient']['relative_error']<.01 and r['update']['relative_error']<.02
                        and r['trajectory_delta']['relative_error']<.02 and r['priors']['relative_error']<.01 for r in rows)
    result={'identity':identity(args),'passed':passed,'reference':'strict FP32 forward transport; no oracle credit',
        'initial_jvps':initial,'trained_checkpoint_jvps':trained,'trajectory':rows,
        'batch_hashes':[s.digest(b) for b in batches],
        'thresholds':{'jvp_relative_error':.001,'jvp_cosine':.9999,'gradient_and_prior_relative_error':.01,'update_and_trajectory_relative_error':.02},
        'scope':'Numerical fidelity only, not evidence of unchanged 50-epoch accuracy.'}
    s.save('audit.json',result)
    print('Audit passed:',passed,'initial JVP max relative error:',initial['max_relative_error'],flush=True)
    if not passed:raise RuntimeError('Numerical audit failed; do not train this backend')


def step_fn(method,model,args):
    if method=='reference':opt=REFERENCE_OPTIMIZER(model,base.EXPECTED,1519)
    elif method=='candidate':opt=candidate(model,args)
    else:opt=base.reference_adam(model,.001)
    def step(x,y):
        if method=='adamw':
            opt.zero_grad(set_to_none=True);logits=model(x)
            F.cross_entropy(logits,y,label_smoothing=.05).backward()  # ADAMW CONTROL ONLY
            opt.step()
        else:opt.step(x,y,.001)
    return step


def require_audit(args):
    path=s.OUT/'audit.json'
    if not path.exists():raise RuntimeError('Run audit first')
    record=json.loads(path.read_text())
    assert record['identity']==identity(args) and record['passed'],'Missing compatible passing audit'


def benchmark(args):
    require_audit(args);batches=load_batches();rows=[];initial_hash=None
    for repeat in range(3):
        methods=['reference','candidate','adamw']
        methods=methods[repeat:]+methods[:repeat]
        for method in methods:
            gc.collect();torch.cuda.empty_cache();s.seed_all(1519)
            model=c.ResidualMLP(512,32).cuda()
            model_hash=s.digest(model.parameters())
            if initial_hash is None:initial_hash=model_hash
            assert model_hash==initial_hash,'Benchmark initialization mismatch'
            step=step_fn(method,model,args)
            print('Warmup',repeat,method,'(first candidate warmup includes compilation)',flush=True)
            s.sync('cuda');start=time.perf_counter()
            for i in range(3):step(*batches[i%len(batches)])
            s.sync('cuda');warmup=time.perf_counter()-start
            torch.cuda.reset_peak_memory_stats();s.sync('cuda');start=time.perf_counter()
            for i in range(args.steps):step(*batches[i%len(batches)])
            s.sync('cuda');seconds=time.perf_counter()-start
            row={'repeat':repeat,'method':method,'warmup_seconds':warmup,
                'timed_steps':args.steps,'seconds_per_step':seconds/args.steps,
                'examples_per_second':128*args.steps/seconds,
                'peak_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,
                'peak_reserved_mib':torch.cuda.max_memory_reserved()/1024**2}
            rows.append(row);print(row,flush=True)
            del step,model
    summary={m:statistics.median([r['seconds_per_step'] for r in rows if r['method']==m]) for m in methods}
    s.save('benchmark.json',{'identity':identity(args),'rows':rows,'median_seconds_per_step':summary,
        'speedup_vs_fp32_reference':summary['reference']/summary['candidate'],
        'candidate_to_adamw_time_ratio':summary['candidate']/summary['adamw'],
        'batch_size':128,'rank':16,'depth':32,'width':512,
        'initial_parameters_sha256':initial_hash,'batch_hashes':[s.digest(b) for b in batches],
        'scope':'Full optimizer steps on four resident calibration batches; compilation, loading, evaluation excluded. Three rotated timing rounds; no accuracy claims.'})
    print('Median speedup vs FP32 reference:',summary['reference']/summary['candidate'],flush=True)


def profile(args):
    require_audit(args);batches=load_batches();s.seed_all(1519)
    for method in ['reference','candidate']:
        model=c.ResidualMLP(512,32).cuda();step=step_fn(method,model,args)
        for i in range(3):step(*batches[i])
        s.sync('cuda')
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True,profile_memory=True) as prof:
            for x,y in batches:step(x,y)
            s.sync('cuda')
        prof.export_chrome_trace(str(s.OUT/f'{method}_trace.json'))
        (s.OUT/f'{method}_profile.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=40))
        del step,model,prof
        gc.collect();torch.cuda.empty_cache()


def train(args):
    require_audit(args)
    path=s.OUT/'benchmark.json'
    if not path.exists():raise RuntimeError('Run benchmark before training')
    bench=json.loads(path.read_text())
    assert bench['identity']==identity(args)
    if bench['speedup_vs_fp32_reference']<=1:raise RuntimeError('Candidate is not faster in the local benchmark; retain reference backend')
    # Separate experimental systems validation. No changes to historical results.
    base.scaling_sources=sources
    c.HFDOptimizer=lambda model,config,seed:GPUHFDOptimizer(model,config,seed,args.mode,not args.eager)
    for seed in base.SEEDS:
        for method,config in [('hfd',base.EXPECTED),('adamw',{'estimator':'adamw','lr':.001})]:
            name=f'depth32_{method}_{seed}'
            if (s.OUT/(name+'.json')).exists():
                assert base.read(name+'.json').get('systems_backend')==identity(args),'Training backend mismatch'
            result=base.train(name,config,seed,50,False,512,32)
            result['systems_backend']=identity(args)
            s.save(name+'.json',result)
    base.report()
    result=base.read('hfd_jp_scaling_results.json')
    result['systems_backend']=identity(args)
    result['numerical_audit']=base.read('audit.json');result['benchmark']=bench
    result['note']='New numerical backend validation. Historical canonical row uses BF16; new depth32 uses the explicitly recorded systems backend.'
    s.save('hfd_jp_scaling_results.json',result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['check','audit','benchmark','profile','train'])
    parser.add_argument('--mode',choices=['fp32','split_bf16'],default='split_bf16')
    parser.add_argument('--eager',action='store_true',help='Disable pointwise compilation for an explicit ablation')
    parser.add_argument('--steps',type=int,default=20)
    args=parser.parse_args()
    if args.steps<1:parser.error('--steps must be positive')
    base.verify_frozen();c.TANGENT_DTYPE=torch.float32
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    s.OUT=ROOT/(args.mode+('_eager' if args.eager else '_compiled'));s.OUT.mkdir(parents=True,exist_ok=True)
    if args.command=='check':check(args);return
    if not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU required; no CPU timing fallback')
    try:globals()[args.command](args)
    except Exception as exc:
        s.save(args.command+'_failure.json',{'identity':identity(args),'error':str(exc),'type':type(exc).__name__})
        raise


if __name__=='__main__':main()
