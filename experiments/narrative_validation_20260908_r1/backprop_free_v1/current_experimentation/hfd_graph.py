"""CUDA Graph correctness and full-step speed validation, manual local GPU."""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import statistics
import time
import torch
import hfd_fused as validated
from hfd_custom import g
import hfd_custom as harness
from hfd_fused_core import FusedHFDOptimizer
from hfd_graph_core import GraphHFDOptimizer,TensorControlledAdam

BASE_SOURCES=validated.sources
BASE_IDENTITY=validated.identity
BASE_STEP=g.step_fn


def sources():
    return {**BASE_SOURCES(),**{n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()
        for n in ['hfd_graph.py','hfd_graph_core.py']}}


def identity(args):
    return {**BASE_IDENTITY(args),'backend':'cuda_graph_fused_v2',
        'previous_backend':'triton_triple_gemm_v2','directions':'original RNG outside graph',
        'adam':'FP32 tensor coefficients uploaded each step; explicit update expression',
        'captured':'primal, transport, decode, prior learning, reconstruction, Adam updates',
        'uncaptured':'directions, input copies, coefficient upload, host schedule'}


def step_fn(method,model,args):
    if method=='previous':opt=FusedHFDOptimizer(model,g.base.EXPECTED,1519)
    elif method in ['candidate','capture_eager']:
        opt=GraphHFDOptimizer(model,g.base.EXPECTED,1519,replay=method=='candidate')
    else:return BASE_STEP(method,model,args)
    return lambda x,y:opt.step(x,y,.001)


def check():
    g.base.verify_frozen();torch.set_num_threads(2);torch.manual_seed(1519)
    ref=g.c.ResidualMLP(32,3);got=copy.deepcopy(ref)
    ref.requires_grad_(False);got.requires_grad_(False)
    a=g.c.CoordinateHFDAdam(ref);b=TensorControlledAdam(got)
    errors=[]
    with g.c.forward_only_guard():
        for t in range(1,25):
            lr=[.001,.0004,0.,.0009][(t-1)%4]
            grads=[torch.randn_like(p)*.02 for p in ref.parameters()]
            before=g.flat(ref.parameters()).clone();before_b=g.flat(got.parameters()).clone()
            a.step(grads,lr);b.set_controls(t,lr);b.apply(grads)
            result=g.s.comparison(g.flat(got.parameters())-before_b,g.flat(ref.parameters())-before)
            assert result['relative_error']<.001,result
            assert torch.equal(g.flat(a.m),g.flat(b.m)) and torch.equal(g.flat(a.v),g.flat(b.v))
            errors.append(result['relative_error'])
    print('PASS CPU actuator, changing/zero LR, moments and bias correction; max update error',max(errors),flush=True)
    print('CUDA capture/replay still requires local audit.',flush=True)


def state(opt):
    return list(opt.model.parameters())+opt.actuator.m+opt.actuator.v+opt.credit.priors


def audit_case(batches,checkpoint=None,steps=12):
    g.s.seed_all(1519);model=g.c.ResidualMLP(512,32).cuda()
    if checkpoint:model.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True)['model'])
    r=FusedHFDOptimizer(model,g.base.EXPECTED,1519)
    e=GraphHFDOptimizer(copy.deepcopy(model),g.base.EXPECTED,1519,replay=False)
    q=GraphHFDOptimizer(copy.deepcopy(model),g.base.EXPECTED,1519,replay=True)
    before=g.s.digest(state(q));rng_before=q.credit.rng.get_state().clone()
    q.prepare(*batches[0])
    assert g.s.digest(state(q))==before,'Warmup/capture changed initial parameters, moments or priors'
    assert torch.equal(q.credit.rng.get_state(),rng_before) and q.steps==0 and q.actuator.step_num==0
    direction_reference=g.c.SparseForwardCredit(model,g.base.EXPECTED,1519)
    rows=[];last_hash=None
    with g.c.forward_only_guard():
        for step in range(steps):
            x,y=batches[step%len(batches)]
            lr=[.001,.0008,.0003,0.,.0012,.0001][step%6]
            frames=direction_reference.directions(len(y))
            br=g.flat(r.model.parameters());be=g.flat(e.model.parameters());bq=g.flat(q.model.parameters())
            logits_r=r.step(x,y,lr);logits_e=e.step(x,y,lr);logits_q=q.step(x,y,lr)
            assert all(torch.equal(a,b) for a,b in zip(frames,q.static_directions)),'Wrong/frozen direction sequence'
            assert torch.equal(r.credit.rng.get_state(),q.credit.rng.get_state()),'RNG state mismatch'
            frame_hash=g.s.digest(q.static_directions)
            assert frame_hash!=last_hash,'Repeated directions';last_hash=frame_hash
            dr=g.flat(r.model.parameters())-br;de=g.flat(e.model.parameters())-be;dq=g.flat(q.model.parameters())-bq
            row={'step':step+1,'lr':lr,'directions_sha256':frame_hash,
                'graph_vs_original_update':g.s.comparison(dq,dr),
                'graph_vs_capture_eager_update':g.s.comparison(dq,de),
                'graph_vs_original_logits':g.s.comparison(logits_q,logits_r),
                'graph_vs_capture_eager_logits':g.s.comparison(logits_q,logits_e),
                'original_priors':g.s.comparison(g.flat(q.credit.priors),g.flat(r.credit.priors)),
                'capture_eager_priors':g.s.comparison(g.flat(q.credit.priors),g.flat(e.credit.priors)),
                'm':g.s.comparison(g.flat(q.actuator.m),g.flat(e.actuator.m)),
                'v':g.s.comparison(g.flat(q.actuator.v),g.flat(e.actuator.v))}
            assert row['graph_vs_original_update']['relative_error']<.02,row
            for key in ['graph_vs_capture_eager_update','graph_vs_capture_eager_logits','capture_eager_priors','m','v']:
                assert row[key]['relative_error']<1e-4,row
            assert row['original_priors']['relative_error']<.01,row
            assert q.steps==step+1 and q.actuator.step_num==step+1
            assert all(p.grad is None and not p.requires_grad for p in q.model.parameters())
            rows.append(row)
    return {'batch_size':len(batches[0][1]),'steps':steps,'rows':rows,'setup_seconds':q.setup_seconds,
        'warmup_state_preserved':True,'fresh_directions_verified':True,'forward_guard_active':True}


def audit(args):
    # Close any previous audit until all requested replay checks complete.
    g.s.save('audit.json',{'identity':identity(args),'passed':False,'status':'running'})
    batches=g.load_batches(batch=8)
    results=[audit_case(batches)]
    gc.collect();torch.cuda.empty_cache()
    checkpoint=g.s.ROOT/'hfd_jp_fp32_depth_results/depth32_hfd_1523_final.pt'
    if checkpoint.exists():
        results.append({**audit_case(batches,checkpoint,6),'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest()})
    del batches;gc.collect();torch.cuda.empty_cache()
    results.append(audit_case(g.load_batches(batch=128,count=4),steps=4))
    result={'identity':identity(args),'passed':True,'status':'complete','cases':results,
        'thresholds':{'update_vs_original':.02,'graph_vs_equivalent_eager':1e-4,'prior_vs_original':.01},
        'scope':'Replay safety, changing batches/LR, exact direction sequence, evolving prior/moments. Not full-training accuracy validation.'}
    g.s.save('audit.json',result)
    print('PASS: CUDA Graph replay audit, including full batch128 and zero LR.',flush=True)


def benchmark(args):
    g.require_audit(args);batches=g.load_batches();rows=[];initial_hash=None
    methods=['reference','previous','capture_eager','candidate','adamw']
    for repeat in range(5):
        for method in methods[repeat:]+methods[:repeat]:
            gc.collect();torch.cuda.empty_cache();g.s.seed_all(1519)
            model=g.c.ResidualMLP(512,32).cuda();digest=g.s.digest(model.parameters())
            if initial_hash is None:initial_hash=digest
            assert digest==initial_hash
            step=step_fn(method,model,args)
            print('Warmup/capture',repeat,method,flush=True)
            g.s.sync('cuda');start=time.perf_counter()
            for i in range(3):step(*batches[i])
            g.s.sync('cuda');warmup=time.perf_counter()-start
            torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            for i in range(args.steps):step(*batches[i%len(batches)])
            g.s.sync('cuda');seconds=time.perf_counter()-start
            row={'repeat':repeat,'method':method,'warmup_capture_seconds':warmup,'timed_steps':args.steps,
                'seconds_per_step':seconds/args.steps,'examples_per_second':128*args.steps/seconds,
                'peak_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,
                'peak_reserved_mib':torch.cuda.max_memory_reserved()/1024**2}
            rows.append(row);print(row,flush=True);del step,model
    med={m:statistics.median([r['seconds_per_step'] for r in rows if r['method']==m]) for m in methods}
    result={'identity':identity(args),'rows':rows,'median_seconds_per_step':med,
        'speedup_vs_fp32_reference':med['reference']/med['candidate'],
        'speedup_vs_previous_gpu_backend':med['previous']/med['candidate'],
        'replay_speedup_vs_capture_eager':med['capture_eager']/med['candidate'],
        'candidate_to_adamw_time_ratio':med['candidate']/med['adamw'],
        'initial_parameters_sha256':initial_hash,'batch_hashes':[g.s.digest(b) for b in batches],
        'scope':'Full optimizer steps including fresh RNG, static-buffer copies and LR coefficient upload. Resident input batches, loading/evaluation excluded. Warmup/capture excluded from steady-state timing but separately reported.'}
    g.s.save('benchmark.json',result)
    print('Graph speedup vs fused v2:',result['speedup_vs_previous_gpu_backend'],flush=True)


def profile(args):
    g.require_audit(args);batches=g.load_batches();launches={}
    for method in ['previous','capture_eager','candidate']:
        g.s.seed_all(1519);model=g.c.ResidualMLP(512,32).cuda();step=step_fn(method,model,args)
        for i in range(3):step(*batches[i])
        g.s.sync('cuda')
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True,profile_memory=True,acc_events=True) as prof:
            for x,y in batches:step(x,y)
            g.s.sync('cuda')
        prof.export_chrome_trace(str(g.s.OUT/f'{method}_trace.json'))
        (g.s.OUT/f'{method}_profile.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=40))
        trace=json.loads((g.s.OUT/f'{method}_trace.json').read_text());counts={}
        for event in trace['traceEvents']:
            name=event.get('name','')
            if event.get('cat') in ['cuda_runtime','cuda_driver'] and 'launch' in name.lower():
                counts[name]=counts.get(name,0)+1
        launches[method]=counts
        del trace
        del step,model,prof;gc.collect();torch.cuda.empty_cache()
    g.s.save('launch_summary.json',{'identity':identity(args),'profiled_steps':4,
        'host_launch_api_counts':launches,
        'scope':'Counts are per API; nested driver/runtime calls must not be summed as independent launches. Graph replay reduces host submissions, not the number of GPU operations.'})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['check','audit','benchmark','profile','train'])
    parser.add_argument('--steps',type=int,default=30)
    args=parser.parse_args();args.mode='split_bf16';args.eager=False
    if args.steps<1:parser.error('--steps must be positive')
    g.base.verify_frozen();g.c.TANGENT_DTYPE=torch.float32
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    g.s.OUT=g.s.ROOT/'hfd_graph_results';g.s.OUT.mkdir(parents=True,exist_ok=True)
    g.sources=sources;g.identity=identity;g.GPUHFDOptimizer=GraphHFDOptimizer
    try:
        if args.command=='check':check();return
        if not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU required')
        if args.command=='train':
            b=g.base.read('benchmark.json');assert b['identity']==identity(args)
            if b['speedup_vs_previous_gpu_backend']<=1 or b['replay_speedup_vs_capture_eager']<=1:
                raise RuntimeError('Graph replay did not beat both eager controls')
            g.train(args)
        else:globals()[args.command](args)
    except Exception as exc:
        g.s.save(args.command+'_failure.json',{'identity':identity(args),'error':str(exc),'type':type(exc).__name__})
        raise


if __name__=='__main__':main()
