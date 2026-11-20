"""Fused primal experiment, with equally optimized reverse-mode AdamW controls."""
import argparse,copy,gc,hashlib,json,time,statistics,traceback
from pathlib import Path
import torch
import hfd_batched as previous
import hfd_actuator as harness
from hfd_batched_core import BatchedGraphHFDOptimizer
from hfd_primal_core import PrimalGraphHFDOptimizer,primal_cache,activation,activation_kernel,norm_kernel

g=previous.g


def identity():
    r=previous.identity()
    for name in ['hfd_primal.py','hfd_primal_core.py','hfd_primal_adamw.py']:
        r['sources'][name]=hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    r.update(backend='fused_activation_native_normalization',success_criterion='At least 10% HFD step reduction; report ratio against fastest matched AdamW',
             change='Native GELU and derivative special-function terms; fused derivative epilogue and residual; native normalization; exact activation audit required')
    return r


def provenance():
    p=g.s.ROOT/'hfd_batched_results/audit.json';a=json.loads(p.read_text());expected=previous.identity()
    if not torch.cuda.is_available():expected['gpu']=a['identity']['gpu']
    assert a['passed'] and a['identity']==expected,'Batched audit stale'
    assert a['parent_audit_sha256']==previous.provenance()
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cache_case(device,width=32,depth=3):
    torch.manual_seed(1519);m=g.c.ResidualMLP(width,depth).to(device)
    x=torch.randn(7,3072,device=device);y=torch.arange(7,device=device)
    with g.c.forward_only_guard():
        a=g.c.primal_cache(m,x,y);b=primal_cache(m,x,y,emulate=device=='cpu')
    def flatten(v):
        if torch.is_tensor(v):return [v]
        return [t for item in v for t in flatten(item)]
    rows={key:g.s.comparison(g.flat(flatten(b[key])),g.flat(flatten(a[key]))) for key in a}
    assert max(v['relative_error'] for v in rows.values())<1e-4,rows
    return rows


def activation_case():
    torch.manual_seed(1519)
    a=torch.cat([torch.randn(65536,device='cuda')*3,
                 torch.linspace(-12,12,65536,device='cuda')]).reshape(-1,512)
    h=torch.randn_like(a);rows=[]
    with g.c.forward_only_guard():
        for residual in [False,True]:
            out,d=activation(a,h if residual else None,.5 if residual else 1.)
            expected=torch.nn.functional.gelu(a)
            if residual:expected=h+.5*expected
            derivative=g.c.gelu_prime(a)
            row={'residual':residual,'output':g.s.comparison(out,expected),
                 'derivative':g.s.comparison(d,derivative),
                 'output_max_abs':(out-expected).abs().max().item(),
                 'derivative_max_abs':(d-derivative).abs().max().item(),
                 'output_exact':torch.equal(out,expected),'derivative_exact':torch.equal(d,derivative)}
            rows.append(row)
            assert row['output_exact'] and row['derivative_exact'],row
    return rows


def offline_compile():
    import triton
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    from hfd_primal_adamw import activation_backward,norm_backward
    specs=[(activation_kernel,['V','E','T','H','O','D'],dict(N=3584,S=.5,RES=True,B=256)),
           (activation_kernel,['V','E','T','H','O','D'],dict(N=3584,S=1.,RES=False,B=256)),
           (norm_kernel,['X','Y','R'],dict(W=512,B=512)),
           (activation_backward,['G','D','O'],dict(N=3584,S=.5,B=256)),
           (norm_backward,['G','Y','R','O'],dict(W=512,B=512))]
    for kernel,pointers,const in specs:
        compiled=triton.compile(ASTSource(kernel,{k:'*fp32' for k in pointers},constexprs=const),
            target=GPUTarget('cuda',86,32),options={'num_warps':4,'enable_fp_fusion':False})
        assert compiled.asm['cubin']
    print('PASS: forward and AdamW backward kernels compile for sm86.')


def make(method,model,seed=1519):
    if method=='hfd_graph':return PrimalGraphHFDOptimizer(model,g.base.EXPECTED,seed)
    if method=='hfd_previous':return BatchedGraphHFDOptimizer(model,g.base.EXPECTED,seed)
    from hfd_adamw_systems import AdamWSystem
    if method=='adamw_primal_graph':
        from hfd_primal_adamw import install
        install(model)
    return AdamWSystem(model,replay=True,fused=True)


def adam_audit(checkpoint=None):
    from hfd_primal_adamw import install
    data=g.load_batches(batch=128,count=4);g.s.seed_all(1519)
    m=g.c.ResidualMLP(512,32).cuda()
    if checkpoint:m.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True)['model'])
    n=install(copy.deepcopy(m));x,y=data[0]
    loss=lambda model:torch.nn.functional.cross_entropy(model(x),y,label_smoothing=.05)
    a=torch.autograd.grad(loss(m),list(m.parameters()));b=torch.autograd.grad(loss(n),list(n.parameters()))
    gradient=g.s.comparison(g.flat(b),g.flat(a));assert gradient['relative_error']<1e-4,gradient
    old=make('adamw_graph',m);new=make('adamw_primal_graph',n);rows=[]
    before=g.s.digest(n.parameters());new.prepare(x,y);assert g.s.digest(n.parameters())==before
    for t in range(25):
        x,y=data[t%4];lr=[.001,.0004,0.,.0008][t%4]
        pa=g.flat(m.parameters());pb=g.flat(n.parameters())
        old.step(x,y,lr);new.step(x,y,lr)
        row={'step':t+1,'update':g.s.comparison(g.flat(n.parameters())-pb,g.flat(m.parameters())-pa),
             'parameters':g.s.comparison(g.flat(n.parameters()),g.flat(m.parameters()))}
        for key in ['exp_avg','exp_avg_sq']:
            row[key]=g.s.comparison(g.flat([new.optimizer.state[p][key] for p in n.parameters()]),
                                    g.flat([old.optimizer.state[p][key] for p in m.parameters()]))
        assert row['update']['relative_error']<.002,row
        assert row['parameters']['relative_error']<1e-5,row
        assert max(row[k]['relative_error'] for k in ['exp_avg','exp_avg_sq'])<.001,row
        rows.append(row)
    return dict(gradient=gradient,trajectory=rows)


def audit():
    report=dict(identity=identity(),passed=False,status='running',stage='provenance',cases=[])
    def stage(name):
        report['stage']=name
        g.s.save('audit.json',report)
        print('Audit:',name,flush=True)
    old,new=harness.LookaheadGraphHFDOptimizer,harness.ActuatorGraphHFDOptimizer
    try:
        stage('provenance');report['parent_audit_sha256']=provenance()
        stage('cuda_activation');report['activation']=activation_case()
        stage('cuda_cache');report['cache']=cache_case('cuda',512,32)
        checkpoint=g.s.ROOT/'hfd_jp_fp32_depth_results/depth32_hfd_1523_final.pt'
        if not checkpoint.exists():raise FileNotFoundError(checkpoint)
        harness.LookaheadGraphHFDOptimizer=BatchedGraphHFDOptimizer
        harness.ActuatorGraphHFDOptimizer=PrimalGraphHFDOptimizer
        for label,ck in [('initial',None),('trained',checkpoint)]:
            case={'checkpoint':label};report['cases'].append(case)
            stage(label+'_hfd_trajectory');case['hfd']=harness.trajectory(ck)
            gc.collect();torch.cuda.empty_cache()
            stage(label+'_adamw_gradient_and_trajectory');case['adamw']=adam_audit(ck)
            gc.collect();torch.cuda.empty_cache()
        report.update(passed=True,status='complete',stage='complete',
            scope='Local cache and AdamW gradient audits; 25-step HFD and AdamW graph trajectories at initialization and trained weights. Not full-training parity.')
        g.s.save('audit.json',report)
    except Exception as exc:
        report.update(status='failed',error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc())
        g.s.save('audit.json',report)
        print('Audit failed at',report['stage'],'— details saved in hfd_primal_results/audit.json',flush=True)
        raise
    finally:
        harness.LookaheadGraphHFDOptimizer=old;harness.ActuatorGraphHFDOptimizer=new
    print('PASS: fused cache, AdamW backward, HFD and AdamW trajectories.')


def require_audit():
    path=g.s.OUT/'audit.json'
    if not path.exists():
        raise RuntimeError('No primal audit found. Run hfd_primal.py audit first.')
    a=json.loads(path.read_text())
    if not a.get('passed'):
        detail=a.get('error','Original failure was not recorded; rerun hfd_primal.py audit.')
        raise RuntimeError(f"Primal audit did not pass (stage: {a.get('stage','unknown')}). {detail}")
    current=identity()
    if a['identity']!=current:
        changed=[key for key in set(a['identity'])|set(current) if a['identity'].get(key)!=current.get(key)]
        raise RuntimeError(f'Primal audit is stale; changed identity fields: {changed}. Rerun hfd_primal.py audit.')
    if a['parent_audit_sha256']!=provenance():
        raise RuntimeError('Parent audit changed. Rerun hfd_primal.py audit.')


def benchmark(args):
    require_audit();data=g.load_batches(batch=128,count=4);rows=[]
    methods=['hfd_previous','hfd_graph','adamw_graph','adamw_primal_graph']
    hashes=[]
    for repeat in range(4):
        for method in methods[repeat:]+methods[:repeat]:
            gc.collect();torch.cuda.empty_cache();g.s.seed_all(1519)
            m=g.c.ResidualMLP(512,32).cuda();hashes.append(g.s.digest(m.parameters()));opt=make(method,m)
            start=time.perf_counter()
            for t in range(16):opt.step(*data[t%4],.001)
            torch.cuda.synchronize();warmup=time.perf_counter()-start
            torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            for t in range(args.steps):opt.step(*data[t%4],.001)
            torch.cuda.synchronize();seconds=(time.perf_counter()-start)/args.steps
            row=dict(repeat=repeat,method=method,seconds_per_step=seconds,examples_per_second=128/seconds,
                     warmup_capture_seconds=warmup,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
            rows.append(row);print(row,flush=True);del opt,m
    assert len(set(hashes))==1
    med={method:statistics.median(r['seconds_per_step'] for r in rows if r['method']==method) for method in methods}
    reduction=1-med['hfd_graph']/med['hfd_previous'];ratio=med['hfd_graph']/min(med[m] for m in methods if m.startswith('adamw'))
    result=dict(identity=identity(),rows=rows,median_seconds_per_step=med,time_reduction_fraction=reduction,
                ten_percent_target_passed=reduction>=.1,candidate_to_best_adamw_ratio=ratio,initial_sha256=hashes[0],
                scope='Resident-input complete steps, warmup excluded; both original and fused-primal graph AdamW controls')
    g.s.save('benchmark.json',result);print('HFD reduction:',reduction,'ratio to best AdamW:',ratio)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['check','audit','benchmark','profile'])
    p.add_argument('--steps',type=int,default=512);args=p.parse_args()
    if args.steps<8 or args.steps%8:p.error('--steps must be a positive multiple of eight')
    g.base.verify_frozen();g.c.TANGENT_DTYPE=torch.float32
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    g.s.OUT=g.s.ROOT/'hfd_primal_results';g.s.OUT.mkdir(exist_ok=True)
    if args.command=='check':
        provenance();torch.set_num_threads(2);cache_case('cpu');offline_compile()
        print('PASS: CPU cache emulation; CUDA numerical audit pending.');return
    if not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU required')
    if args.command=='audit':audit()
    elif args.command=='benchmark':benchmark(args)
    else:
        import hfd_lookahead as profile
        profile.identity=identity;profile.make=make;profile.require_audit=require_audit;profile.profile()


if __name__=='__main__':main()
