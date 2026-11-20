"""Frozen HFD-JP v1.0 quality scaling. Manual GPU execution only.

The training loop is copied from the canonical driver, changing only model
shape and recording scaling provenance. The canonical core is not modified.
"""
import argparse
import contextlib
import gc
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
import torch
import torch.nn.functional as F
import hfd_final_core as c
import hfd_final_support as s
from hfd_final_cifar10 import reference_adam

CANONICAL=s.ROOT/'hfd_final_results'
OUT=s.ROOT/'hfd_jp_scaling_results'
CASES={'depth16':(512,16),'depth32':(512,32),'depth64':(512,64),
       'width1024':(1024,7),'width2048':(2048,7)}
SEEDS=[1523,1524,1525]
EXPECTED={'estimator':'control_variate','rank':16,'lr':.001,'prior_rate':1.,'correction':False}

def read(name):return json.loads((s.OUT/name).read_text())

def scaling_sources():
    return {name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
            for name in ['hfd_jp_scaling.py','hfd_jp_scaling_oracle.py']}

def verify_frozen():
    frozen=json.loads((CANONICAL/'frozen_algorithm.json').read_text())
    assert frozen['name']=='jacobian_prior16' and frozen['config']==EXPECTED
    assert frozen['sources']==s.sources(),'Canonical implementation changed; do not call this an unchanged scaling run'
    return frozen

def train(name,config,seed,epochs,calibration,width,depth):
    path=s.OUT/(name+'.json')
    identity={'config':config,'seed':seed,'epochs':epochs,'calibration':calibration,'sources':s.sources(),'width':width,'depth':depth,'scaling_sources':scaling_sources()}
    if path.exists():
        existing=read(name+'.json')
        assert existing['identity']==identity,'Existing run is incompatible; preserve it and use a separate output directory'
        assert existing['status']=='complete' and (s.OUT/(name+'_final.pt')).exists()
        print('Keeping completed run',name,flush=True);return existing
    s.seed_all(seed);gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    train_loader,eval_loader=s.loaders(seed,calibration=calibration)
    model=c.ResidualMLP(width,depth).cuda()
    init_hash=s.digest(model.parameters())
    is_hfd=config['estimator']!='adamw'
    optimizer=c.HFDOptimizer(model,config,seed) if is_hfd else reference_adam(model,config['lr'])
    total_steps=epochs*len(train_loader);steps=0;curve=[];batch_hash=None
    progress=s.OUT/(name+'_progress.json')
    if progress.exists():progress.rename(s.OUT/(name+f'_interrupted_{time.time_ns()}.json'))
    s.sync('cuda');start=time.perf_counter()
    guard=c.forward_only_guard() if is_hfd else contextlib.nullcontext()
    with guard:
        for epoch in range(1,epochs+1):
            s.sync('cuda');t0=time.perf_counter();loss_sum=0.;correct=0;seen=0
            for images,targets in train_loader:
                if batch_hash is None:batch_hash=s.digest([images,targets])
                images,targets=images.cuda(non_blocking=True),targets.cuda(non_blocking=True)
                steps+=1;lr=c.cosine_lr(config['lr'],steps,total_steps)
                if is_hfd:
                    logits=optimizer.step(images,targets,lr)
                    loss=F.cross_entropy(logits,targets,label_smoothing=.05)
                else:
                    optimizer.zero_grad(set_to_none=True)
                    logits=model(images);loss=F.cross_entropy(logits,targets,label_smoothing=.05)
                    loss.backward()  # ADAMW CONTROL ONLY; never executed by HFD.
                    for pg in optimizer.param_groups:pg['lr']=lr
                    optimizer.step()
                value=loss.item()
                if not math.isfinite(value):
                    s.save(name+'_failure.json',{'identity':identity,'step':steps,'nonfinite_loss':True})
                    raise FloatingPointError(f'{name}: nonfinite loss; no automatic success/freeze')
                loss_sum+=value*len(targets);correct+=(logits.argmax(-1)==targets).sum().item();seen+=len(targets)
            s.sync('cuda');seconds=time.perf_counter()-t0
            states=list(model.parameters())
            if is_hfd:states+=optimizer.actuator.m+optimizer.actuator.v+optimizer.credit.priors
            assert all(t.dtype==torch.float32 for t in states)
            if not all(bool(torch.isfinite(t).all()) for t in states):
                s.save(name+'_failure.json',{'identity':identity,'step':steps,'nonfinite_state':True})
                raise FloatingPointError(f'{name}: nonfinite parameter/optimizer state')
            t_eval=time.perf_counter();evaluation=s.evaluate(model,eval_loader,'cuda');s.sync('cuda')
            assert math.isfinite(evaluation['loss'])
            curve.append(dict(epoch=epoch,train_loss=loss_sum/seen,train_accuracy=correct/seen,
                evaluation_loss=evaluation['loss'],evaluation_smoothed_loss=evaluation['smoothed_loss'],
                evaluation_accuracy=evaluation['accuracy'],training_seconds=seconds,
                evaluation_seconds=time.perf_counter()-t_eval,examples=seen,last_lr=lr))
            s.save(name+'_progress.json',{'identity':identity,'curve':curve})
            print(f"{name} {epoch:02d}/{epochs} train={correct/seen:.4f} eval={evaluation['accuracy']:.4f} loss={loss_sum/seen:.4f} sec={seconds:.2f}",flush=True)
    s.sync('cuda');wall=time.perf_counter()-start
    training_seconds=sum(r['training_seconds'] for r in curve);examples=sum(r['examples'] for r in curve)
    # Measure the same final checkpoint on clean train and evaluation transforms.
    # This diagnostic is excluded from the training-time metric.
    clean_loader,_=s.loaders(seed,calibration=calibration,batch=512,clean_train=True)
    clean=s.evaluate(model,clean_loader,'cuda')
    last=curve[-1];best=max(curve,key=lambda r:r['evaluation_accuracy'])
    result={'status':'complete','identity':identity,'method':config['estimator'],'seed':seed,'epochs':epochs,
        'steps':steps,'evaluation_split':'held_out_training_validation' if calibration else 'official_test',
        'final_train_loss':last['train_loss'],'final_train_accuracy':last['train_accuracy'],
        'final_evaluation_loss':last['evaluation_loss'],'final_evaluation_accuracy':last['evaluation_accuracy'],
        'best_evaluation_accuracy':best['evaluation_accuracy'],'best_evaluation_epoch':best['epoch'],
        'clean_train':clean,'total_seconds':wall,'training_seconds':training_seconds,
        'seconds_per_epoch':wall/epochs,'training_seconds_per_epoch':training_seconds/epochs,
        'examples_per_second':examples/wall,'training_examples_per_second':examples/training_seconds,
        'peak_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,
        'peak_reserved_mib':torch.cuda.max_memory_reserved()/1024**2,
        'nan_or_divergence':False,'uses_reverse_mode_credit':not is_hfd,
        'strict_forward_guard_active':is_hfd,'initial_parameters_sha256':init_hash,
        'first_augmented_batch_sha256':batch_hash,'curve':curve}
    torch.save({'model':model.state_dict(),'identity':identity},s.OUT/(name+'_final.pt'))
    s.save(name+'.json',result)
    return result


def provenance(case):
    return {'case':case,'shape':list(CASES[case]),'canonical_sources':s.sources(),
            'scaling_sources':scaling_sources(),'config':EXPECTED}


def preflight(case):
    width,depth=CASES[case];rows={}
    for method in ['hfd','adamw']:
        s.seed_all(1519);gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        loader,_=s.loaders(1519,calibration=True)
        images,targets=next(iter(loader));images,targets=images.cuda(),targets.cuda()
        model=c.ResidualMLP(width,depth).cuda()
        optimizer=c.HFDOptimizer(model,EXPECTED,1519) if method=='hfd' else reference_adam(model,.001)
        times=[]
        for step in range(5):
            s.sync('cuda');start=time.perf_counter()
            if method=='hfd':
                logits=optimizer.step(images,targets,.001)
            else:
                optimizer.zero_grad(set_to_none=True);logits=model(images)
                F.cross_entropy(logits,targets,label_smoothing=.05).backward()  # CONTROL ONLY
                optimizer.step()
            s.sync('cuda')
            if step>=2:times.append(time.perf_counter()-start)
            if not bool(torch.isfinite(logits).all()):raise FloatingPointError('Nonfinite preflight logits')
        seconds=statistics.mean(times)
        rows[method]={'seconds_per_step':seconds,'examples_per_second':128/seconds,
            'compute_only_50_epoch_hours':seconds*(50000//128)*50/3600,
            'peak_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,
            'peak_reserved_mib':torch.cuda.max_memory_reserved()/1024**2,
            'parameters':sum(p.numel() for p in model.parameters())}
        del optimizer,model,images,targets,logits,loader
    return {'passed':True,'methods':rows,'batch_size':128,'warmup_steps':2,'timed_steps':3,
            'rank_per_layer':16,'rank_fraction':16/width,'injected_channels':16*depth,
            'tangent_dense_matmul_flops_per_step':2*128*16*(width**2*depth*(depth-1)//2+depth*width*10),
            'flop_scope':'Analytic tangent dense products only; multiply-add counts as 2. Excludes primal, elementwise JVP, reconstruction and optimizer.',
            'note':'Repeated training batch; compute estimate excludes loading and evaluation.'}


def instrument(command,cases):
    for case in cases:
        name=f'{command}_{case}.json';identity=provenance(case)
        if (s.OUT/name).exists():
            old=read(name)
            assert old['identity']==identity,'Stale instrumentation; preserve old output before rerunning'
            if old.get('passed'):print('Keeping',name,flush=True);continue
        try:
            if command=='audit':
                from hfd_jp_scaling_oracle import audit
                loader,_=s.loaders(1519,calibration=True,batch=8)
                images,targets=next(iter(loader))
                result=audit(*CASES[case],images,targets)
            else:result=preflight(case)
        except (torch.cuda.OutOfMemoryError,FloatingPointError) as exc:
            result={'passed':False,'failure_type':type(exc).__name__,'error':str(exc)}
        result['identity']=identity;s.save(name,result)
        print(name,json.dumps(result),flush=True)
        gc.collect();torch.cuda.empty_cache()


def run(cases):
    for case in cases:
        for command in ['audit','preflight']:
            path=s.OUT/f'{command}_{case}.json'
            if not path.exists():raise RuntimeError(f'Run {command} for {case} first')
            gate=read(path.name)
            assert gate['identity']==provenance(case),'Instrumentation provenance mismatch'
            if not gate['passed']:raise RuntimeError(f'{case} blocked by {command}; recorded failure is not an accuracy result')
        for seed in SEEDS:
            for method,config in [('hfd',EXPECTED),('adamw',{'estimator':'adamw','lr':.001})]:
                name=f'{case}_{method}_{seed}'
                try:train(name,config,seed,50,False,*CASES[case])
                except (torch.cuda.OutOfMemoryError,FloatingPointError) as exc:
                    s.save(name+'_failure.json',{'identity':provenance(case),'seed':seed,
                        'method':method,'failure_type':type(exc).__name__,'error':str(exc)})
                    gc.collect();torch.cuda.empty_cache()
        report()


def summary(values):
    return {'mean':statistics.mean(values),'sample_std':statistics.stdev(values) if len(values)>1 else None}


def report():
    cases={};lines=['# Frozen HFD-JP v1.0 scaling','',
        'Final-epoch accuracy; three matched seeds. Gaps are AdamW minus HFD in percentage points.',
        'Minimum threshold: mean gap ≤5 pp. Strong threshold: ≤2 pp. No algorithm selection.', '',
        '| Case | W | Hidden stages | Status | HFD % | AdamW % | Gap pp |',
        '|---|---:|---:|---|---:|---:|---:|']
    for case,shape in {'canonical':(512,7),**CASES}.items():
        root=CANONICAL if case=='canonical' else s.OUT
        pairs=[];missing=[]
        for seed in SEEDS:
            names=[f'final_{m}_{seed}.json' if case=='canonical' else f'{case}_{m}_{seed}.json' for m in ['hfd','adamw']]
            if not all((root/n).exists() for n in names):missing.append(seed);continue
            h,a=[json.loads((root/n).read_text()) for n in names]
            if h.get('status')!='complete' or a.get('status')!='complete':missing.append(seed);continue
            for key in ['initial_parameters_sha256','first_augmented_batch_sha256']:
                assert h[key]==a[key],f'Matched control failed: {case} {seed} {key}'
            assert h['identity']['config']==EXPECTED
            assert a['identity']['config']=={'estimator':'adamw','lr':.001}
            assert h['identity']['sources']==a['identity']['sources']==s.sources()
            for record in [h,a]:
                assert record['identity']['seed']==seed and record['epochs']==50
                assert record['identity']['calibration'] is False
            if case!='canonical':
                for record in [h,a]:
                    assert record['identity']['scaling_sources']==scaling_sources()
                    assert (record['identity']['width'],record['identity']['depth'])==shape
            assert h['strict_forward_guard_active'] and not h['uses_reverse_mode_credit']
            pairs.append({'seed':seed,'hfd':h,'adamw':a,
                'gap_pp':100*(a['final_evaluation_accuracy']-h['final_evaluation_accuracy'])})
        row={'width':shape[0],'hidden_stages':shape[1],'rank_per_layer':[16]*shape[1],
             'rank_fraction':16/shape[0],'status':'complete' if len(pairs)==3 else 'incomplete',
             'missing_paired_seeds':missing,'per_seed':pairs}
        if len(pairs)==3:
            for method in ['hfd','adamw']:
                row[method+'_accuracy_percent']=summary([100*p[method]['final_evaluation_accuracy'] for p in pairs])
            row['gap_pp']=summary([p['gap_pp'] for p in pairs])
            row['minimum_passed']=row['gap_pp']['mean']<=5
            row['strong_passed']=row['gap_pp']['mean']<=2
            for metric in ['training_seconds','total_seconds','peak_allocated_mib','training_examples_per_second']:
                row[metric]={m:summary([p[m][metric] for p in pairs]) for m in ['hfd','adamw']}
            def fmt(key):
                v=row[key];return f"{v['mean']:.2f} ± {v['sample_std']:.2f}"
            cells=[fmt('hfd_accuracy_percent'),fmt('adamw_accuracy_percent'),fmt('gap_pp')]
        else:cells=['—']*3
        cases[case]=row
        lines.append(f"| {case} | {shape[0]} | {shape[1]} | {row['status']} | {' | '.join(cells)} |")
    baseline=cases['canonical'].get('gap_pp',{}).get('mean')
    for row in cases.values():
        if baseline is not None and 'gap_pp' in row:row['gap_change_from_canonical_pp']=row['gap_pp']['mean']-baseline
    instrumentation={p.name:json.loads(p.read_text()) for pattern in ['audit_*.json','preflight_*.json','*_failure.json'] for p in s.OUT.glob(pattern)}
    result={'algorithm':'HFD-JP v1.0','config':EXPECTED,'canonical_sources':s.sources(),
        'scaling_sources':scaling_sources(),'seeds':SEEDS,'epochs':50,'batch':128,
        'selection':'none; frozen algorithm and matched fixed AdamW learning rate',
        'cases':cases,'instrumentation_and_failures':instrumentation,
        'limitations':['One architecture and dataset; no general deep-network claim.',
            'AdamW LR remains canonical .001; not independently retuned for each shape.',
            'Preflight times are compute-only estimates, not full-run measurements.']}
    s.save('hfd_jp_scaling_results.json',result)
    (s.OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)


def check():
    import ast
    import hfd_final_cifar10 as original
    def function_text(path):
        source=Path(path).read_text()
        node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='train')
        return ast.get_source_segment(source,node)
    expected=function_text(original.__file__).replace(
        'def train(name,config,seed,epochs,calibration):',
        'def train(name,config,seed,epochs,calibration,width,depth):').replace(
        "'sources':s.sources()}","'sources':s.sources(),'width':width,'depth':depth,'scaling_sources':scaling_sources()}").replace(
        'model=c.ResidualMLP().cuda()','model=c.ResidualMLP(width,depth).cuda()')
    assert function_text(__file__)==expected,'Training loop drifted from canonical implementation'
    torch.set_num_threads(2)
    for depth in [3,16]:
        model=c.ResidualMLP(32,depth)
        optimizer=c.HFDOptimizer(model,EXPECTED,1519)
        images=torch.randn(2,3072);targets=torch.tensor([1,2])
        with c.forward_only_guard():logits=optimizer.step(images,targets,.001)
        assert bool(torch.isfinite(logits).all()) and all(p.grad is None for p in model.parameters())
        assert len(optimizer.credit.priors)==depth
    from hfd_jp_scaling_oracle import audit
    saved=c.TANGENT_DTYPE
    try:
        c.TANGENT_DTYPE=torch.float32
        result=audit(32,16,images,targets,device='cpu')
        assert result['passed'] and result['maximum_relative_error']<1e-4,result
    finally:c.TANGENT_DTYPE=saved
    print('PASS: canonical hashes, unchanged training loop, guarded CPU depth steps, FP32 diagnostic.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['check','audit','preflight','run','report'])
    parser.add_argument('--cases',nargs='+',choices=list(CASES),default=list(CASES))
    args=parser.parse_args();verify_frozen();s.OUT=OUT;s.OUT.mkdir(parents=True,exist_ok=True)
    if args.command=='check':check()
    elif args.command=='report':report()
    else:
        if not torch.cuda.is_available():raise RuntimeError('CUDA required for real CIFAR-10 scaling')
        if args.command=='run':run(args.cases)
        else:instrument(args.command,args.cases)


if __name__=='__main__':main()
