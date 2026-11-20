"""Matched systems comparison: eager/graph HFD and original/fused/graph AdamW."""
import argparse
import copy
import gc
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
import torch
import hfd_graph as graph_driver
from hfd_graph import g
from hfd_graph_core import GraphHFDOptimizer
from hfd_fused_core import FusedHFDOptimizer
from hfd_adamw_systems import AdamWSystem

METHODS=['hfd_eager','hfd_graph','adamw_original','adamw_fused','adamw_graph']


def sources():
    return {**graph_driver.sources(),**{n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()
        for n in ['hfd_fair.py','hfd_adamw_systems.py']}}


def identity():
    return {'sources':sources(),'canonical_sources':g.s.sources(),'torch':str(torch.__version__),
        'gpu':torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        'width':512,'depth':32,'batch':128,'rank':16,'tf32':False,
        'policy':'FP32 primals/parameters/moments in both methods; audited split-BF16 HFD tangent products; no AMP forward',
        'adamw_fusion':True,'graph_replay_available_to_both':True}


def hfd_audit_provenance():
    path=g.s.ROOT/'hfd_graph_results/audit.json';r=json.loads(path.read_text())
    assert r['passed'],'Existing HFD graph audit did not pass'
    for group in ['sources','canonical_sources']:
        for n,h in r['identity'][group].items():
            assert hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest()==h,n
    assert r['identity']['torch']==str(torch.__version__)
    if torch.cuda.is_available():assert r['identity']['gpu']==torch.cuda.get_device_name()
    return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def make(method,model,seed=1519):
    if method=='hfd_eager':return FusedHFDOptimizer(model,g.base.EXPECTED,seed)
    if method=='hfd_graph':return GraphHFDOptimizer(model,g.base.EXPECTED,seed)
    return AdamWSystem(model,replay=method=='adamw_graph',fused=None if method=='adamw_original' else True)


def check():
    g.base.verify_frozen();hfd_audit_provenance();torch.set_num_threads(2)
    torch.manual_seed(1519);a=g.c.ResidualMLP(32,3);b=copy.deepcopy(a)
    r=make('adamw_original',a);f=make('adamw_fused',b)
    for lr in [.001,.0004,0.,.0008,.0001]:
        x=torch.randn(4,3072);y=torch.tensor([0,1,2,3])
        br=g.flat(a.parameters());bf=g.flat(b.parameters())
        r.step(x,y,lr);f.step(x,y,lr)
        error=g.s.comparison(g.flat(b.parameters())-bf,g.flat(a.parameters())-br)
        assert error['relative_error']<.01,error
    print('PASS: fused AdamW CPU trajectory with changing/zero LR; HFD audit provenance unchanged.')


def audit_case(batch=8,steps=12,checkpoint=None):
    data=g.load_batches(batch=batch,count=4);g.s.seed_all(1519)
    initial=g.c.ResidualMLP(512,32).cuda()
    if checkpoint:initial.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True)['model'])
    r=make('adamw_original',initial);f=make('adamw_fused',copy.deepcopy(initial));q=make('adamw_graph',copy.deepcopy(initial))
    initial_hash=g.s.digest(q.model.parameters());q.prepare(*data[0])
    assert g.s.digest(q.model.parameters())==initial_hash,'Capture changed initial weights'
    assert all(bool((t==0).all()) for state in q.optimizer.state.values() for t in state.values() if torch.is_tensor(t))
    rows=[]
    for t in range(steps):
        x,y=data[t%len(data)];lr=[.001,.0008,.0003,0.,.0012,.0001][t%6]
        br=g.flat(r.model.parameters());bf=g.flat(f.model.parameters());bq=g.flat(q.model.parameters())
        r.step(x,y,lr);f.step(x,y,lr);q.step(x,y,lr)
        dr=g.flat(r.model.parameters())-br;df=g.flat(f.model.parameters())-bf;dq=g.flat(q.model.parameters())-bq
        row={'step':t+1,'lr':lr,'fused_vs_original':g.s.comparison(df,dr),
             'graph_vs_fused':g.s.comparison(dq,df),'graph_vs_original':g.s.comparison(dq,dr)}
        assert max(row[k]['relative_error'] for k in ['fused_vs_original','graph_vs_original'])<.01,row
        assert row['graph_vs_fused']['relative_error']<1e-4,row
        for qp in q.model.parameters():
            assert int(q.optimizer.state[qp]['step'].item())==t+1,'Frozen Adam step counter'
        for key in ['exp_avg','exp_avg_sq']:
            ft=g.flat([f.optimizer.state[p][key] for p in f.model.parameters()])
            qt=g.flat([q.optimizer.state[p][key] for p in q.model.parameters()])
            row[key]=g.s.comparison(qt,ft)
            assert row[key]['relative_error']<1e-4,row
        rows.append(row)
    return {'batch':batch,'steps':steps,'warmup_state_preserved':True,'rows':rows,
        'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint else None}


def audit():
    g.s.save('audit.json',{'identity':identity(),'passed':False,'status':'running'})
    provenance=hfd_audit_provenance();cases=[audit_case()]
    gc.collect();torch.cuda.empty_cache()
    checkpoint=g.s.ROOT/'hfd_jp_fp32_depth_results/depth32_adamw_1523_final.pt'
    if checkpoint.exists():cases.append(audit_case(checkpoint=checkpoint,steps=6))
    gc.collect();torch.cuda.empty_cache();cases.append(audit_case(batch=128,steps=4))
    g.s.save('audit.json',{'identity':identity(),'passed':True,'status':'complete',
        'hfd_graph_audit':provenance,'adamw_cases':cases,
        'thresholds':{'original_update_relative_error':.01,'graph_vs_fused_update_and_moments':1e-4}})
    print('PASS: optimized AdamW audit, including graph state, changing/zero LR and batch128.')


def require_audit():
    r=g.base.read('audit.json');assert r['identity']==identity() and r['passed']
    assert r['hfd_graph_audit']==hfd_audit_provenance()


def benchmark(args):
    require_audit();data=g.load_batches();rows=[];initial_hash=None
    for repeat in range(5):
        for method in METHODS[repeat:]+METHODS[:repeat]:
            gc.collect();torch.cuda.empty_cache();g.s.seed_all(1519)
            baseline_allocated=torch.cuda.memory_allocated()/1024**2
            model=g.c.ResidualMLP(512,32).cuda();digest=g.s.digest(model.parameters())
            if initial_hash is None:initial_hash=digest
            assert initial_hash==digest
            opt=make(method,model)
            print('Warmup/capture',repeat,method,flush=True)
            g.s.sync('cuda');start=time.perf_counter()
            for i in range(3):opt.step(*data[i],.001)
            g.s.sync('cuda');warmup=time.perf_counter()-start
            torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            for i in range(args.steps):opt.step(*data[i%len(data)],.001)
            g.s.sync('cuda');elapsed=time.perf_counter()-start
            row={'repeat':repeat,'method':method,'warmup_capture_seconds':warmup,'timed_steps':args.steps,
                'seconds_per_step':elapsed/args.steps,'examples_per_second':128*args.steps/elapsed,
                'allocated_before_model_mib':baseline_allocated,
                'peak_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,
                'peak_reserved_mib':torch.cuda.max_memory_reserved()/1024**2}
            rows.append(row);print(row,flush=True);del opt,model
    times={m:statistics.median([r['seconds_per_step'] for r in rows if r['method']==m]) for m in METHODS}
    best_hfd=min(['hfd_eager','hfd_graph'],key=times.get)
    best_adam=min(['adamw_original','adamw_fused','adamw_graph'],key=times.get)
    result={'identity':identity(),'rows':rows,'median_seconds_per_step':times,
        'graph_hfd_to_graph_adamw_ratio':times['hfd_graph']/times['adamw_graph'],
        'best_hfd':best_hfd,'best_adamw':best_adam,'best_to_best_time_ratio':times[best_hfd]/times[best_adam],
        'adamw_fused_speedup':times['adamw_original']/times['adamw_fused'],
        'adamw_graph_speedup':times['adamw_original']/times['adamw_graph'],
        'initial_parameters_sha256':initial_hash,'batch_hashes':[g.s.digest(b) for b in data],
        'scope':'Matched FP32 primal policy, fixed architecture/data/hyperparameters, graph support for both. Includes input/LR copies and HFD directions. Excludes loading/evaluation and warmup/capture from steady-state timing. Not a claim of globally optimal AdamW or full-run accuracy.'}
    g.s.save('benchmark.json',result)
    print('HFD graph / AdamW graph time ratio:',result['graph_hfd_to_graph_adamw_ratio'],flush=True)
    print('Best HFD / best AdamW time ratio:',result['best_to_best_time_ratio'],flush=True)


def profile():
    require_audit();data=g.load_batches();summaries={}
    for method in ['hfd_graph','adamw_fused','adamw_graph']:
        g.s.seed_all(1519);model=g.c.ResidualMLP(512,32).cuda();opt=make(method,model)
        for i in range(3):opt.step(*data[i],.001)
        g.s.sync('cuda')
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True,profile_memory=True,acc_events=True) as prof:
            for x,y in data:opt.step(x,y,.001)
            g.s.sync('cuda')
        prof.export_chrome_trace(str(g.s.OUT/f'{method}_trace.json'))
        (g.s.OUT/f'{method}_profile.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=40))
        trace=json.loads((g.s.OUT/f'{method}_trace.json').read_text());kernel_ms={};launches={}
        for event in trace['traceEvents']:
            name=event.get('name','')
            if event.get('cat')=='kernel':kernel_ms[name]=kernel_ms.get(name,0.)+event.get('dur',0)/1000
            elif event.get('cat') in ['cuda_runtime','cuda_driver'] and 'launch' in name.lower():launches[name]=launches.get(name,0)+1
        total=sum(kernel_ms.values())
        summaries[method]={'host_launch_api_counts':launches,'total_kernel_ms':total,
            'hfd_gemm_ms':sum(v for k,v in kernel_ms.items() if 'triple_gemm_residual' in k),
            'hfd_ln_split_ms':sum(v for k,v in kernel_ms.items() if 'ln_split_kernel' in k),
            'kernel_ms_by_name':kernel_ms}
        del opt,model,prof,trace;gc.collect();torch.cuda.empty_cache()
    g.s.save('profile_summary.json',{'identity':identity(),'profiled_steps':4,'methods':summaries,
        'scope':'Profiler measurements are not unprofiled benchmark timings; kernel time is not elapsed wall time.'})


def train():
    require_audit();bench=g.base.read('benchmark.json');assert bench['identity']==identity()
    methods={'hfd':bench['best_hfd'],'adamw':bench['best_adamw']}
    selection={'identity':identity(),'methods':methods,'selection':'Calibration benchmark speed only; never official-test accuracy'}
    freeze=g.s.OUT/'frozen_systems.json'
    if freeze.exists():assert json.loads(freeze.read_text())==selection,'Preserve the existing frozen selection'
    else:g.s.save(freeze.name,selection)
    pairs=[]
    for seed in g.base.SEEDS:
        pair={'seed':seed}
        for family,method in methods.items():
            name=f'final_{family}_{seed}.json';path=g.s.OUT/name
            run_identity={'systems':selection,'seed':seed,'method':method,'epochs':50,'batch':128,
                          'lr':.001,'label_smoothing':.05,'res_scale':.5}
            if path.exists():
                result=json.loads(path.read_text());assert result['identity']==run_identity and result['status']=='complete'
                pair[family]=result;continue
            gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();g.s.seed_all(seed)
            loader,evaluation=g.s.loaders(seed,calibration=False)
            model=g.c.ResidualMLP(512,32).cuda();initial_hash=g.s.digest(model.parameters())
            opt=make(method,model,seed);curve=[];steps=0;first_hash=None
            g.s.sync('cuda');start=time.perf_counter()
            for epoch in range(1,51):
                g.s.sync('cuda');epoch_start=time.perf_counter();seen=0;correct=0;loss_sum=0.
                for x,y in loader:
                    if first_hash is None:first_hash=g.s.digest([x,y])
                    x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True);steps+=1
                    logits=opt.step(x,y,g.c.cosine_lr(.001,steps,50*len(loader)))
                    with torch.no_grad():
                        loss=torch.nn.functional.cross_entropy(logits,y,label_smoothing=.05).item()
                        if not math.isfinite(loss):raise FloatingPointError(f'{name}: nonfinite loss')
                        loss_sum+=loss*len(y);correct+=(logits.argmax(-1)==y).sum().item();seen+=len(y)
                g.s.sync('cuda');seconds=time.perf_counter()-epoch_start
                measured=g.s.evaluate(model,evaluation,'cuda')
                row={'epoch':epoch,'training_seconds':seconds,'examples':seen,'train_loss':loss_sum/seen,
                     'train_accuracy':correct/seen,'evaluation_accuracy':measured['accuracy'],'evaluation_loss':measured['loss']}
                curve.append(row);g.s.save(name.replace('.json','_progress.json'),{'identity':run_identity,'curve':curve})
                print(method,seed,epoch,'test',measured['accuracy'],'training seconds',seconds,flush=True)
            g.s.sync('cuda');wall=time.perf_counter()-start
            training_peak=torch.cuda.max_memory_allocated()/1024**2
            clean_loader,_=g.s.loaders(seed,calibration=False,batch=512,clean_train=True)
            clean=g.s.evaluate(model,clean_loader,'cuda')
            result={'identity':run_identity,'status':'complete','initial_parameters_sha256':initial_hash,
                'first_augmented_batch_sha256':first_hash,'curve':curve,'clean_train':clean,
                'final_evaluation_accuracy':curve[-1]['evaluation_accuracy'],
                'training_seconds':sum(r['training_seconds'] for r in curve),'total_seconds':wall,
                'peak_allocated_mib':training_peak,
                'uses_reverse_mode_credit':family=='adamw','strict_forward_guard_active':family=='hfd'}
            torch.save({'model':model.state_dict(),'identity':run_identity},g.s.OUT/name.replace('.json','_final.pt'))
            g.s.save(name,result);pair[family]=result
            del opt,model,logits,loader,evaluation,clean_loader
        for key in ['initial_parameters_sha256','first_augmented_batch_sha256']:
            assert pair['hfd'][key]==pair['adamw'][key],key
        pair['gap_pp']=100*(pair['adamw']['final_evaluation_accuracy']-pair['hfd']['final_evaluation_accuracy'])
        pairs.append(pair)
        result={'systems':selection,'pairs':pairs,'status':'complete' if len(pairs)==3 else 'incomplete'}
        if len(pairs)==3:
            result['accuracy_percent']={family:{
                'mean':statistics.mean(100*p[family]['final_evaluation_accuracy'] for p in pairs),
                'sample_std':statistics.stdev(100*p[family]['final_evaluation_accuracy'] for p in pairs)}
                for family in methods}
            result['mean_training_seconds']={family:statistics.mean(p[family]['training_seconds'] for p in pairs)
                for family in methods}
            gaps=[p['gap_pp'] for p in pairs]
            result['mean_gap_pp']=statistics.mean(gaps);result['gap_sample_std_pp']=statistics.stdev(gaps)
            result['minimum_passed']=result['mean_gap_pp']<=5;result['strong_passed']=result['mean_gap_pp']<=2
        g.s.save('hfd_fair_results.json',result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['check','audit','benchmark','profile','train'])
    parser.add_argument('--steps',type=int,default=50)
    args=parser.parse_args()
    if args.steps<1:parser.error('--steps must be positive')
    g.base.verify_frozen();g.c.TANGENT_DTYPE=torch.float32
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    g.s.OUT=g.s.ROOT/'hfd_fair_results';g.s.OUT.mkdir(parents=True,exist_ok=True)
    try:
        if args.command=='check':check();return
        if not torch.cuda.is_available():raise RuntimeError('Local CUDA GPU required')
        if args.command=='benchmark':benchmark(args)
        else:globals()[args.command]()
    except Exception as exc:
        g.s.save(args.command+'_failure.json',{'identity':identity(),'error':str(exc),'type':type(exc).__name__});raise


if __name__=='__main__':main()
