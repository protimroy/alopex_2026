"""Manual, bounded HFD research pipeline. No GPU work unless a command requests it.

check (CPU) -> diagnose -> calibrate -> freeze -> validate -> benchmark -> report.
The 'all' command runs the GPU stages in order, resuming completed runs safely.
Official-test evaluation is available only after calibration freezes a candidate.
"""
import argparse
import contextlib
import copy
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

COORD=[64,4,4,4,4,16,40]
CONFIGS={
    'adamw':dict(estimator='adamw',lr=.001),
    'coordinate_original':dict(estimator='coordinate',K=COORD,lr=.006),
    'coordinate_matched_lr':dict(estimator='coordinate',K=COORD,lr=.001),
    'coordinate_uniform16':dict(estimator='coordinate',K=[16]*7,lr=.001),
    'coordinate_moment_corrected':dict(estimator='coordinate',K=COORD,lr=.001,second_moment='sampling_corrected'),
    'orthogonal16':dict(estimator='orthogonal',rank=16,lr=.001),
    'independent16':dict(estimator='independent',rank=16,lr=.001),
    'jacobian_cv16':dict(estimator='control_variate',rank=16,lr=.001,prior_rate=1.,correction=True),
    'jacobian_prior16':dict(estimator='control_variate',rank=16,lr=.001,prior_rate=1.,correction=False),
    'jacobian_cv32':dict(estimator='control_variate',rank=32,lr=.001,prior_rate=1.,correction=True),
}
PRIMARY=['adamw','coordinate_original','coordinate_matched_lr','coordinate_moment_corrected',
         'coordinate_uniform16','orthogonal16','independent16','jacobian_cv16']
SEEDS=[1523,1524,1525]


def read(name):return json.loads((s.OUT/name).read_text())


def reference_adam(model,lr):
    return torch.optim.AdamW([
        {'params':[p for p in model.parameters() if p.ndim>1],'weight_decay':.01},
        {'params':[p for p in model.parameters() if p.ndim==1],'weight_decay':0.},
    ],lr=lr,betas=(.9,.999),eps=1e-8)


def protocol():
    return {'version':1,'purpose':'Empirically test a bounded family; no claim to search all sparse-forward algorithms',
        'calibration':{'seed':1519,'train_examples':45000,'validation_examples':5000,'epochs':20,
                       'selection':'final validation accuracy, then lower validation CE; official test excluded'},
        'final':{'seeds':SEEDS,'epochs':50,'train_examples':50000,'test_examples':10000,
                 'minimum_acceptable_gap_pp':5.,'strong_gap_pp':2.,'std_ddof':1},
        'fixed':{'width':512,'hidden_stages':7,'parameters':3154442,'res_scale':.5,'batch_size':128,
                 'label_smoothing':.05,'weight_decay':.01,'bias_decay':0.,'betas':[.9,.999],
                 'eps':1e-8,'parameter_and_moment_dtype':'FP32','tangent_dtype':'BF16',
                 'schedule':'cosine over full run horizon','tf32':False},
        'primary_candidates':PRIMARY,'configurations':CONFIGS,
        'mechanistic_questions':{
            'coordinate_matched_lr':'Is the sixfold LR difference masking estimator quality?',
            'coordinate_uniform16':'Rank/allocation-matched coordinate control for the rotated-basis experiments; not a claim that increasing middle K alone helps.',
            'coordinate_moment_corrected':'Does sampling-induced squared-gradient inflation impair Adam scaling?',
            'orthogonal16':'Does spatially dense orthogonal credit improve over axis-aligned masks?',
            'independent16':'Does sharing the same sketch across a minibatch prevent noise averaging?',
            'jacobian_cv16':'Can a JVP-trained Jacobian predictor lower residual-estimation variance?',
            'jacobian_prior16':'Is the measured residual correction necessary beyond the learned prior?',
            'jacobian_cv32':'If CV16 remains below strong calibration quality, does additional residual rank help the new representation?'},
        'refinement_rule':'Always test prior-only ablation after primary candidates. Test CV32 if CV16 trails AdamW by more than 2 validation pp. No additional LR sweep.',
        'holdout_policy':'Freeze once; never use official-test performance to select or alter the method. A failed finalist closes only this tested family/budget.',
        'sources':s.sources()}


def train(name,config,seed,epochs,calibration):
    path=s.OUT/(name+'.json')
    identity={'config':config,'seed':seed,'epochs':epochs,'calibration':calibration,'sources':s.sources()}
    if path.exists():
        existing=read(name+'.json')
        assert existing['identity']==identity,'Existing run is incompatible; preserve it and use a separate output directory'
        assert existing['status']=='complete' and (s.OUT/(name+'_final.pt')).exists()
        print('Keeping completed run',name,flush=True);return existing
    s.seed_all(seed);gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    train_loader,eval_loader=s.loaders(seed,calibration=calibration)
    model=c.ResidualMLP().cuda()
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


def diagnose():
    from hfd_final_oracle_diagnostics import anchors,geometry
    p=protocol()
    if (s.OUT/'research_protocol.json').exists():
        assert read('research_protocol.json')==p,'Protocol/source changed; use a new output directory'
    s.save('research_protocol.json',p)
    anchors();geometry()
    s.save('diagnostic_gate.json',{'passed':True,'sources':s.sources(),
        'note':'Exact/full-forward anchors passed. Geometry is diagnostic evidence, not proof that any candidate trains competitively.'})


def calibrate():
    assert not (s.OUT/'frozen_algorithm.json').exists(),'Candidate already frozen; do not reopen selection after holdout'
    gate=read('diagnostic_gate.json');assert gate['passed'] and gate['sources']==s.sources()
    results={};failed=[]
    def attempt(name):
        failure=s.OUT/('cal_'+name+'_failure.json')
        if failure.exists():
            assert read(failure.name)['identity']['sources']==s.sources()
            print('Keeping recorded failed candidate',name,flush=True);failed.append(name);return
        try:
            results[name]=train('cal_'+name,CONFIGS[name],1519,20,True)
        except (FloatingPointError,torch.cuda.OutOfMemoryError) as error:
            if name=='adamw':raise  # A failed reference is not a valid comparison.
            s.save(failure.name,{'identity':{'config':CONFIGS[name],'seed':1519,'epochs':20,'calibration':True,'sources':s.sources()},
                                  'failure_type':type(error).__name__,'message':str(error)})
            failed.append(name);gc.collect();torch.cuda.empty_cache()
            print('Candidate failed; continuing the predeclared research loop:',name,flush=True)
    for name in PRIMARY:attempt(name)
    # A second stage tests the new estimator's mechanism, not another coordinate-K sweep.
    assert 'adamw' in results, 'Calibration reference must complete'
    attempt('jacobian_prior16')
    gap=100*(results['adamw']['final_evaluation_accuracy']-results['jacobian_cv16']['final_evaluation_accuracy']) if 'jacobian_cv16' in results else None
    if gap is None or gap>2:attempt('jacobian_cv32')
    s.save('calibration_completed.json',{'arms':list(results),'sources':s.sources(),
        'failed_arms':failed,'refinement_cv16_gap_pp':gap,'refinement_cv32_triggered':gap is None or gap>2})


def freeze():
    if (s.OUT/'frozen_algorithm.json').exists():
        assert read('frozen_algorithm.json')['sources']==s.sources()
        print('Preserving previously frozen candidate');return
    complete=read('calibration_completed.json');assert complete['sources']==s.sources()
    results={name:read('cal_'+name+'.json') for name in complete['arms']}
    for field in ['initial_parameters_sha256','first_augmented_batch_sha256']:
        assert len({r[field] for r in results.values()})==1
    names=[n for n in results if n!='adamw']
    assert names,'No HFD candidate completed calibration; inspect recorded failures before any freeze'
    winner=max(names,key=lambda n:(results[n]['final_evaluation_accuracy'],-results[n]['final_evaluation_loss']))
    gap=100*(results['adamw']['final_evaluation_accuracy']-results[winner]['final_evaluation_accuracy'])
    s.save('frozen_algorithm.json',{'name':winner,'config':CONFIGS[winner],'sources':s.sources(),
        'selected_using_official_test':False,'calibration_gap_pp':gap,'passes_calibration_5pp':gap<=5,
        'selection':'final validation accuracy then lower validation CE',
        'final_protocol':protocol()['final'],'fixed':protocol()['fixed'],
        'note':'Freeze the strongest tested candidate even if calibration fails, then measure three-seed holdout to support a bounded negative conclusion. No success claim until holdout completes.'})
    print('FROZEN',winner,'validation gap pp',gap,flush=True)


def validate():
    frozen=read('frozen_algorithm.json');assert frozen['sources']==s.sources()
    for seed in SEEDS:
        name=f'final_hfd_{seed}'
        if not (s.OUT/(name+'_failure.json')).exists():
            try:train(name,frozen['config'],seed,50,False)
            except (FloatingPointError,torch.cuda.OutOfMemoryError) as error:
                s.save(name+'_failure.json',{'seed':seed,'config':frozen['config'],
                    'failure_type':type(error).__name__,'message':str(error),'sources':s.sources(),
                    'note':'Frozen finalist failed; preserve failure, continue other seeds, never select an alternative on test data.'})
                gc.collect();torch.cuda.empty_cache()
        train(f'final_adamw_{seed}',CONFIGS['adamw'],seed,50,False)


def benchmark():
    frozen=read('frozen_algorithm.json');assert frozen['sources']==s.sources()
    loader,_=s.loaders(1519);x,y=next(iter(loader));x,y=x.cuda(),y.cuda()
    specs=[(256,7),(512,3),(512,7),(512,15),(1024,7)]
    results=[]
    for width,depth in specs:
        for method in ['hfd','adamw']:
            gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();s.seed_all(1519)
            model=c.ResidualMLP(width,depth).cuda();config=copy.deepcopy(frozen['config'])
            if config['estimator']=='coordinate' and depth!=7:
                config['K']=[COORD[0]]+[COORD[1]]*(depth-3)+COORD[-2:]
            opt=c.HFDOptimizer(model,config,1519) if method=='hfd' else reference_adam(model,.001)
            def step():
                if method=='hfd':opt.step(x,y,config['lr'])
                else:
                    opt.zero_grad(set_to_none=True)
                    F.cross_entropy(model(x),y,label_smoothing=.05).backward()  # BASELINE ONLY
                    opt.step()
            for _ in range(5):step()
            s.sync('cuda');t=time.perf_counter()
            for _ in range(20):step()
            s.sync('cuda');seconds=time.perf_counter()-t
            ranks=config.get('K',[config.get('rank',16)]*depth) if method=='hfd' else []
            jvp_flops=(2*len(y)*width**2*sum(sum(ranks[:j]) for j in range(1,depth))
                       +2*len(y)*width*10*sum(ranks)) if method=='hfd' else 0
            results.append({'width':width,'hidden_stages':depth,'method':method,'ranks':ranks,
                'directions_per_step':sum(ranks),'rank_fractions':[r/width for r in ranks],
                'jvp_gemm_flops_per_step':jvp_flops,'seconds_per_step':seconds/20,
                'examples_per_second':20*len(y)/seconds,'peak_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,
                'parameters':c.parameter_count(model)})
            print('benchmark',results[-1],flush=True)
            del opt,model
    s.save('scaling_benchmark.json',{'runs':results,'warmup_steps':5,'measured_steps':20,
        'note':'Compute/memory scaling only, not quality validation at other widths/depths. Includes strict HFD guard overhead; excludes loaders/evaluation. FLOPs count large JVP GEMMs only, not primal/local-gradient/Adam/elementwise work.'})


def report():
    from hfd_final_report import generate
    generate()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['check','diagnose','calibrate','freeze','validate','benchmark','report','all'])
    args=parser.parse_args()
    if args.command=='check':
        from hfd_final_tests import run_checks
        result=run_checks()
        s.save('cpu_checks.json',{'passed':True,'scope':'Small synthetic CPU implementation tests; not real-CIFAR evidence',
                                  'anchors':result,'sources':s.sources()})
        return
    if args.command=='report':report();return
    assert torch.cuda.is_available(),'CUDA required; CPU checks do not replace CIFAR validation'
    torch.set_num_threads(6);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    c.TANGENT_DTYPE=torch.bfloat16
    s.OUT.mkdir(exist_ok=True)
    if args.command=='all':
        if not (s.OUT/'diagnostic_gate.json').exists():diagnose()
        if not (s.OUT/'frozen_algorithm.json').exists():calibrate();freeze()
        validate();benchmark();report()
    else:globals()[args.command]()


if __name__=='__main__':main()
