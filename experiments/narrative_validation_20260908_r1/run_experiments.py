"""Manual narrative validation: guarded audits, matched pilot, latest-backend full training.

No training on import. Reverse-mode exists only in the explicit AdamW baseline
and isolated math_audit.py diagnostics. Historical frozen code is not modified.
"""
import argparse,copy,gc,hashlib,json,math,statistics,subprocess,sys,time,zipfile
from pathlib import Path
from dataclasses import asdict,replace
import torch
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'backprop_free_v1/current_experimentation'
sys.path[:0]=[str(ROOT),str(SRC),str(SRC/'backprop_free_pair')]
import forward_cs_control as fc
import paired_workflow as w
import hfd_final_core as c
import hfd_final_support as support
RESULTS=ROOT/'results'


def save(name,value):
    RESULTS.mkdir(exist_ok=True);p=RESULTS/name;tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(p)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def identity():
    return dict(protocol_sha256=sha(ROOT/'protocol.json'),sources={p.name:sha(p) for p in [Path(__file__),ROOT/'forward_cs_control.py',ROOT/'math_audit.py']},
                shared_sources={str(p.relative_to(SRC)):sha(p) for p in [SRC/'hfd_final_core.py',SRC/'hfd_final_support.py',SRC/'backprop_free_pair/fs2t_core.py',SRC/'backprop_free_pair/fs2t_audit.py',SRC/'backprop_free_pair/paired_workflow.py']},
                torch=torch.__version__,gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None)


def require_cuda():
    if not torch.cuda.is_available():raise RuntimeError('Run manually with access to the local CUDA GPU; no silent CPU substitution')
    w.configure_gpu();torch.set_num_threads(6)


def subprocess_step(script,command,logname,extra_args=()):
    p=RESULTS/logname;RESULTS.mkdir(exist_ok=True)
    with p.open('w') as log:
        argv=[sys.executable,str(script),command,*extra_args]
        log.write('Command: '+script.name+' '+command+' '+' '.join(extra_args)+'\n');log.flush()
        proc=subprocess.Popen(argv,cwd=ROOT/'backprop_free_v1',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
        ret=proc.wait()
    if ret:raise RuntimeError(f'{script.name} {command} failed; see {p.name}')


def check():
    subprocess_step(SRC/'hfd_final_cifar10.py','check','hfd_cpu_check.log')
    subprocess_step(ROOT/'math_audit.py','cpu','math_cpu.log')
    save('check.json',dict(passed=True,identity=identity(),scope='CPU correctness, not CIFAR/GPU performance'))


def audit():
    require_cuda();save('audit.json',dict(passed=False,identity=identity(),stage='math'))
    subprocess_step(ROOT/'math_audit.py','cuda','math_cuda.log')
    save('audit.json',dict(passed=False,identity=identity(),stage='latest_gpu_backend'))
    subprocess_step(SRC/'hfd_gemmcache.py','audit','gemmcache_cuda_audit.log')
    backend=w.validate_hfd()
    (RESULTS/'gemmcache_cuda_audit.json').write_bytes((ROOT/'backprop_free_v1/hfd_gemmcache_results/audit.json').read_bytes())
    # Freeze benchmark path selection using existing calibration timing, not new test scores.
    saved=json.loads((ROOT/'backprop_free_v1/hfd_gemmcache_results/benchmark.json').read_text())
    assert saved['identity']==backend.identity()
    best=min((m for m in saved['median_seconds_per_step'] if m.startswith('adamw')),key=saved['median_seconds_per_step'].get)
    assert best=='adamw_graph','Protocol freezes the historically fastest graph AdamW control'
    save('audit.json',dict(passed=True,identity=identity(),stage='complete',backend_identity=backend.identity(),
                           backend_audit_sha256=sha(ROOT/'backprop_free_v1/hfd_gemmcache_results/audit.json'),
                           scope='Math and short initial/trained-state numerical trajectories; not quality validation'))


def require_audit():
    a=json.loads((RESULTS/'audit.json').read_text())
    if not a['passed'] or a['identity']!=identity():raise RuntimeError('Run audit for these exact sources first')
    if a['backend_audit_sha256']!=sha(ROOT/'backprop_free_v1/hfd_gemmcache_results/audit.json'):raise RuntimeError('Backend audit changed; rerun audit')
    return w.validate_hfd()


def construct(method,seed,width,depth):
    w.seed_all(seed)
    model=c.ResidualMLP(width,depth).cuda()
    if method=='hfd_jp_gpu':
        backend=w.validate_hfd();opt=backend.make('hfd_graph',model,seed)
    elif method in ['fs2t_probe','forward_cs_reconstruction']:
        cfg=fc.f.FS2TConfig(seed=seed)
        opt=(fc.f.FS2TOptimizer if method=='fs2t_probe' else fc.ForwardCSControl)(model,cfg)
    elif method=='adamw':
        from hfd_adamw_systems import AdamWSystem
        opt=AdamWSystem(model,replay=True,fused=True)
    else:raise ValueError(method)
    return model,opt


@torch.no_grad()
def evaluate(model,loader,prediction_path=None):
    labels=[];predictions=[];probabilities=[];loss=0.;correct=0;n=0
    for x,y in loader:
        x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True)
        logits=model(x);loss+=torch.nn.functional.cross_entropy(logits,y,reduction='sum').item()
        pred=logits.argmax(-1);correct+=(pred==y).sum().item();n+=len(y)
        if prediction_path:
            labels.append(y.cpu());predictions.append(pred.cpu());probabilities.append(logits.softmax(-1).cpu())
    if prediction_path:
        torch.save(dict(labels=torch.cat(labels),predictions=torch.cat(predictions),probabilities=torch.cat(probabilities),
                        order='DataLoader evaluation order; deterministic for this split'),prediction_path)
    return dict(accuracy=correct/n,ce=loss/n,examples=n)


def train_one(method,seed,phase):
    formal=phase=='final';width=512;depth=32 if formal else 7;epochs=50 if formal else 20
    name=f'{phase}_{method}_{seed}';path=RESULTS/(name+'.json')
    run_identity=dict(experiment=identity(),method=method,seed=seed,width=width,hidden_stages=depth,batch=128,
                      horizon='50 epochs / 19500 steps' if formal else '390 steps',label_smoothing=.05,res_scale=.5,
                      gain=.05 if method in ['fs2t_probe','forward_cs_reconstruction'] else .001,
                      hfd_measurement_examples=16,hfd_rank=16,calibration=not formal)
    if path.exists():
        old=json.loads(path.read_text())
        if old.get('status')=='complete':
            if old['identity']!=run_identity:raise RuntimeError('Completed run identity mismatch: '+name)
            if not (RESULTS/(name+'_predictions.pt')).exists():raise RuntimeError('Missing saved predictions: '+name)
            print('Keeping completed new run',name,flush=True);return old
        raise RuntimeError('An incomplete or failed run exists; preserve it before deliberately restarting: '+name)
    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    model,opt=construct(method,seed,width,depth);initial=support.digest(model.parameters())
    if formal:
        tr,va=support.loaders(seed,calibration=False,workers=4)
        split=dict(train_examples=50000,evaluation_examples=10000,official_test=True)
    else:
        cfg=replace(w.matched_data_config('fs2t'),seed=seed,epochs=20,max_steps=390)
        tr,va,split=w.loaders(cfg)
    total=50*len(tr) if formal else 390
    history=[];steps=0;hasher=hashlib.sha256();first=None;counts=dict(probe_forwards=0,dual_forwards=0,hfd_channels=0)
    torch.cuda.synchronize();start=time.perf_counter()
    save(name+'.json',dict(status='running',identity=run_identity,initial_sha256=initial,split=split))
    try:
        for epoch in range(1,epochs+1):
            torch.cuda.synchronize();t0=time.perf_counter();seen=0;correct=0;loss_sum=0.
            for x,y in tr:
                if steps>=total:break
                batchhash=support.digest([x,y]);hasher.update(batchhash.encode())
                if first is None:first=batchhash
                x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True);steps+=1
                gain=c.cosine_lr(run_identity['gain'],steps,total)
                # The sole reverse-mode training path is the explicit AdamW control.
                if method=='adamw':logits=opt.step(x,y,gain)
                else:
                    with c.forward_only_guard():logits=opt.step(x,y,gain)
                with torch.no_grad():
                    loss=torch.nn.functional.cross_entropy(logits,y,label_smoothing=.05).item()
                    if not math.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
                    loss_sum+=loss*len(y);correct+=(logits.argmax(-1)==y).sum().item();seen+=len(y)
                if method=='hfd_jp_gpu':counts['hfd_channels']+=16*depth
                if method=='fs2t_probe':counts['probe_forwards']+=opt.last_counts['perturbed_forwards']
                if method=='forward_cs_reconstruction':counts['dual_forwards']+=opt.last_counts['dual_forward_evaluations']
            torch.cuda.synchronize();seconds=time.perf_counter()-t0
            measured=evaluate(model,va)
            row=dict(epoch=epoch,steps=steps,train_accuracy=correct/seen,train_ce=loss_sum/seen,
                     training_seconds=seconds,evaluation_accuracy=measured['accuracy'],evaluation_ce=measured['ce'])
            history.append(row);save(name+'_progress.json',dict(identity=run_identity,history=history,counts=counts))
            print(name,row,flush=True)
            if steps>=total:break
        assert steps==total
        peak=torch.cuda.max_memory_allocated()/2**20
        prediction_path=RESULTS/(name+'_predictions.pt');measured=evaluate(model,va,prediction_path)
        check=evaluate(model,va)
        if check!=measured:raise RuntimeError('Evaluation not repeatable')
        torch.save(dict(model=model.state_dict(),identity=run_identity),RESULTS/(name+'_model.pt'))
        result=dict(status='complete',identity=run_identity,split=split,initial_sha256=initial,first_batch_sha256=first,
                    all_training_batches_sha256=hasher.hexdigest(),steps=steps,history=history,counts=counts,final=measured,
                    predictions_file=prediction_path.name,predictions_sha256=sha(prediction_path),
                    training_seconds=sum(r['training_seconds'] for r in history),total_seconds=time.perf_counter()-start,
                    peak_process_allocated_mib=peak,memory_scope='Process peak; not isolated incremental optimizer memory',
                    uses_reverse_mode_credit=method=='adamw',forward_guard=method!='adamw',
                    early_hfd_historical_replication=False)
        save(name+'.json',result);return result
    except Exception as exc:
        save(name+'.json',dict(status='failed',identity=run_identity,error=str(exc),steps=steps,history=history))
        raise
    finally:
        del opt,model,tr,va
        gc.collect();torch.cuda.empty_cache()


def paired(phase):
    require_cuda();require_audit()
    seeds=[1523,1524,1525] if phase=='final' else [1519,1520]
    methods=['hfd_jp_gpu','adamw'] if phase=='final' else ['hfd_jp_gpu','fs2t_probe','forward_cs_reconstruction','adamw']
    pairs=[]
    for seed in seeds:
        runs={method:train_one(method,seed,phase) for method in methods}
        for key in ['initial_sha256','first_batch_sha256','all_training_batches_sha256']:
            if len({r[key] for r in runs.values()})!=1:raise RuntimeError('Unmatched '+key)
        if len({json.dumps(r['split'],sort_keys=True) for r in runs.values()})!=1:raise RuntimeError('Unmatched split')
        adam=runs['adamw']['final']['accuracy']
        pair=dict(seed=seed,runs=runs,gaps_pp={m:100*(adam-r['final']['accuracy']) for m,r in runs.items() if m!='adamw'},matched_all_batches=True)
        # Store paired image disagreements, without pooling repeated seeds as independent images.
        target=torch.load(RESULTS/runs['adamw']['predictions_file'],map_location='cpu',weights_only=True)
        disagreements={}
        for method,r in runs.items():
            if method=='adamw':continue
            pred=torch.load(RESULTS/r['predictions_file'],map_location='cpu',weights_only=True)
            assert torch.equal(target['labels'],pred['labels'])
            ac=target['predictions']==target['labels'];hc=pred['predictions']==pred['labels']
            disagreements[method]=dict(method_only_correct=(hc&~ac).sum().item(),adamw_only_correct=(ac&~hc).sum().item(),examples=len(ac))
        pair['image_disagreements']=disagreements;pairs.append(pair)
        save(phase+'_pairs.json',dict(status='complete' if len(pairs)==len(seeds) else 'incomplete',phase=phase,pairs=pairs,identity=identity()))
    return pairs


def benchmark():
    require_cuda();require_audit()
    subprocess_step(SRC/'hfd_gemmcache.py','benchmark','benchmark.log',('--steps','512'))
    report=json.loads((ROOT/'backprop_free_v1/hfd_gemmcache_results/benchmark.json').read_text())
    report['execution_note']=dict(timed_steps=512,source='Wrapper explicitly passes --steps 512; command recorded in benchmark.log',
                                  scope='One fresh local benchmark session; run with other GPU work stopped')
    save('benchmark.json',report)


def report():
    paths=['check.json','math_cpu.json','math_cuda.json','audit.json','calibration_pairs.json','final_pairs.json','benchmark.json']
    values={p:json.loads((RESULTS/p).read_text()) if (RESULTS/p).exists() else None for p in paths}
    lines=['# Narrative validation: new execution report','',
           'This report distinguishes mathematical correctness, short real-data calibration, final quality and systems timing. Historical early HFD is not reconstructed by attribution alone.','',
           '| Experiment | Status |','|---|---|']
    for name,v in values.items():
        state='Not run' if v is None else v.get('status', 'Pass' if v.get('passed') else 'Failed/incomplete: '+v.get('stage','see JSON'))
        lines.append(f'| {name} | {state} |')
    math_result=values['math_cpu.json']
    if math_result and math_result.get('passed'):
        t=math_result['tests'];lines+=['','## Mathematical findings',
          '- Existing HFD CPU anchors and repaired FS-2T implementation checks were rerun separately; see logs and math records.',
          f"- Full-basis exact JVP versus diagnostic oracle relative error: {t['finite_probe_vs_jvp']['jvp_relative_error_vs_oracle']:.3g}.",
          f"- Finite-probe error falls to {t['finite_probe_vs_jvp']['probe_rows'][-1]['relative_error_vs_exact_jvp']:.3g} at radius1e-4 in the FP64 diagnostic.",
          '- Sparse directional exactness does not make a sparse full-credit reconstruction exact.',
          '- C/S observes updated C squared; raw-evidence-square dynamics are different.',
          f"- The S rotation rule has a concrete relative-error {t['scale_transport_counterexample']['relative_error']:.3g} counterexample. It remains a heuristic, not exact covariance transport.",
          f"- The actual Procrustes-aligned refresh (alpha=.25) also yields scale relative error {t['actual_aligned_scale_transport']['relative_error']:.3g} in a constructed reachable refresh case.",
          '- An exact shared mean Jacobian can miss sample-dependent credit completely. This demonstrates a limitation, not its prevalence on CIFAR.',
          '- Forward-CS reconstruction is a new sensor-only mechanism control. It is not historical HFD v0.1.']
    for phase in ['calibration','final']:
        data=values[phase+'_pairs.json']
        if not data:continue
        lines+=['',f'## {phase.title()} outcomes','', '| Seed | Method | Accuracy % | AdamW gap pp |','|---|---|---:|---:|']
        for pair in data['pairs']:
            for method,run in pair['runs'].items():lines.append(f"| {pair['seed']} | {method} | {100*run['final']['accuracy']:.2f} | {pair['gaps_pp'].get(method,0):.3f} |")
        if phase=='calibration':lines+=['','390-step calibration is a short matched mechanism pilot, not a final five-point competitiveness test. Gains and actuators differ across JP/C-S/AdamW; only FS-2T versus the new forward-CS control isolates the sensor.']
        if phase=='final' and data['status']=='complete':
            gaps=[p['gaps_pp']['hfd_jp_gpu'] for p in data['pairs']];mean=statistics.mean(gaps);sd=statistics.stdev(gaps);radius=4.302652729696142*sd/math.sqrt(3)
            lines+=[f"\nMean gap {mean:.3f} pp; sample SD {sd:.3f}; exploratory paired 95% t interval [{mean-radius:.3f}, {mean+radius:.3f}].",
                    f"Predeclared mean-gap criterion <=5 pp: {'PASS' if mean<=5 else 'FAIL'}; <=2 pp: {'PASS' if mean<=2 else 'FAIL'}.",
                    'Three seeds on the same test images do not establish statistical equivalence or broad architecture generality.']
    b=values['benchmark.json']
    if b:lines+=['','## Fresh timing',f"HFD {b['hfd_ms']:.3f} ms; AdamW {b['adamw_ms']:.3f} ms; ratio {b['candidate_to_best_adamw_ratio']:.3f}. One session; process memory peaks are not isolated optimizer memory."]
    failures=sorted(p.name for p in RESULTS.glob('*failure*.json'))
    if failures:lines+=['','## Retained harness failures',*['- '+n for n in failures],'- The initial new JVP control triggered lazy TorchDynamo registration inside the reverse-API guard. Preloading the registry before entering the unchanged guard fixed initialization; the failure record is retained.']
    lines+=['','## Narrative boundaries','- Historical v0.1 source and run records remain missing; the author-provided history is not independently reproduced here.',
            '- Probes + C/S, JVP + C/S, and JVP + A + AdamW are different named methods.',
            '- Neither the mathematics nor this CIFAR protocol validates agents, arbitrary scalar verifiers, Transformers or continual learning.',
            '- No old result file or success threshold is overwritten to force a preferred story.']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
    # Compact return bundle: evidence and predictions, excluding large model checkpoints/data.
    with zipfile.ZipFile(ROOT/'narrative_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in [ROOT/'REPORT.md',ROOT/'protocol.json',Path(__file__),ROOT/'math_audit.py',ROOT/'forward_cs_control.py',*sorted(RESULTS.glob('*.json')),*sorted(RESULTS.glob('*_predictions.pt'))]:
            if p.exists():z.write(p,str(p.relative_to(ROOT)))
    print('Return bundle: narrative_results.zip')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['check','audit','calibrate','validate','benchmark','report']);a=p.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if a.command=='check':check()
    elif a.command=='audit':audit()
    elif a.command=='calibrate':paired('calibration')
    elif a.command=='validate':paired('final')
    elif a.command=='benchmark':benchmark()
    else:report()

if __name__=='__main__':main()
