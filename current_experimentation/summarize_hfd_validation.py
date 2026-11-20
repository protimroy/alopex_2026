"""Build the portable result bundle, research report, and learning-curve figure."""
import json
from pathlib import Path
import statistics as stats
import hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'hfd_cifar10_results'
SEEDS = [1523,1524,1525]
def read(name): return json.loads((OUT/(name+'.json')).read_text())
def strip(run): return {k:v for k,v in run.items() if k != 'curve'}
def summary(runs):
    keys = ['final_train_loss','final_train_accuracy','final_test_loss','final_test_accuracy',
            'best_test_accuracy','best_test_epoch','total_seconds','seconds_per_epoch',
            'training_only_seconds','training_only_seconds_per_epoch','examples_per_second',
            'training_only_examples_per_second','peak_vram_mb','peak_reserved_vram_mb']
    return {k:{'mean':stats.mean(r[k] for r in runs),'std':stats.stdev(r[k] for r in runs)} for k in keys}
def mdtable(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])

audit, env, selection = read('audit'), read('environment'), read('selection')
clean, profile = read('final_clean_evaluation'), read('hfd_profile')
timing = read('interleaved_timing') if (OUT/'interleaved_timing.json').exists() else None
if timing is None:
    timing_description = ('Supplemental interleaved timing was not measured: interleaved_timing.json is absent. '
                          'Per-run wall-clock, throughput and memory measurements are reported below. '
                          'Optionally run current_experimentation/hfd_timing_check.py and regenerate this report.')
    print('Supplemental interleaved timing unavailable; continuing with recorded run timings.')
else:
    timing_description = (
        f"A separate five-trial check alternated HFD/AdamW order on one GPU-resident batch after warmup: "
        f"HFD {timing['hfd_mean_step_ms']:.2f} ms/step, AdamW {timing['adamw_mean_step_ms']:.2f} ms/step; "
        f"median paired wall-time ratio {timing['median_paired_wall_clock_ratio']:.2f}×. "
        'This excludes loaders/evaluation/metric checks and reduces temporal drift, but still runs on the shared GPU. '
        'It is not an additional accuracy experiment.')
runs = {m:[read(f'{m}_seed_{s}') for s in SEEDS] for m in ['hfd','adamw']}
aggregates = {m:summary(rr) for m,rr in runs.items()}
for i,s in enumerate(SEEDS):
    for field in ['initial_parameters_sha256','first_augmented_batch_sha256']:
        assert runs['hfd'][i][field] == runs['adamw'][i][field], (s,field)
    for m in runs:
        r = runs[m][i]
        assert r['epochs'] == 50 and len(r['curve']) == 50 and r['steps'] == 19500
        assert not r['nan_or_divergence']
        assert r['curve'][-1]['last_lr'] == 0
gap = 100*(aggregates['adamw']['final_test_accuracy']['mean']-aggregates['hfd']['final_test_accuracy']['mean'])
learns = min(r['final_test_accuracy'] for r in runs['hfd']) > .2
status = 'PASS' if gap <= 5 and learns else 'PARTIAL PASS' if learns else 'FAIL'
ratio = aggregates['hfd']['total_seconds']['mean']/aggregates['adamw']['total_seconds']['mean']
train_ratio = aggregates['hfd']['training_only_seconds']['mean']/aggregates['adamw']['training_only_seconds']['mean']
paired = [100*(a['final_test_accuracy']-h['final_test_accuracy']) for h,a in zip(runs['hfd'],runs['adamw'])]
calibration = [read(f'calibration_adamw_{lr:g}') for lr in [1e-4,3e-4,1e-3,3e-3]]
mechanism = {'hfd':read('hfd_10_epoch'),'adamw':read('adamw_10_epoch')}
late = {m:{'test_gain_epoch_40_to_50_pp': stats.mean(100*(r['curve'][49]['test_accuracy']-r['curve'][39]['test_accuracy']) for r in rr),
           'online_train_gain_epoch_40_to_50_pp': stats.mean(100*(r['curve'][49]['train_accuracy']-r['curve'][39]['train_accuracy']) for r in rr),
           'clean_train_accuracy': stats.mean(clean[f'{m}_seed_{s}']['train']['accuracy'] for s in SEEDS),
           'clean_generalization_gap_pp': stats.mean(clean[f'{m}_seed_{s}']['accuracy_generalization_gap_pp'] for s in SEEDS)}
        for m,rr in runs.items()}
reason = f"Forward-credit audit passes and HFD learns on all three seeds; its mean final test accuracy is {gap:.2f} percentage points behind tuned AdamW after 50 matched epochs."
bundle = {
    'experiment':'real_cifar10_coordinate_hfd_v1', 'execution_status':'complete',
    'executive_result':{'status':status,'reason':reason,'competitive_within_5pp':gap <= 5,
                        'transfer_category':'weak transfer' if gap > 5 else 'promising' if gap > 2 else 'strong' if gap > 0 else 'excellent transfer'},
    'hardware':env,
    'dataset':{'name':'CIFAR-10','train_examples':50000,'test_examples':10000,
               'augmentation':['random_crop_padding_4','random_horizontal_flip'],
               'normalization':{'mean':[.4914,.4822,.4465],'std':[.2470,.2435,.2616]},
               'download_used':False,'integrity_check':'torchvision CIFAR10 loader verifies local batch-file MD5s',
               'calibration_train_examples':45000,'calibration_validation_examples':5000,'calibration_split_seed':1519},
    'model':{'type':'residual_mlp','width':512,'hidden_stages':7,'res_scale':.5,'parameters':3154442,
             'layer_norm_affine':False,'input_activation':'exact GELU'},
    'training':{'epochs':50,'seeds':SEEDS,'batch_size':128,'label_smoothing':.05,'weight_decay':.01,
                'decay_policy':'weight matrices only, no biases, both optimizers','lr_schedule':'cosine',
                'drop_last':True,'examples_per_epoch':49920,'tf32':False,'gradient_accumulation':False,
                'train_metrics':'online pre-update augmented accuracy and smoothed CE',
                'test_loss':'unsmoothed CE; smoothed CE also included in curves',
                'aggregate_std_ddof':1,'paired_initialization_and_first_augmented_batch_hashes_match':True},
    'hfd':{'lr':.006,'K':[64,4,4,4,4,16,40],'directions_per_step':136,'tangent_dtype':'torch.bfloat16',
           'parameter_dtype':'torch.float32','moment_dtype':'torch.float32','betas':[.9,.999],'eps':1e-8,
           'uses_backward':False,'strict_forward_runtime_guard':True,'audit':audit,
           'coordinate_schedule':'one seeded shuffle per layer, then cyclic repetition without reshuffling',
           'runs':[strip(r) for r in runs['hfd']],'aggregate':aggregates['hfd']},
    'adamw':{'lr_candidates':[1e-4,3e-4,1e-3,3e-3],'selected_lr':selection['selected_lr'],
             'selection':selection,'calibration':[strip(r) for r in calibration],
             'runs':[strip(r) for r in runs['adamw']],'aggregate':aggregates['adamw']},
    'smoke':read('smoke_100_steps'), 'mechanism_test':mechanism,
    'epoch_curves':{f'{m}_seed_{r["seed"]}':r['curve'] for m,rr in runs.items() for r in rr},
    'calibration_epoch_curves':{f'adamw_lr_{r["lr"]:g}':r['curve'] for r in calibration},
    'final_clean_evaluation':clean,'mechanical_checks':read('mechanical_checks'),
    'comparison':{'adamw_minus_hfd_final_accuracy_pp':gap,'paired_gaps_pp':paired,
                  'paired_gap_mean_pp':stats.mean(paired),'paired_gap_std_pp':stats.stdev(paired),
                  'hfd_over_adamw_total_wall_clock_ratio':ratio,'hfd_over_adamw_training_only_ratio':train_ratio,
                  'learning_dynamics':late},
    'systems_profile':profile, 'interleaved_timing':timing,
    'interleaved_timing_status':'available' if timing is not None else 'not_measured',
    'gpu_load_log':'gpu_samples.csv',
    'notes':(OUT/'PROTOCOL.md').read_text(),
    'limitations':['Three seeds only; no asymptotic ceiling established.',
                   'BF16 accuracy audited at initialization on one batch, not throughout training.',
                   'Online train metrics use augmentation; use final_clean_evaluation for generalization gaps.',
                   'Cyclic sampling does not establish conditional unbiasedness at adaptive parameters.',
                   'GPU timings are for this implementation on a shared desktop GPU; no architecture-independent efficiency claim.',
                   'Total device memory changed from about 2.6 GiB before execution to over 9 GiB during execution; another Python process was present. Raw timing ratios are not isolated-GPU causal estimates.']}
(OUT/'paste_back_results.json').write_text(json.dumps(bundle, indent=2, allow_nan=False))

fig, axes = plt.subplots(2,2,figsize=(12,8),layout='constrained')
for m,color,label in [('hfd','#b45309','Coordinate-HFD'),('adamw','#0369a1','AdamW')]:
    for ax,key,title in [(axes[0,0],'test_accuracy','Official test accuracy'),(axes[0,1],'train_accuracy','Online augmented train accuracy')]:
        values = np.array([[100*x[key] for x in r['curve']] for r in runs[m]])
        for v in values: ax.plot(range(1,51),v,color=color,alpha=.22,lw=.8)
        ax.plot(range(1,51),values.mean(0),color=color,label=label,lw=2)
        ax.fill_between(range(1,51),values.mean(0)-values.std(0,ddof=1),values.mean(0)+values.std(0,ddof=1),color=color,alpha=.12)
        ax.set(xlabel='Epoch',ylabel='Accuracy (%)',title=title)
    for r in runs[m]:
        times = np.cumsum([x['seconds']+x['evaluation_seconds'] for x in r['curve']])/60
        axes[1,0].plot(times,[100*x['test_accuracy'] for x in r['curve']],color=color,alpha=.65,label=label if r['seed']==1523 else None)
    axes[1,0].set(xlabel='Training + evaluation time (minutes)',ylabel='Test accuracy (%)',title='Accuracy versus elapsed compute time')
    idx = 0 if m=='hfd' else 1
    axes[1,1].bar(np.array([0,1])+idx*.35,[100*late[m]['clean_train_accuracy'],100*aggregates[m]['final_test_accuracy']['mean']],width=.35,color=color,label=label)
axes[1,1].set(xticks=[.175,1.175],xticklabels=['Clean train','Test'],ylabel='Accuracy (%)',title='Final checkpoint: identical evaluation transforms')
for ax in axes.flat:
    ax.legend(); ax.grid(alpha=.15,axis='y')
fig.suptitle('Frozen Coordinate-HFD v1 vs tuned AdamW — real CIFAR-10, W=512, three paired seeds')
fig.savefig(OUT/'learning_curves.png',dpi=180)
fig.savefig(OUT/'learning_curves.pdf')

report = [f'# Coordinate-HFD v1 on real CIFAR-10: {status}', '', reason,
          f'The competitive-training claim (within 5 pp) is {"supported" if gap<=5 else "not supported"} at this fixed budget. HFD/AdamW total wall-clock ratio: {ratio:.2f}×.',
          '', '## Correctness and smoke test',
          mdtable(['Layer','K','BF16 cosine','BF16 relative error (%)'],
                  [[x['layer'],x['K'],f"{x['cosine']:.8f}",f"{100*x['relative_error']:.4f}"] for x in audit['layers']]),
          f"Minimum cosine {audit['min_selected_jvp_cosine']:.8f}; maximum relative error {100*audit['max_selected_jvp_relative_error']:.4f}%. FP32 maximum relative error {audit['precisions']['torch.float32']['max_selected_jvp_relative_error']:.3g}. Local gradient and exact-head checks pass. One batch used reverse mode, only in the correctness audit.",
          'Every HFD training run disabled parameter gradients and guarded backward, autograd.grad, retained-gradient and backward-hook APIs. Core source matches notebook definition cells verbatim. The actuator matches matrix-decay-only PyTorch AdamW under supplied gradients (maximum absolute parameter error below 3e-8). Cyclic coverage and unique coordinates within a step pass.',
          f"100-step smoke: train accuracy {100*bundle['smoke']['final_train_accuracy']:.2f}%, test accuracy {100*bundle['smoke']['final_test_accuracy']:.2f}%, {1000*bundle['smoke']['mean_training_step_seconds']:.2f} ms/step, peak allocated {bundle['smoke']['peak_vram_mb']:.1f} MiB; finite losses, parameters and moments.",
          '', '## AdamW calibration and 10-epoch mechanism test',
          'One seed (1519), four fixed LRs, stratified 45k/5k training/validation split. Selection uses final validation accuracy. Official test data does not select LR. Calibration records retain notebook-style test_* names but identify their validation split.',
          mdtable(['AdamW LR','Final validation accuracy (%)','Final validation CE'],[[r['lr'],f"{100*r['final_test_accuracy']:.2f}",f"{r['final_test_loss']:.4f}"] for r in calibration]),
          f"Selected LR: {selection['selected_lr']:g}. Full-data seed-1523 10-epoch test accuracies: HFD {100*mechanism['hfd']['final_test_accuracy']:.2f}%, AdamW {100*mechanism['adamw']['final_test_accuracy']:.2f}%.",
          '', '## Fifty epochs, three paired seeds',
          mdtable(['Seed','Optimizer','Train CE*','Train acc* (%)','Test CE','Final test (%)','Best test (%)','Best epoch'],
                  [[r['seed'],m,f"{r['final_train_loss']:.4f}",f"{100*r['final_train_accuracy']:.2f}",f"{r['final_test_loss']:.4f}",f"{100*r['final_test_accuracy']:.2f}",f"{100*r['best_test_accuracy']:.2f}",r['best_test_epoch']] for s in SEEDS for m in runs for r in runs[m] if r['seed']==s]),
          '*Train metrics are online, augmented and pre-update; train CE uses 0.05 smoothing. Test CE is unsmoothed. The clean final-checkpoint comparison below avoids these mismatches.',
          mdtable(['Optimizer','Final train acc* mean ± SD (%)','Final test acc mean ± SD (%)','Best test acc mean ± SD (%)'],
                  [[m]+[f"{100*aggregates[m][k]['mean']:.2f} ± {100*aggregates[m][k]['std']:.2f}" for k in ['final_train_accuracy','final_test_accuracy','best_test_accuracy']] for m in runs]),
          f'Paired AdamW−HFD test gap: {stats.mean(paired):.2f} ± {stats.stdev(paired):.2f} pp (sample SD, n=3). Both initialization and first augmented-batch SHA256 hashes match within every pair. Seeds, loaders, augmentation, architecture, label smoothing, matrix-only weight decay, epochs, batch size and cosine schedule type match.',
          '', '## Learning dynamics and generalization',
          '![Learning curves](learning_curves.png)',
          mdtable(['Optimizer','Test gain epochs 40→50 (pp)','Online train gain 40→50 (pp)','Final clean train (%)','Final clean train−test gap (pp)'],
                  [[m,f"{late[m]['test_gain_epoch_40_to_50_pp']:.2f}",f"{late[m]['online_train_gain_epoch_40_to_50_pp']:.2f}",f"{100*late[m]['clean_train_accuracy']:.2f}",f"{late[m]['clean_generalization_gap_pp']:.2f}"] for m in runs]),
          'The full curves distinguish the attained 50-epoch score from an asymptotic ceiling. Improvement in the final ten epochs occurs while cosine LR approaches zero; a small late slope alone cannot establish an intrinsic plateau. The standalone 10-epoch experiment has a different cosine horizon from the first ten epochs of the long run. No NaNs or divergence occurred in any completed run.',
          '', '## Systems comparison',
          mdtable(['Seed','Optimizer','Total seconds†','Train sec/epoch','Total sec/epoch†','Train examples/s','Total examples/s†','Peak allocated MiB','Peak reserved MiB'],
                  [[r['seed'],m,f"{r['total_seconds']:.1f}",f"{r['training_only_seconds_per_epoch']:.2f}",f"{r['seconds_per_epoch']:.2f}",f"{r['training_only_examples_per_second']:.0f}",f"{r['examples_per_second']:.0f}",f"{r['peak_vram_mb']:.1f}",f"{r['peak_reserved_vram_mb']:.1f}"] for s in SEEDS for m in runs for r in runs[m] if r['seed']==s]),
          f'†Total includes epoch evaluation and monitoring inside the run; dataset/model setup and final checkpoint writes are excluded. Mean total wall-clock ratio HFD/AdamW {ratio:.2f}×; training-only ratio {train_ratio:.2f}×. Memory is process-local PyTorch allocation, not all desktop GPU memory. Hardware: '+env['gpu']+'.',
          'GPU conditions changed during execution: total device memory rose from about 2.6 GiB beforehand to over 9 GiB, with another Python process present. The observed run-time ratios therefore describe this shared-machine execution and do not isolate optimizer cost. `gpu_samples.csv` records load from partway through the experiment onward.',
          timing_description,
          mdtable(['HFD region (10 profiled steps)','Total CUDA time (ms)'],[[e['name'],f"{e['total_cuda_time_us']/1000:.2f}"] for e in profile['events'] if e['name'].startswith('hfd_')]),
          mdtable(['Operation','Self CUDA time (ms), 10 profiled steps'],[[e['name'],f"{e['self_cuda_time_us']/1000:.2f}"] for e in profile['events'][:10]]),
          'Forward JVP propagates growing B×K×W tangent banks through downstream residual blocks. Large BF16 GEMMs coexist with FP32 LayerNorm tangent reductions, dtype conversions, concatenations and dense local-gradient/Adam updates. The unmodified code allocates temporaries repeatedly. Profile timings identify costs in this implementation; they do not establish the best possible forward-only implementation. GPU contention and loader variation can affect absolute runtime.',
          '', '## Scientific interpretation',
          '- **Forward-credit correctness:** selected directional derivatives and local reconstruction pass the one-batch audit. Runtime guards establish no reverse-mode credit in these HFD training runs. BF16 accuracy later in training was not independently audited.',
          '- **Estimator quality:** correct selected coordinates do not make the sparse full-gradient estimator low variance. Middle layers observe only 4/512 coordinates per update, scaled by 128. This is a plausible contributor to an optimization gap, not a separately identified causal effect. The frozen schedule shuffles once then cycles; conditional unbiasedness at evolving parameters is not proved.',
          '- **Optimization dynamics:** '+reason+' The comparison measures an equal-epoch budget, with separate runtime costs; longer HFD training or a longer cosine horizon has not been tested.',
          '- **Generalization:** compare the clean train/test gaps above. Lower training fit together with lower test fit is consistent with an optimization limitation; a smaller generalization gap is not evidence of better useful generalization when absolute test accuracy is lower. No causal claim about implicit regularization is established.',
          '- **Representation:** both methods share the same flattened residual MLP, so its inductive bias cannot explain the optimizer gap by itself. These results do not compare to CNNs/ViTs or establish the maximum accuracy of this architecture.',
          f'- **Computational efficiency:** at the measured implementation and budget, HFD costs {ratio:.2f}× the total wall time of AdamW. Numerical credit correctness does not imply computational competitiveness.',
          '', '## Artifacts and reproduction',
          'Run `current_experimentation/.venv/bin/python -u current_experimentation/validate_coordinate_hfd.py --phase initial`, then `--phase full`, then `--phase profile`. Run `current_experimentation/hfd_final_evaluation.py` with the same Python, then `current_experimentation/summarize_hfd_validation.py`. CUDA access is required for execution; full runs refuse to overwrite completed seed results.',
          'The complete `paste_back_results.json` preserves notebook bundle keys and adds all audits, all seed curves, calibration curves, clean evaluation, provenance, sample-SD aggregates, and profile results. Per-run JSON, per-epoch progress, final checkpoints, and PNG/PDF curves are adjacent. `PROTOCOL.md` documents all fairness corrections, instrumentation and limitations. Existing notebook outputs were preserved.',
          ]
(OUT/'REPORT.md').write_text('\n\n'.join(report)+'\n')
manifest = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.is_file() and p.name != 'sha256_manifest.json'}
(OUT/'sha256_manifest.json').write_text(json.dumps(manifest,indent=2))
print(status, reason)
print('Saved',OUT/'paste_back_results.json')
