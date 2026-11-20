"""Evidence-only report: missing runs remain explicitly incomplete."""
import json
from pathlib import Path
import statistics as stats
import hfd_final_support as s


def optional(name):
    path=s.OUT/name
    return json.loads(path.read_text()) if path.exists() else None


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def specification(config):
    kind=config['estimator'];ranks=config.get('K',[config.get('rank',16)]*7)
    common={
        'estimator':kind,'hyperparameters':config,'ranks':ranks,'rank_over_width':[r/512 for r in ranks],
        'directions_per_step':sum(ranks),'width':512,'hidden_transformations':7,'classes':10,
        'primal':'a0=W0 x+b0; h0=GELU(a0); ai=Wi LN(h[i-1])+bi; hi=h[i-1]+0.5 GELU(ai); z=Wh LN(h6)+bh',
        'output_derivative':'e=softmax(z)-[(1-0.05)*onehot(y)+0.05/10], per example before batch averaging',
        'local_realization':'For hidden-state credit gh: ga0=GELUprime(a0)*gh0; gai=0.5*GELUprime(ai)*ghi. GWi=mean_b gai_b outer xi_b; Gbi=mean_b gai_b. Head uses e.T @ LN(h6)/B and mean(e).',
        'adam':'m=0.9m+0.1 G; v=0.999v+0.001 G^2; bias-correct by global step; matrices decay by (1-lr*0.01), biases do not decay; theta-=lr*mhat/(sqrt(vhat)+1e-8).',
        'schedule':'lr(t)=base_lr*(1+cos(pi*(t-1)/(T-1)))/2, T=epochs*floor(Ntrain/128)',
        'initialization':'Notebook Xavier input/head weights; residual weights Xavier gain 0.7; biases zero; non-affine LayerNorm; FP32 parameters/moments; BF16 tangent GEMMs, FP32 LayerNorm tangent algebra.',
        'jvp_gemm_flops':'2 B W^2 sum_{j=1}^{L-1} sum_{i<j} r_i + 2 B W C sum_i r_i; excludes primal, decoding, local gradients, Adam and elementwise tangent operations.',
        'memory':'O(P) parameters and two FP32 Adam moments, O(BLW) primal caches, O(BW sum_i r_i) maximum tangent bank; shared Hadamard cache O(W^2). No reverse activation graph.',
        'scope':'Reference for this differentiable residual MLP, not yet a framework-wide drop-in optimizer. Requires JVP access, not opaque verifier-only signals.'}
    if kind=='coordinate':
        common.update(direction_rule='One seeded permutation per layer, cyclic without replacement within a step, repeated without reshuffling.',
                      credit='Forward JVPs at preactivation coordinates; ghat_a[b,j]=(W/K)*D_ej L_b at selected j, zero elsewhere.',
                      persistent_credit_state='Permutation and offset per layer; no gradient oracle or dense credit memory.')
        if config.get('second_moment')=='sampling_corrected':
            common['adam_second_moment_override']='v=0.999v+0.001*(K_i/W)*Ghat_i^2 for hidden weights/biases; head factor 1. Under fixed-gradient uniform sampling this removes 1/p squared-observation inflation, not a claim of conditional unbiasedness of adaptive cyclic training.'
    else:
        common.update(direction_rule='U=diag(signs)*H[:,selected_columns], H normalized Walsh-Hadamard. Fresh columns/signs each step, orthonormal columns; E[U U.T]=(r/W)I.',
                      forward_measurement='M[b,k,c]=D_{U[:,k]} z_b[c], injected at hidden state hi; transport all active channels downstream with analytic forward JVPs. d_b=M_b e_b.',
                      credit='ghat_h=(W/r) U d; directions and measurements are per example when independent.',
                      persistent_credit_state='Dedicated direction RNG; no oracle-learned state.')
        if kind=='independent':common['direction_rule']+=' Each example gets independent row signs conditional on the shared column set, preserving per-example orthogonality and conditional isotropy.'
        if kind=='control_variate':
            corrected=config.get('correction',True)
            common.update(persistent_credit_state='A_i in R^(W x C), initialized to zero, plus dedicated direction RNG; state fitted only from forward logit JVP channels.',
                          primal_feature='s_b = inverse standard deviation cached at the final head LayerNorm.',
                          prediction='p_b=s_b A_i e_b.',
                          credit=('ghat_b=p_b+(W/r) U (d_b-U.T p_b).' if corrected else 'ghat_b=p_b (biased learned forward-credit predictor).'),
                          predictor_update='AFTER decoding the current credit: A_i <- A_i + eta U [mean_b(M_b/s_b)-U.T A_i], eta=1. The current random sketch cannot affect its own prior before decoding.',
                          residual_correction_enabled=corrected,
                          unbiased_with_exact_jvps=corrected,
                          residual_guarantee=('With exact JVPs, fresh conditionally isotropic U and the pre-measurement predictor held fixed, E[ghat|past,current primal]=g_h. BF16 introduces audited numerical error. This guarantee applies only when residual correction is enabled.' if corrected else None),
                          estimator_property=('Unbiased residual-corrected estimator under the stated exact-JVP assumptions.' if corrected else 'Biased learned predictor. Sparse forward measurements update a persistent credit operator; no unbiased-gradient guarantee applies.'),
                          additional_memory='O(L W C) FP32 estimated common-Jacobian state. It is not the exact per-example Jacobian; C=10 here, so large-output scaling is unvalidated.')
            common['name']='Jacobian-Control-Variate HFD' if corrected else 'Jacobian-Prior HFD'
            if config==dict(estimator='control_variate',rank=16,lr=.001,prior_rate=1.,correction=False):
                common['name']='HFD-JP v1.0'
            common['implementation_dispatch_note']='The historical estimator=control_variate key is retained for executable configuration compatibility; correction determines the estimator actually used.'
    return common


def generate():
    protocol=optional('research_protocol.json');anchor=optional('anchor_diagnostics.json')
    geometry=optional('geometry_diagnostics.json');frozen=optional('frozen_algorithm.json')
    scaling=optional('scaling_benchmark.json')
    calibration={}
    for path in sorted(s.OUT.glob('cal_*.json')):
        r=json.loads(path.read_text())
        if r.get('status')=='complete':calibration[path.stem[4:]]=r
    final={m:[] for m in ['hfd','adamw']};missing=[];final_failures={}
    for seed in [1523,1524,1525]:
        for method in final:
            name=f'final_{method}_{seed}.json';r=optional(name)
            failure=optional(f'final_{method}_{seed}_failure.json')
            if r is None and failure is not None:final_failures[name]=failure
            elif r is None:missing.append(name)
            else:final[method].append(r)
    complete=not missing and len(final['adamw'])==3 and frozen is not None and anchor is not None and anchor['passed']
    aggregates={};comparison={};verdict=None
    if complete and final_failures:
        verdict='NO COMPETITIVE SPARSE-FORWARD HFD FOUND'
        comparison={'minimum_criterion_met':False,'reason':'Frozen finalist did not complete all three seeds; inspect divergence versus systems-failure records. No missing accuracy is imputed.'}
    elif complete:
        for i in range(3):
            for field in ['initial_parameters_sha256','first_augmented_batch_sha256']:
                assert final['hfd'][i][field]==final['adamw'][i][field], 'Holdout pairing failed'
            for method in final:
                r=final[method][i]
                assert r['status']=='complete' and len(r['curve'])==50 and r['steps']==19500
                assert not r['nan_or_divergence']
                if method=='hfd':
                    assert r['identity']['config']==frozen['config']
                    assert r['strict_forward_guard_active'] and not r['uses_reverse_mode_credit']
        metrics=['final_train_loss','final_train_accuracy','final_evaluation_loss','final_evaluation_accuracy',
                 'best_evaluation_accuracy','total_seconds','training_seconds','examples_per_second',
                 'training_examples_per_second','peak_allocated_mib']
        aggregates={m:{k:{'mean':stats.mean(r[k] for r in runs),'std':stats.stdev(r[k] for r in runs)}
                       for k in metrics} for m,runs in final.items()}
        gaps=[100*(a['final_evaluation_accuracy']-h['final_evaluation_accuracy']) for a,h in zip(final['adamw'],final['hfd'])]
        gap=stats.mean(gaps)
        verdict='FINAL HFD FOUND' if gap<=5 else 'NO COMPETITIVE SPARSE-FORWARD HFD FOUND'
        comparison={'gap_adamw_minus_hfd_pp':gap,'paired_gaps_pp':gaps,'gap_sample_std_pp':stats.stdev(gaps),
                    'minimum_criterion_met':gap<=5,'strong_criterion_met':gap<=2,
                    'mean_total_time_ratio':aggregates['hfd']['total_seconds']['mean']/aggregates['adamw']['total_seconds']['mean'],
                    'mean_training_time_ratio':aggregates['hfd']['training_seconds']['mean']/aggregates['adamw']['training_seconds']['mean'],
                    'statistical_note':'Three seeds, sample SD; within-threshold performance does not prove statistical equivalence.'}
    qualification=None
    if comparison.get('minimum_criterion_met'):
        qualification=('Minimum and strong accuracy-gap criteria passed on this benchmark; statistical equivalence is not established.'
                       if comparison['strong_criterion_met'] else
                       'Minimum criterion passed on this benchmark; strong parity not yet reached. Not AdamW-equivalent.')
    bundle={'execution_status':'complete' if complete else 'incomplete','verdict':verdict,
        'verdict_qualification':qualification,
        'missing_final_runs':missing,'algorithm':specification(frozen['config']) if frozen else None,
        'frozen_selection':frozen,'protocol':protocol,'calibration_runs':calibration,'holdout_runs':final,
        'aggregate':aggregates,'comparison':comparison,'jvp_and_trajectory_anchors':anchor,
        'final_failures':final_failures,
        'geometry_diagnostics':geometry,'scaling_benchmark':scaling,
        'cpu_implementation_checks':optional('cpu_checks.json'),
        'missing_measurements':[] if scaling else ['scaling_benchmark.json'],
        'failed_or_interrupted_runs':{p.name:json.loads(p.read_text()) for p in s.OUT.glob('*_failure.json')},
        'limitations':['Selection/calibration use one seed; final comparison uses three.',
                       'Shadow-moment diagnostics do not by themselves establish a causal training mechanism.',
                       'Positive/negative conclusions apply only to the tested family, architecture and budget.',
                       'Width/depth benchmarks measure compute, not preserved quality at those scales.',
                       'No support for opaque black-box/verifier-only optimization is claimed.',
                       'Model-specific analytic JVP implementation is not a general drop-in library.',
                       'A full-rank diagnostic is not counted as a sparse-forward method.',
                       'GPU sharing/clock variation can affect timings; no hardware-isolated causal efficiency claim.']}
    s.save('hfd_final_results.json',bundle)
    lines=[verdict or 'VALIDATION INCOMPLETE','',
           qualification or 'No successful completed holdout criterion is asserted.',
           'The algorithm is frozen using held-out training validation only. No official-test-driven refinement is performed.' if frozen else 'No candidate has been frozen.',
           '', '## Diagnosis and anchors']
    if anchor:
        lines += [f"Exact-actuator/full-forward/new-channel audit passed: {anchor['passed']}.",
            table(['Step','Oracle actuator update cosine','Oracle actuator update rel. error','Full-forward update cosine','Full-forward update rel. error','Full-forward parameter rel. error'],
                  [[r['step'],f"{r['oracle_actuator_update']['cosine']:.8f}",f"{r['oracle_actuator_update']['relative_error']:.3g}",f"{r['full_forward_update']['cosine']:.8f}",f"{r['full_forward_update']['relative_error']:.3g}",f"{r['full_forward_parameters']['relative_error']:.3g}"] for r in anchor['trajectory']]),
            'These controls test actuator implementation and full-rank realization. They do not establish compressed-estimator quality. Reverse-mode oracle measurements are isolated in hfd_final_oracle_diagnostics.py.']
    if geometry:
        lines += [table(['Diagnostic estimator','Tail mean post-Adam cosine','Tail mean parameter-gradient relative error'],
                        [[k,f"{v['mean_update_cosine']:.4f}",f"{v['mean_gradient_relative_error']:.4f}"] for k,v in geometry['tail_aggregate'].items()]),
                  'Oracle linear/subspace rows are representational controls, never HFD candidates. Spectrum and temporal-energy measurements by layer are preserved in JSON. Large gradient errors with improved post-Adam cosine require trajectory validation; the table is not a substitute for training.']
    lines += ['', '## Calibration, failed hypotheses and ablations',
              table(['Candidate','Final train CE','Online train (%)','Clean train (%)','Validation (%)','Training seconds'],
                    [[k,f"{r['final_train_loss']:.4f}",f"{100*r['final_train_accuracy']:.2f}",f"{100*r['clean_train']['accuracy']:.2f}",f"{100*r['final_evaluation_accuracy']:.2f}",f"{r['training_seconds']:.1f}"] for k,r in calibration.items()]),
              'Compare original vs matched-LR coordinates for LR; matched-LR vs moment-corrected for Adam scaling; uniform16 coordinates vs orthogonal16 for basis geometry at matched allocation; orthogonal16 vs independent16 for batch-shared sketch noise; orthogonal16 vs CV16 for the learned predictor; CV16 vs prior16 for residual correction. CV32 is a targeted refinement of a new estimator, not another middle-coordinate bandwidth sweep.',
              'A failed ablation limits that explanation in this experiment; it does not prove all alternatives impossible. All completed and failed-run artifacts remain visible.']
    if frozen:
        lines += ['', '## Frozen algorithm',f"Selected: **{bundle['algorithm'].get('name',frozen['name'])}** (run identifier `{frozen['name']}`), calibration gap {frozen['calibration_gap_pp']:.2f} pp.",
                  '```json\n'+json.dumps(bundle['algorithm'],indent=2)+'\n```']
    lines += ['', '## CIFAR-10 holdout comparison',
              table(['Seed','Method','Online train (%)','Clean train (%)','Final test (%)','Best test (%)','Test CE','Seconds','Train examples/s','Peak MiB'],
                    [[r['seed'],m,f"{100*r['final_train_accuracy']:.2f}",f"{100*r['clean_train']['accuracy']:.2f}",f"{100*r['final_evaluation_accuracy']:.2f}",f"{100*r['best_evaluation_accuracy']:.2f}",f"{r['final_evaluation_loss']:.4f}",f"{r['total_seconds']:.1f}",f"{r['training_examples_per_second']:.0f}",f"{r['peak_allocated_mib']:.1f}"] for m,runs in final.items() for r in runs])]
    if complete and not final_failures:
        lines += [table(['Method','Final test mean ± sample SD (%)','Online train mean ± sample SD (%)'],
                        [[m,f"{100*a['final_evaluation_accuracy']['mean']:.2f} ± {100*a['final_evaluation_accuracy']['std']:.2f}",f"{100*a['final_train_accuracy']['mean']:.2f} ± {100*a['final_train_accuracy']['std']:.2f}"] for m,a in aggregates.items()]),
                  f"AdamW−HFD gap: {comparison['gap_adamw_minus_hfd_pp']:.2f} pp. Total-time ratio: {comparison['mean_total_time_ratio']:.2f}×; training-only ratio: {comparison['mean_training_time_ratio']:.2f}×.",
                  qualification if comparison['minimum_criterion_met'] else 'No tested finalist meets the fixed 5-pp criterion. This bounds the tested sparse-forward family and budget, not all possible forward-only algorithms.']
    elif final_failures:lines += ['Frozen-finalist failures: '+', '.join(final_failures)+'. No missing accuracy is imputed; distinguish numerical divergence from resource failure in the JSON.']
    else:lines += ['Missing final runs: '+', '.join(missing)+'. No success or negative-family verdict is assigned yet.']
    if scaling:
        lines += ['', '## Width/depth compute scaling',
                  table(['Width','Depth','Method','Channels','JVP GEMM FLOPs','ms/step','Peak MiB'],
                        [[r['width'],r['hidden_stages'],r['method'],r['directions_per_step'],r['jvp_gemm_flops_per_step'],f"{1000*r['seconds_per_step']:.2f}",f"{r['peak_allocated_mib']:.1f}"] for r in scaling['runs']]),scaling['note']]
    else:lines += ['', 'Width/depth compute benchmark has not been run; no measured scaling claim is available.']
    lines += ['', '## Remaining limitations']+['- '+x for x in bundle['limitations']]
    if any(final.values()):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        for method,color in [('hfd','#b45309'),('adamw','#0369a1')]:
            for r in final[method]:
                for ax,key in zip(axes,['train_accuracy','evaluation_accuracy']):
                    ax.plot([x['epoch'] for x in r['curve']],[100*x[key] for x in r['curve']],color=color,alpha=.65,label=f"{method} {r['seed']}")
        for ax,title in zip(axes,['Online augmented train','Official test']):
            ax.set(xlabel='Epoch',ylabel='Accuracy (%)',title=title);ax.grid(alpha=.2);ax.legend(fontsize=7)
        fig.savefig(s.OUT/'learning_curves.png',dpi=180)
        plt.close(fig)
        lines += ['', '![Learning curves](learning_curves.png)']
    (s.OUT/'REPORT.md').write_text('\n\n'.join(lines)+'\n')
    print(verdict or 'VALIDATION INCOMPLETE')
    print('Saved',s.OUT/'hfd_final_results.json')
