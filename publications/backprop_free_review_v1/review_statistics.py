#!/usr/bin/env python3
"""Recompute the frozen experiment review. Read-only ZIP input; no training or network."""
import argparse,csv,hashlib,io,itertools,json,math,statistics,zipfile
from pathlib import Path
import scipy
from scipy.stats import t as student_t


def digest(raw):return hashlib.sha256(raw).hexdigest()

def stats(values, test_zero=False):
    n=len(values);mean=statistics.mean(values);sd=statistics.stdev(values);se=sd/math.sqrt(n)
    crit=float(student_t.ppf(.975,n-1))
    statistic=mean/se if se else math.copysign(math.inf,mean)
    exact=sum(abs(statistics.mean([s*x for s,x in zip(signs,values)]))>=abs(mean)-1e-10
              for signs in itertools.product([-1,1],repeat=n))/(2**n)
    result = dict(n=n,values=values,mean=mean,sample_sd=sd,standard_error=se,
                ci95_t=[mean-crit*se,mean+crit*se],upper95_one_sided=mean+float(student_t.ppf(.95,n-1))*se,
                paired_t_p_two_sided=float(2*student_t.sf(abs(statistic),n-1)),
                exact_sign_flip_p_two_sided=exact)
    if not test_zero:
        result.pop("paired_t_p_two_sided"); result.pop("exact_sign_flip_p_two_sided")
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=Path(__file__).parent/'frozen/backprop_free_v1.zip')
    p.add_argument('--out',type=Path,default=Path(__file__).parent/'recomputed')
    p.add_argument('--plots',action='store_true',help='Write standalone SVG and PNG charts; requires matplotlib')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    z=zipfile.ZipFile(a.archive);prefix='backprop_free_v1/'
    def raw(name):return z.read(prefix+name)
    def read(name):return json.loads(raw(name))
    checks=[]
    def check(label,condition):
        if not condition:raise AssertionError(label)
        checks.append(label)
    def close(label,x,y):check(label,math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-9))
    manifest=read('publication_manifest.json')
    for name,h in manifest['files'].items():check('file SHA256: '+name,digest(raw(name))==h)
    frozen=read('hfd_final_results/frozen_algorithm.json')
    check('frozen candidate did not select on official test',frozen['selected_using_official_test'] is False)
    check('prior-only rank16 frozen configuration',frozen['config']==dict(estimator='control_variate',rank=16,lr=.001,prior_rate=1.,correction=False))
    for name,h in frozen['sources'].items():check('canonical source: '+name,digest(raw('current_experimentation/'+name))==h)
    cases=[];perseed=[]
    specs=[('hfd_jp_scaling_results/hfd_jp_scaling_results.json',['canonical','width1024','width2048','depth16']),
           ('hfd_jp_fp32_depth_results/hfd_jp_scaling_results.json',['depth32'])]
    def run_pair(case,seed,hfd,adam):
        for key in ['initial_parameters_sha256','first_augmented_batch_sha256']:
            check(f'{case}/{seed} matched {key}',isinstance(hfd.get(key),str) and hfd[key]==adam.get(key))
        for label,run in [('hfd',hfd),('adamw',adam)]:
            check(f'{case}/{seed}/{label} complete',run['status']=='complete' and len(run['curve'])==50)
            check(f'{case}/{seed}/{label} epochs', [c['epoch'] for c in run['curve']]==list(range(1,51)))
            close(f'{case}/{seed}/{label} final curve',run['final_evaluation_accuracy'],run['curve'][-1]['evaluation_accuracy'])
            close(f'{case}/{seed}/{label} sum training time',run['training_seconds'],sum(c['training_seconds'] for c in run['curve']))
            acc=run['final_evaluation_accuracy'];check(f'{case}/{seed}/{label} valid accuracy',0<=acc<=1)
            close(f'{case}/{seed}/{label} 10000-example granularity',acc*10000,round(acc*10000))
        check(f'{case}/{seed} forward guard',hfd.get('strict_forward_guard_active') is True and hfd.get('uses_reverse_mode_credit') is False)
        perseed.append(dict(case=case,seed=seed,hfd_percent=100*hfd['final_evaluation_accuracy'],adamw_percent=100*adam['final_evaluation_accuracy'],gap_pp=100*(adam['final_evaluation_accuracy']-hfd['final_evaluation_accuracy'])))
    for source,names in specs:
        report=read(source)
        for name in names:
            c=report['cases'][name];check(name+' complete',c['status']=='complete')
            check(name+' reserved paired seeds',[p['seed'] for p in c['per_seed']]==[1523,1524,1525])
            for pair in c['per_seed']:
                h,ad=pair['hfd'],pair['adamw'];run_pair(name,pair['seed'],h,ad)
                for label,run in [('hfd',h),('adamw',ad)]:
                    check(f'{name}/{pair["seed"]}/{label} test split',run['evaluation_split']=='official_test')
                    check(f'{name}/{pair["seed"]}/{label} canonical source identity',run['identity']['sources']==frozen['sources'])
                    check(f'{name}/{pair["seed"]}/{label} expected batch updates',run['steps']==19500)
                # Verify embedded summary runs also match the independent per-run artifacts.
                folder=source.rsplit('/',1)[0]
                for label,run in [('hfd',h),('adamw',ad)]:
                    file=(f'hfd_final_results/final_{label}_{pair["seed"]}.json' if name=='canonical'
                          else f'{folder}/{name}_{label}_{pair["seed"]}.json')
                    check(f'{name}/{pair["seed"]}/{label} standalone run agrees',read(file)==run)
            rows=[x for x in perseed if x['case']==name]
            out=dict(case=name,source=source,width=c['width'],hidden_stages=c['hidden_stages'],rank=16,
                     rank_fraction=16/c['width'],variant='FP32 full-minibatch tangents' if name=='depth32' else 'BF16 full-minibatch tangents',
                     hfd=stats([x['hfd_percent'] for x in rows]),adamw=stats([x['adamw_percent'] for x in rows]),gap=stats([x['gap_pp'] for x in rows],test_zero=True))
            for field,saved in [('hfd','hfd_accuracy_percent'),('adamw','adamw_accuracy_percent'),('gap','gap_pp')]:
                close(name+' '+field+' mean',out[field]['mean'],c[saved]['mean']);close(name+' '+field+' SD',out[field]['sample_sd'],c[saved]['sample_std'])
            out['predeclared_mean_gate_passed']=out['gap']['mean']<=5
            check(name+' gate',out['predeclared_mean_gate_passed']==c['minimum_passed'])
            cases.append(out)
    batch=read('hfd_batched_training_results/hfd_fair_results.json');rows=[]
    for pair in batch['pairs']:
        run_pair('batched_depth32',pair['seed'],pair['hfd'],pair['adamw'])
        close('batched pair gap',pair['gap_pp'],100*(pair['adamw']['final_evaluation_accuracy']-pair['hfd']['final_evaluation_accuracy']))
    rows=[x for x in perseed if x['case']=='batched_depth32']
    out=dict(case='batched_depth32',source='hfd_batched_training_results/hfd_fair_results.json',width=512,hidden_stages=32,rank=16,rank_fraction=.03125,
             variant='Earlier sampled, optimized implementation; not latest GEMM-cache chain',hfd=stats([x['hfd_percent'] for x in rows]),adamw=stats([x['adamw_percent'] for x in rows]),gap=stats([x['gap_pp'] for x in rows],test_zero=True))
    close('batched aggregate gap',out['gap']['mean'],batch['mean_gap_pp'])
    close('batched gap SD',out['gap']['sample_sd'],batch['gap_sample_std_pp'])
    out['predeclared_mean_gate_passed']=out['gap']['mean']<=5;check('batched gate',out['predeclared_mean_gate_passed']==batch['minimum_passed']);cases.append(out)
    base={x['seed']:x for x in perseed if x['case']=='canonical'}
    depth_effects={}
    for name in ['depth16','depth32']:
        rows=[x for x in perseed if x['case']==name]
        depth_effects[name]={field:stats([x[field]-base[x['seed']][field] for x in rows],test_zero=True) for field in ['hfd_percent','adamw_percent','gap_pp']}
    b=read('hfd_gemmcache_results/benchmark.json');timings={}
    for method,saved in b['median_seconds_per_step'].items():
        rows=[x for x in b['rows'] if x['method']==method];vals=[x['seconds_per_step']*1000 for x in rows]
        check(method+' four repeats',sorted(x['repeat'] for x in rows)==list(range(4)))
        for row in rows:close('timing throughput '+method,128/row['seconds_per_step'],row['examples_per_second'])
        timings[method]=dict(ms=vals,median_ms=statistics.median(vals),min_ms=min(vals),max_ms=max(vals),sample_sd_ms=statistics.stdev(vals),peak_allocated_mib=[x['peak_allocated_mib'] for x in rows])
        close('timing median '+method,statistics.median(vals)/1000,saved)
    best=min([m for m in timings if m.startswith('adamw')],key=lambda m:timings[m]['median_ms'])
    h=timings['hfd_graph']['median_ms'];ad=timings[best]['median_ms'];prev=timings['hfd_previous']['median_ms']
    close('timing delta',h-ad,b['delta_ms']);close('timing ratio',h/ad,b['candidate_to_best_adamw_ratio']);close('GEMM improvement',1-h/prev,b['time_reduction_fraction'])
    check('5% systems gate',(1-h/prev>=.05)==b['five_percent_target_passed'])
    for name,sha in b['identity']['sources'].items():check('systems source '+name,digest(raw('current_experimentation/'+name))==sha)
    local=read('hfd_gemmcache_results/audit.json');check('systems audit passed',local['passed'] is True and local['stage']=='complete')
    check('systems audit agrees with benchmark identity',local['identity']==b['identity'])
    check('systems local exactness',all(x['exact'] for x in local['local']))
    for source in ['fs2t_release_results/audit_cpu.json','hfd_final_results/cpu_checks.json']:
        check(source+' passed',read(source)['passed'] is True)
    costs=[]
    for rep in range(4):
        hrow=next(x for x in b['rows'] if x['repeat']==rep and x['method']=='hfd_graph')
        arow=next(x for x in b['rows'] if x['repeat']==rep and x['method']==best)
        prow=next(x for x in b['rows'] if x['repeat']==rep and x['method']=='hfd_previous')
        costs.append(dict(repeat=rep,ratio=hrow['seconds_per_step']/arow['seconds_per_step'],delta_ms=1000*(hrow['seconds_per_step']-arow['seconds_per_step']),reduction_vs_previous_percent=100*(1-hrow['seconds_per_step']/prow['seconds_per_step'])))
    cnn_file='current_experimentation/results_alopex_bia_cnn_bridge_v70/generalization_length_ladder/train10000_steps390_780_1170_5seeds/summary.csv'
    cnn_bytes=(Path(__file__).parent/'frozen/v70_summary.csv').read_bytes()
    cnn_rows=list(csv.DictReader(io.StringIO(cnn_bytes.decode())))
    cnn_rows=[r for r in cnn_rows if int(r['horizon_steps'])==1170]
    seed_ids=sorted(set(int(r['replicate_seed']) for r in cnn_rows));cnn_pairs=[]
    for seed in seed_ids:
        rows=[r for r in cnn_rows if int(r['replicate_seed'])==seed]
        h=next(r for r in rows if r['kind']=='p1');ad=next(r for r in rows if r['kind']=='adamw')
        cnn_pairs.append(dict(seed=seed,probe_percent=100*float(h['final_validation_accuracy']),adamw_percent=100*float(ad['final_validation_accuracy'])))
    cnn=dict(source=cnn_file,supplement='frozen/v70_summary.csv',sha256=digest(cnn_bytes),scope='Historical v70 CNN validation, not FS-2T or official-test evidence',pairs=cnn_pairs,
             probe=stats([x['probe_percent'] for x in cnn_pairs]),adamw=stats([x['adamw_percent'] for x in cnn_pairs]),gap=stats([x['adamw_percent']-x['probe_percent'] for x in cnn_pairs],test_zero=True))
    close('historical CNN probe mean',cnn['probe']['mean'],42.264);close('historical CNN Adam mean',cnn['adamw']['mean'],58.056)
    result=dict(archive_sha256=digest(a.archive.read_bytes()),analysis_scipy=scipy.__version__,scope='Recomputed archived results, no new training; exploratory conditional seed uncertainty',
                checks_passed=len(checks),failed_checks=[],cases=cases,depth_effects=depth_effects,
                timing=dict(methods=timings,best_adamw=best,hfd_ms=timings['hfd_graph']['median_ms'],adamw_ms=timings[best]['median_ms'],delta_ms=b['delta_ms'],ratio=b['candidate_to_best_adamw_ratio'],reduction_fraction=b['time_reduction_fraction'],repeat_comparisons=costs,inference='Four rotating-order repeat windows in one session; not independent training runs or independent hardware sessions',timed_steps_recorded=False),historical_cnn=cnn,
                limitations=['Three training seeds per main configuration; fixed CIFAR test set','Student-t intervals assume independent approximately normal seed differences; untestable with n=3','No adjustment for multiple exploratory comparisons','No per-example predictions: no paired image-level McNemar or hierarchical bootstrap','No repaired FS-2T CUDA/quality evidence','No latest systems-chain full-training quality evidence'])
    (a.out/'statistics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (a.out/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    with (a.out/'per_seed.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(perseed[0]));writer.writeheader();writer.writerows(perseed)
    lines=['| Case | HFD % ± SD | AdamW % ± SD | Gap pp | Exploratory paired 95% t CI | Mean ≤5 pp gate |','|---|---:|---:|---:|---:|---|']
    for c in cases:
        h,ad,g=c['hfd'],c['adamw'],c['gap'];lo,hi=g['ci95_t']
        lines.append(f"| {c['case']} | {h['mean']:.2f} ± {h['sample_sd']:.2f} | {ad['mean']:.2f} ± {ad['sample_sd']:.2f} | {g['mean']:.3f} | [{lo:.3f}, {hi:.3f}] | {'Pass' if c['predeclared_mean_gate_passed'] else 'Fail'} |")
    (a.out/'table.md').write_text('\n'.join(lines)+'\n')
    if a.plots:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.size':10,'svg.fonttype':'none'})
        fig,ax=plt.subplots(figsize=(9,4.5));labels=[]
        for i,c in enumerate(cases):
            g=c['gap'];lo,hi=g['ci95_t'];color='#176ea0' if c['predeclared_mean_gate_passed'] else '#b74526'
            ax.errorbar(g['mean'],i,xerr=[[g['mean']-lo],[hi-g['mean']]],fmt='o',color=color,capsize=4)
            labels.append({'canonical':'W512 / H7 reference','width1024':'W1024 / H7','width2048':'W2048 / H7','depth16':'W512 / H16','depth32':'W512 / H32 FP32','batched_depth32':'W512 / H32 earlier GPU'}[c['case']])
        ax.set_yticks(range(len(labels)),labels);ax.invert_yaxis();ax.axvline(5,color='#b74526',linestyle='--',label='Predeclared mean-gap gate: 5 pp');ax.axvline(2,color='#78828a',linestyle=':',label='Strong mean-gap target: 2 pp')
        ax.set_xlabel('AdamW − HFD accuracy (percentage points)');ax.set_title('Three paired seeds per case · exploratory 95% Student-t intervals');ax.legend(loc='lower left',fontsize=8);fig.tight_layout()
        for ext in ['svg','png']:fig.savefig(a.out/f'paired_gaps.{ext}',dpi=180)
        plt.close(fig)
    print('\n'.join(lines));print('PASS:',len(checks),'checks. Outputs:',a.out)


if __name__=='__main__':main()
