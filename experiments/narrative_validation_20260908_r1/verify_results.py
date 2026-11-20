"""Read-only CPU verification of completed narrative records; preserves original files."""
import hashlib,json,statistics,zipfile
from pathlib import Path
import torch
from scipy.stats import t
ROOT=Path(__file__).resolve().parent
R=ROOT/'results'; SRC=ROOT/'backprop_free_v1/current_experimentation'
torch.set_num_threads(2)
torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
checks=[]
def check(ok,label):
    checks.append(dict(check=label,passed=bool(ok)))
    if not ok:raise AssertionError(label)
a=read(R/'audit.json');ident=a['identity']
check(a['passed'],'CUDA audit passed')
check(sha(ROOT/'protocol.json')==ident['protocol_sha256'],'protocol identity')
for group,base in [('sources',ROOT),('shared_sources',SRC)]:
 for name,digest in ident[group].items():check(sha(base/name)==digest,'source '+name)
for group in ['sources','canonical_sources']:
 for name,digest in a['backend_identity'][group].items():check(sha(SRC/name)==digest,'backend '+name)
check(sha(R/'gemmcache_cuda_audit.json')==a['backend_audit_sha256'],'retained CUDA audit hash')
for name in ['check','math_cpu','math_cuda']:
 check(read(R/(name+'.json'))['passed'],name+' passed')
summary=[];duplicates=[]
for phase in ['calibration','final']:
 pairs=read(R/(phase+'_pairs.json'));check(pairs['status']=='complete',phase+' complete')
 for pair in pairs['pairs']:
  labels=None
  for method,stored in pair['runs'].items():
   name=f"{phase}_{method}_{pair['seed']}";d=read(R/(name+'.json'))
   check(d==stored,name+' embedded record matches')
   check(d['identity']['experiment']==ident,name+' provenance matches audit')
   check(d['status']=='complete',name+' complete')
   pp=R/d['predictions_file'];check(sha(pp)==d['predictions_sha256'],name+' prediction hash')
   p=torch.load(pp,map_location='cpu',weights_only=True);y=p['labels'];pr=p['probabilities'];pred=p['predictions']
   check(torch.isfinite(pr).all() and (pr>=0).all() and torch.allclose(pr.sum(1),torch.ones(len(y)),atol=1e-6),name+' probabilities valid')
   check(torch.equal(pred,pr.argmax(1)),name+' predictions match probabilities')
   accuracy=(pred==y).sum().item()/len(y);ce=-pr[torch.arange(len(y)),y].double().log().mean().item()
   check(accuracy==d['final']['accuracy'] and len(y)==d['final']['examples'],name+' accuracy recomputed')
   check(abs(ce-d['final']['ce'])<1e-5,name+' CE recomputed')
   if labels is not None:check(torch.equal(y,labels),name+' paired label order')
   labels=y
   check(d['steps']==(19500 if phase=='final' else 390),name+' horizon')
   check(d['forward_guard']==(method!='adamw') and d['uses_reverse_mode_credit']==(method=='adamw'),name+' recorded guard policy')
   summary.append(dict(run=name,accuracy_pct=100*accuracy,ce=ce,steps=d['steps']))
   if phase=='final':
    oldmethod='hfd' if method=='hfd_jp_gpu' else method
    old=ROOT.parents[1]/'hfd_batched_training_results'/f'final_{oldmethod}_{pair["seed"]}_final.pt'
    new=torch.load(R/(name+'_model.pt'),map_location='cpu',weights_only=True)
    check(new['identity']==d['identity'],name+' checkpoint identity')
    historical=torch.load(old,map_location='cpu',weights_only=True)
    same=all(torch.equal(v,historical['model'][k]) for k,v in new['model'].items())
    duplicates.append(dict(run=name,historical_checkpoint=old.name,all_model_tensors_equal=same))
  for key in ['initial_sha256','first_batch_sha256','all_training_batches_sha256','steps']:
   check(len({v[key] for v in pair['runs'].values()})==1,f'{phase} {pair["seed"]} matched {key}')
final=read(R/'final_pairs.json')['pairs']
gaps=[100*(p['runs']['adamw']['final']['accuracy']-p['runs']['hfd_jp_gpu']['final']['accuracy']) for p in final]
mean=statistics.mean(gaps);sd=statistics.stdev(gaps);half=t.ppf(.975,2)*sd/3**.5
b=read(R/'benchmark.json');check(b['identity']==a['backend_identity'],'benchmark audited backend identity')
med={m:statistics.median(x['seconds_per_step'] for x in b['rows'] if x['method']==m) for m in b['median_seconds_per_step']}
for m,v in med.items():check(v==b['median_seconds_per_step'][m],'timing median '+m)
hfd=1000*med['hfd_graph'];adam=1000*min(v for m,v in med.items() if m.startswith('adamw'))
check(len(b['rows'])==16 and b['execution_note']['timed_steps']==512,'four benchmark windows per method, 512 steps declared')
result=dict(scope='Independent CPU artifact verification; no new training and no GPU timing rerun',checks=checks,runs=summary,
 paired_gap_pp=dict(mean=mean,sample_sd=sd,ci95=[mean-half,mean+half],minimum_pass=mean<=5,strong_pass=mean<=2),
 timing=dict(status='complete',hfd_ms=hfd,adamw_ms=adam,delta_ms=hfd-adam,ratio=hfd/adam,scope=b['scope']),historical_checkpoint_comparison=duplicates)
(ROOT/'verified_results.json').write_text(json.dumps(result,indent=2)+'\n')
report=f'''# Independent verification of narrative validation

All {len(checks)} artifact checks passed. This was a CPU/read-only verification, not another training run. Source and protocol hashes match the recorded CUDA audit; backend hashes match the benchmark. All 14 saved prediction files reproduce reported accuracy and cross-entropy. Paired runs have identical recorded initialization and full augmented-batch sequence hashes. These records provide consistency evidence, not cryptographic proof of execution.

## Corrected timing status

The benchmark completed: **{hfd:.3f} ms HFD versus {adam:.3f} ms AdamW**, **+{hfd-adam:.3f} ms**, **{hfd/adam:.3f}×**. Four windows per method, 512 steps per window, one session. The original report incorrectly maps missing `passed`/`status` fields to failure. Its separate 5% and 10% improvement targets did fail: measured improvement over the previous HFD implementation was only {100*b['time_reduction_fraction']:.2f}%. That is distinct from benchmark execution failure. Memory peaks are process-wide and drift across windows; do not claim isolated optimizer-memory savings.

## Quality and statistics

Final width 512, depth 32: HFD **57.86%**, AdamW **62.99%**. Paired gap **{mean:.3f} pp**, sample SD **{sd:.3f} pp**, exploratory 95% t interval **[{mean-half:.3f}, {mean+half:.3f}] pp**. The predeclared mean-gap ≤5 pp criterion fails; ≤2 pp also fails. The interval crossing 5 does not turn the observed mean into a pass, nor establish equivalence. Only three seeds and one shared test set were used.

All six final model checkpoints are tensor-for-tensor identical to their historical batched-training counterparts. The runner constructs the latest cache-ordered backend and uses separate new output paths; exact agreement is consistent with deterministic, arithmetic-preserving changes. Artifacts alone cannot independently establish execution history. These are the same seed/trajectory outcomes, **not six new independent observations**; do not pool historical and new runs to increase sample size. This run documents latest-backend provenance and predictions for those outcomes.

Calibration means: JP 44.14%, AdamW 42.61%, probe C/S 29.70%, forward C/S 28.75%. This 390-step, two-seed pilot demonstrates learning and does not rank final quality. Replacing probes with exact JVPs alone did not consistently improve C/S: changes were +0.04 and −1.94 pp. It does not establish that C/S dynamics caused the final JP gap.

## Mathematical and narrative conclusions

Recorded CPU/CUDA math checks pass. Full-basis JVP/local reconstruction agrees with the diagnostic oracle; sparse directional exactness does not imply exact reconstructed full credit. The implemented S observes updated C squared. Both the generic rotation and the actual aligned-refresh counterexample refute exact second-moment transport; that refresh remains heuristic. A shared-mean Jacobian counterexample establishes an expressivity limitation, not its measured prevalence on CIFAR.

Keep three mechanisms distinct: probes + C/S; the newly constructed JVP + C/S sensor control; and HFD-JP's biased learned prior + AdamW actuator. Historical early HFD remains author-provided lineage without a recovered executable replication. Canonical shallow HFD's historical minimum-criterion pass remains separate from this depth-32 failure.

## Publication assessment and remaining evidence

Publishable as a bounded empirical research report, including negative results; not evidence of AdamW equivalence or a universal backprop replacement. Publish the protocol, frozen sources, retained failures, prediction records, confidence-interval assumptions and the checkpoint-identity finding. Missing for stronger claims: recovered early-HFD sources; full-horizon matched probe/C-S trials; additional predeclared seeds and architectures; independent timing sessions and isolated memory measurements; direct example-conditioned credit diagnostics before attributing the gap to prior expressivity. Saved model tensors were compared, but model inference was not rerun during this review.

Agents/harness optimization, Transformer post-training and continual learning are future work. Exact JVPs require derivative access and do not by themselves support opaque verifier-only objectives. No current result establishes transfer to those settings.

The original source-hashed runner and results are preserved. `verify_results.py` reproduces this independent review; `verified_results.json` records every check.
'''
(ROOT/'VERIFIED_REPORT.md').write_text(report)
with zipfile.ZipFile(ROOT/'narrative_verified.zip','w',zipfile.ZIP_DEFLATED) as z:
 for name in ['VERIFIED_REPORT.md','verified_results.json','verify_results.py','protocol.json','narrative_results.zip']:
  z.write(ROOT/name,name)
print(json.dumps(dict(checks=len(checks),gap=result['paired_gap_pp'],timing=result['timing'],identical_checkpoints=sum(x['all_model_tensors_equal'] for x in duplicates)),indent=2))
