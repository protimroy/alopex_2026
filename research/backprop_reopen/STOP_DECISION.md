# B-R01 — STOP (2026-12-01 Toronto)

Scope: close the entire reopened A1/A2/B research branch; no B3, additional candidate tuning, or MNIST. A1/A2 remain untested, not falsified. Phoenix v2 frozen archive and preregistered ALOPEX-U gate remain independent outstanding closure commitments. No archive files changed.

Stage 1 locked in e30b5a72bdb5fc5936e84915757d5c74f52434ac. CPU NumPy 2.3.5. 20 paired initializations, 18 configurations, 3 LR starts, fixed oracle, 1100 trials. 2.081 seconds elapsed in isolated runtime. Oracle 182 calls. All 12 configs with alpha=.001 or .01 fail 10x with nonfinite states. Exactly one of 18 survives: B2 alpha=.1 gamma=.99, 0.1x/1x/10x means 624.55/169.40/1269.20. No emergency brake. Causal floor history decay=.9.

Stage 2 locked in add4de9586f4916e6b82d32795d3a58477bd0146. Independent dev seed 20261202, holdout seed 20261203. 12 baseline dev configurations and 3 starts, 720 dev trials; 200 holdout trials including fixed oracle. 1.820 seconds elapsed. Baseline dev selections: memoryless B1 and B2 both alpha=.2, gamma=0. Candidate frozen. All holdout runs reached target; none nonfinite.

| Method | 0.1x | 1x | 10x | Off-oracle mean |
|---|---:|---:|---:|---:|
| Fixed oracle HB | — | 193.85 | — | — |
| B2 candidate (.1,.99) | 756.70 | 230.50 | 1267.90 | 1012.30 |
| B1 memoryless (.2,0) | 202.85 | 245.95 | 708.70 | 455.775 |
| B2 memoryless (.2,0) | 235.90 | 249.85 | 628.70 | 432.30 |

Candidate 1x degradation +18.906%, exceeding locked 10% ceiling. Off-oracle relative improvement vs strongest control -134.166%, not required +5%. Candidate peak relative loss median at 10x 5.1663e51 vs memoryless B2 9.0761e23; even at 1x candidate max peak 1.9232e26. These are realized finite transient magnitudes, not proof of universal dynamical instability. The candidate was not retuned. Control grid includes .2 whereas stage-1 candidate grid ended at .1; different grids disclosed. The independent oracle noninferiority failure alone is sufficient to stop.

Stage 2 is a sequential necessary comparison, not a completed literature benchmark. Baydin HD / Chu / Gao / Mechanic / Prodigy, rotation/noise, SGD/AdamW, A1/A2, and MNIST not executed. Cannot claim a result against those methods or all possible hypergradient controllers.

Reproduction (NumPy 2.3.5):
```
python research/backprop_reopen/track_b/br01.py br01_results.json
python research/backprop_reopen/track_b/stage2.py stage2_results.json
```
Executed source git blobs verified identical to repo:
br01.py 069a550d20dd017affbe7d732bcbaf80de9b20ba
stage2.py f3b2493bb8403285711029e7b0e7e362d987b958

Full raw results generated in isolated CPU runtime and delivered separately as B-R01-evidence.zip; raw JSON not committed here. SHA256 (runtime-specific elapsed time included):
br01_results.json 0bb91d2e1fedf0e5b3feb14ea241a4f43820d91db008a8d254c0999b41365b9d
stage2_results.json 651ac635a3e07491ad878f3e85ee0589c03cd547ca6757bdc4064104078a9099

Decision: STOP. This is a bounded portfolio decision based on the locked mechanism and budget, not a universal impossibility theorem.
