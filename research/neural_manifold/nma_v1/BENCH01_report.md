# BENCH-01 — NMA v1.0rc1 consolidation and initial benchmarks

Decision: freeze nominal MECH37 stochastic learner as reference; retain norm-matched deterministic variant as a control. Begin broad benchmarking, not BP replacement. No new optimizer mechanism promoted. 24/24 fixed-step final-weight hashes reproduced across 2 depths, 6 seeds, 2 variants. 3/3 automated tests passed. Candidate has no exact hidden gradient or autodiff; local output derivative, activation derivative and recursively learned feedback remain. Not Noise-compliant.

180 complete paired runs + 18 timing pilots, three seeds, 3 datasets (Digits, synthetic multiclass, Breast Cancer Wisconsin tabular), depths 4 and 8, 5 arms, equal updates and direct CPU budgets. 0 solver failures, max budget overshoot 2.79%. Training-only calibration/standardization; held-out validation curves and final test evaluation. No tuning. Initial process timed out after synthetic depth8 seed 380000; saved 100 runs were preserved and remaining 20 completed with the same .43s budget. Tabular segment executed independently. Timing remains hardware and process dependent. Pilots were used only for timing, though final test values are recorded by the runner. The tabular dataset is an offline algorithm test, not a clinical model.

## Mean budget-matched test CE (lower better)
| Dataset/depth | NMA | Deterministic | Scalar Bia adaptation | BP SGD | BP AdamW |
|---|---:|---:|---:|---:|---:|
| Digits 4 | .15017 | .14229 | 2.17926 | .10995 | .09986 |
| Digits 8 | .19026 | .16848 | 2.15339 | .11453 | .12412 |
| Synthetic 4 | .64770 | .61239 | 1.26616 | .44468 | .37972 |
| Synthetic 8 | .59659 | .55490 | 1.31680 | .43749 | .44478 |
| Tabular 4 | .13243 | .12147 | .27022 | .13245 | .14450 |
| Tabular 8 | .13897 | .18393 | .26227 | .11801 | .14497 |

Nominal NMA improves mean CE over scalar Bia adaptation in all six cases. This control is an adapted historical global-feedback algorithm, not a faithful reproduction or tuned reference. Deterministic NMA improves mean CE relative to stochastic in five of six groups, but is worse for tabular depth8. No universal preference justified. NMA remains behind best BP comparator on five of six groups, and deterministic control achieves lowest mean CE in tabular 4 only; 3 seeds, small tasks, fixed rates. Tabular nominal NMA ~tied with SGD at depth4 and higher loss at depth8. No competitiveness claim. The synthetic task reveals larger learning gaps. Current use: benchmark-ready reference, not production-ready optimizer. No MNIST, GPU, RNN, Transformer, Noise tests. Next BENCH-02: MNIST/Fashion-MNIST with validation-only matched tuning budgets; add feedback alignment, direct feedback alignment and forward-gradient controls, 5+ seeds, width/depth scaling, runtime and memory. BP remains a reference, not a replacement target. No new mechanism sweep before benchmark evidence.