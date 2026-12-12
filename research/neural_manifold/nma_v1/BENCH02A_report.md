# BENCH-02A — Original MNIST short-horizon benchmark

Decision: retain RC1 stochastic and deterministic variants; no mechanism promotion. NMA is competitive at equal updates on MNIST, but DFA and BP are stronger on matched CPU time. No backprop integration or Noise adaptation.

## Protocol
Official 60k train/10k test IDX archive supplied by user; verified headers, lengths, dimensions and labels. Stratified fixed 51k train/9k validation, pixel /255. 4/8 tanh hidden layers width 64 except final 32, batch 64, 600 steps. Three independent nominal NMA timing pilots per depth; CPU budgets .67/.97 s. One disjoint tuning seed, three candidate rates per method, matched CPU time, validation CE only. Three fresh paired evaluation seeds 390100–390102, 7 arms, two modes. 6 pilots, 42 tuning, 84 evaluation runs; all 84 finite, zero solver failures, max overshoot .182%, identical initial weight hashes per depth/seed. Frozen learner byte-identical to RC1 archive. Interrupted final seed resumed for five missing runs without duplicates.

## Mean test results
| Method | 4L step CE | 4L time CE | 4L step acc % | 4L time acc % | 8L step CE | 8L time CE | 8L step acc % | 8L time acc % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NMA | .22816 | .22361 | 93.36 | 93.38 | .26916 | .25517 | 92.18 | 92.80 |
| NMA deterministic | .23274 | .20306 | 93.16 | 94.10 | .27920 | .25487 | 91.80 | 92.66 |
| FA | .28797 | .19686 | 91.16 | 94.07 | .38237 | .28710 | 88.58 | 91.44 |
| DFA | .23228 | .15794 | 93.26 | 95.34 | .27679 | .18289 | 92.09 | 94.89 |
| Global one-direction FG | 1.95220 | 1.74673 | 45.28 | 56.46 | 1.96150 | 1.68983 | 43.68 | 48.37 |
| BP SGD | .24444 | .15072 | 92.58 | 95.39 | .24838 | .17139 | 92.55 | 94.96 |
| BP AdamW | .22720 | .17076 | 93.40 | 94.78 | .25958 | .18938 | 92.39 | 94.53 |

NMA equal-step CE wins vs FA 6/6, DFA 4/6, SGD 2/6, AdamW 3/6; matched time vs FA 4/6, DFA and both BP references 0/6. NMA runtime 2.78x/3.02x SGD at equal steps; time-budget updates 630/595 vs SGD 1665/1834 and DFA 1773/1960. NMA 2x movement selected at both depths, deterministic 2x/1x; FA/DFA .45, FG .001, SGD .15, AdamW .001. Stochastic beats deterministic CE in 6/6 equal-step pairs, but selected amplitudes differ at depth8, so not a clean stochasticity ablation. No universal default change.

## Limits and next
Short horizon (~38,400 example presentations, <1 epoch equivalent), single validation split and tuning seed, three evaluation seeds, search boundaries, CPU only. Global FG is only one directional estimator. Timing includes minibatch selection, calibration and updates, excludes initialization/evaluation. No scalar Bia run in this stage. Fashion-MNIST deferred, no archive supplied. Next proposed: longer-horizon MNIST with shared tuning budgets and more seeds; then Fashion-MNIST. DFA is central comparator. Local reproducibility ZIP contains source, full results, tuning, metadata and protocol; this GitHub record is a summary, not raw data.