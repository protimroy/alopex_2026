# BENCH-03A — CIFAR-10 short-horizon MLP benchmark

Decision: retain frozen RC1 stochastic and deterministic controls, no mechanism promotion. NMA generalizes to CIFAR-10 MLP training and approaches BP per update, but is weaker at matched CPU time. No CNN, Noise adaptation, or BP integration.

Protocol: official CIFAR-10 archive MD5 c58f30108f718f92721af3b95e74349a; six 10k batches verified. 45k train / 5k stratified validation / official 10k test; train-only channel normalization. Width 128, final 64, depths 4/8, tanh, batch64, 400 steps, 3 paired eval seeds 410100–410102. 6 pilots, 56 validation-only trials (4 rates per method, 1 disjoint tuning seed), 84 test runs. CPU budgets 2.77/3.18s. Single-thread BLAS per worker, three concurrent workers, process CPU time. All 146 runs finite, zero solver failures, matched initial hashes, no duplicate test keys. Max test budget overshoot .2123%, tuning .2579%. Learner SHA256 a8abb493f217902da3dc6ee8e7607719e7a20db4ef92db72288e0e86e07c8ef1 matches RC1. Selected rates 4L/8L: NMA .25/.5, deterministic .25/.25, FA .05/.15, DFA .015/.05, FG .0001/.0001, SGD .05/.15, AdamW .0003/.0003. NMA rates are amplitude multipliers; baseline rates absolute. NMA scale declines to 25%, baseline LR constant.

| Method | 4L step CE | 4L time CE | 4L step acc % | 4L time acc % | 8L step CE | 8L time CE | 8L step acc % | 8L time acc % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NMA | 1.72790 | 1.71835 | 39.79 | 39.94 | 1.75020 | 1.75122 | 38.64 | 38.13 |
| NMA deterministic | 1.72727 | 1.70885 | 39.82 | 40.62 | 1.73475 | 1.71978 | 39.43 | 40.15 |
| FA | 1.81295 | 1.70718 | 36.24 | 40.77 | 1.84729 | 1.74241 | 34.54 | 38.72 |
| DFA | 1.88211 | 1.69853 | 33.22 | 41.44 | 1.81672 | 1.71964 | 35.88 | 41.02 |
| Global FG | 2.28480 | 2.24609 | 13.49 | 15.64 | 2.29412 | 2.27474 | 12.31 | 14.25 |
| BP SGD | 1.73770 | 1.64334 | 39.70 | 43.17 | 1.76594 | 1.65398 | 38.10 | 42.36 |
| BP AdamW | 1.73658 | 1.66609 | 39.60 | 42.41 | 1.74118 | 1.68986 | 39.45 | 41.76 |

NMA equal-step CE wins vs SGD 5/6, AdamW 4/6, FA/DFA 6/6 each; matched time wins vs SGD/AdamW/DFA 0/6 each. Deterministic wins vs NMA 5/6 steps, 6/6 time; depth8 amplitudes differ, so not clean stochasticity ablation. NMA time ratio vs SGD 3.03x/2.83x; matched-time CE excess 4.56%/5.88% (deterministic 3.99%/3.98%). Time-budget mean steps NMA 471/430, SGD 1427/1244, DFA 1466/1248. Relative CE gap is small at this high-loss early stage, not proof of general parity.

Limits: 400 steps, 25,600 example presentations (<1 epoch equivalent), no augmentation, one tuning seed, 3 evaluation seeds, limited rate grids with boundary selections, CPU only and concurrent cache pressure, fixed baseline LR vs NMA decay. FG is single global random direction, not representative of all forward gradients. Width256 and CNN deferred. Recommend longer-horizon CIFAR MLP, width scaling and stronger validation tuning before convolutional adaptation. Keep both RC1 variants and DFA. Local ZIP contains raw runs, code, metadata and protocol; GitHub record is summary only.