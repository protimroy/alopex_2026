# BENCH-03B-S1 — sustained four-layer CIFAR-10

Decision: retain frozen NMA RC1, both variants. Sustained learning confirmed; conditional equal-time loss advantage against inherited constant-rate SGD/DFA, not a general superiority claim. No new mechanism. NMNC reproduction campaign deferred. Width/depth scaling remains open.

## Protocol and verification
Same official CIFAR-10 split and channel normalization as 03A (45k train/5k validation/10k test); 3072–128–128–128–64–10 tanh MLP; batch64, 4000 steps (256k presentations, 5.69 epoch equivalents), 25.72 process-CPU-second budget set from prior independent validation-only pilot. Fresh paired seeds 420100–420102. Rates inherited from 03A: NMA .25, NMA-det .25, DFA .015, SGD .05. NMA amplitude decays to 25%, baseline rates constant. No long-horizon retuning. SHA256 frozen learner verified a8abb493f217902da3dc6ee8e7607719e7a20db4ef92db72288e0e86e07c8ef1. 24/24 finite, no duplicate keys, 0 solver failures, 1 identical initialization hash per seed across arms/modes, max budget overshoot 0.0169%. Initial seed fixed-step block interrupted at 3 completed rows; resumed missing NMA alone, so timing concurrency not identical in this block. Single-thread per worker; up to four workers. Time excludes setup/evaluation, includes training calibration. Prior official test set used in earlier stages; no new selection from test here.

| Arm | Step test CE | Step accuracy % | Budget test CE | Budget accuracy % | Mean budget updates | Mean 4000-step CPU seconds |
|---|---:|---:|---:|---:|---:|---:|
| NMA | 1.608118 | 44.6333 | 1.607108 | 44.7967 | 4012 | 22.5078 |
| NMA-det | 1.606527 | 44.8233 | 1.598476 | 45.4833 | 5276.3 | 19.7506 |
| DFA | 1.633691 | 44.0533 | 1.716600 | 44.8700 | 11555.3 | 9.8121 |
| SGD | 1.577670 | 45.8400 | 1.723749 | 46.2333 | 11063.3 | 9.8153 |

NMA loses SGD equal-step CE 3/3, beats DFA 3/3. Both NMA variants beat both references on budget CE 3/3 each; SGD retains highest mean accuracy and beats NMA variants in accuracy on each paired time seed. SGD/DFA CE worsens with additional updates under constant LR; validation CE also worsens. This may reflect calibration, overfitting or schedule effects; cannot distinguish these without additional evidence. NMA 2.29x and deterministic 2.01x SGD time per 4000 steps, approximate because interrupted first block and concurrent CPU cache pressure. Equal-step NMA accuracy 1.21pp below SGD. NMA budget CE 6.77% lower than SGD, but accuracy 1.44pp lower. No claim of efficiency superiority because training schedule differs and rates were selected for short horizon. Three seeds only; no AdamW, NMNC, depth8, width256, CNN, or GPU. Next controlled reference comparison with decay and long-horizon validation selection (no test-driven selection), followed by width/depth scaling. Keep research independent and avoid a new mechanism sweep.

## Paired endpoint interpretation

The [24 recorded rows](BENCH03B_S1_results.csv) give mean SGD validation CE 1.592156 to 1.742987 across the two modes. SGD test accuracy rises from 45.84% to 46.23% while CE worsens. The change in the NMA minus SGD test CE contrast is approximately −0.1471. SGD contributes +0.1461 in loss, NMA changes by −0.0010. These are separate budget runs. The reversal largely reflects reference deterioration. Overfitting, overconfidence and rate mismatch remain competing explanations without training trajectories, calibration and matched schedule controls.
