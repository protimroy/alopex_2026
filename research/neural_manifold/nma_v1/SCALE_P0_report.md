# BENCH-03B-S2 / SCALE-P0 — schedule control and credit-dimensionality pilot

Decision: pilot rank-cap feasibility gate PASS at widths 128 and 256. Retain frozen RC1; do not promote the cap yet. No causal claim of schedule-independent superiority or universal credit scaling law. No BP integration or Noise adaptation.

## Protocol / checks
Same official CIFAR-10 split (45k train/5k validation/10k official test), training-only channel normalization. All new results validation-only; official test not evaluated. Frozen learner SHA256 a8abb493f217902da3dc6ee8e7607719e7a20db4ef92db72288e0e86e07c8ef1. Four hidden layers, final width half, tanh, batch64. Single-thread BLAS, up to four concurrent workers, process CPU times. Schedule: one fresh paired seed 430100, 25.72 CPU seconds, inherited NMA .25 amplitude / SGD .05 / DFA .015; constant versus linear decay to 25% for both baseline rates, original NMA hidden amplitude decay and constant head LR. Scaling: two fresh seeds 430200/430201, width64/128/256, 800 steps, NMA .25 amplitude, cap min(32, half rank), with and without per-layer amplitude compensation sqrt(k_reference/k_cap). Compensation matches nominal full-weight movement Frobenius norm ignoring numerical epsilon, not trajectory or update direction. SGD .05 decayed as separate reference. Rank32 at width64 is identical to reference and omitted. Rank state sizing modified by subclass, original learner unchanged. Exact gradient diagnostics on eight fixed independent validation minibatches of 64 at 0 and 800, excluded from training updates and timing. Pooled sum of G^T G across batches, retrospective oracle top-k, not a learned basis. 25/25 training runs completed, zero solver failures, all finite, identical initial hashes within width/seed, no duplicate keys; 112 layer diagnostic rows.

## Schedule-controlled pilot (one seed)
| Arm | Updates | Val CE | Accuracy % |
|---|---:|---:|---:|
| NMA decay | 3444 | 1.626554 | 44.76 |
| DFA constant | 9759 | 1.676190 | 46.04 |
| DFA decay | 9693 | 1.638762 | 46.68 |
| SGD constant | 9250 | 1.669519 | 46.90 |
| SGD decay | 13241 | 1.904295 | 45.90 |
NMA retains lower validation CE than both constant and decayed references, but lower accuracy. One seed, inherited short-horizon rates, decay applied to all baseline weights vs hidden only for NMA, decayed SGD ran alone after first four concurrent jobs, so compute/cache pressure and update counts differ. Does not isolate causal effect of decay or establish superiority. Need schedule/regularization tuning on validation with fresh seeds and consistent concurrency.

## Scaling means (800 updates, two seeds)
| Width | Arm | Val CE | Accuracy % | CPU s |
|---:|---|---:|---:|---:|
| 64 | NMA half | 1.721717 | 40.51 | 2.977942 |
| 64 | SGD decay | 1.693104 | 41.56 | 1.008138 |
| 128 | NMA half | 1.694382 | 41.73 | 5.219205 |
| 128 | cap32 | 1.719756 | 40.21 | 3.301024 |
| 128 | cap32 compensated | 1.712063 | 40.90 | 3.053319 |
| 128 | SGD decay | 1.665560 | 42.53 | 1.921266 |
| 256 | NMA half | 1.689299 | 41.98 | 13.721282 |
| 256 | cap32 | 1.712179 | 40.68 | 5.519321 |
| 256 | cap32 compensated | 1.706182 | 41.11 | 5.360152 |
| 256 | SGD decay | 1.647924 | 43.37 | 4.761779 |
Compensated cap vs half-rank CE delta .017681/.016883 at 128/256, all 4 pairs within +.06; predefined mean +.03 and individual +.06 gate PASS. Uncompensated cap also within .03 mean, but worse than compensated in all four pairs. At width256 compensated CPU -60.9%, 2.56x speedup vs half-rank, 1.13x SGD time; CE +1.0% vs half-rank, +3.54% vs SGD, accuracy -.87pp vs half and -2.26pp vs SGD. These are equal-step, not equal-time results. Timing approximate due to differing worker concurrency/cache pressure. 800 steps (51,200 presentations, 1.14 epoch-equivalents), no per-width tuning; cannot claim sustained learning or speed parity.

## Credit spectrum diagnostics
Mean oracle k90 across two seeds at step800, half-rank NMA trajectories:
| Width | L1 | L2 | L3 | L4 (half width) |
|---:|---:|---:|---:|---:|
| 64 | 28.5 | 16 | 9 | 8 |
| 128 | 46.5 | 20 | 9.5 | 9 |
| 256 | 64.5 | 22.5 | 9 | 8 |
The first layer grows more than later layers; k90 is not globally fixed. Width256 compensated cap across four layers: actual retained gradient energy ~39.24%, retrospective oracle at same k ~92.26%; first layer actual 25.24% vs oracle 82.01%, last actual 70.93% vs oracle 98.51%. Thus credit subspace identification, not just intrinsic rank, is a major bottleneck; 92% is a mean across layers, not a guarantee for each. k90 measured on limited batches, ten-class tanh MLPs, two seeds, width range 64–256. No claim of asymptotic exponent or causal role of credit spectrum; output dimension and batch sampling can affect rank. Exact gradients are diagnostic only, not part of NMA training. No credit reconstruction-fidelity measure in this pilot.

## Next
Confirm with 4000-step paired multi-seed width128/256, direct CPU budgets and fixed concurrency, validation tuning for each method; add width512 only after confirmation. Test layer-specific allocation (larger early-layer rank, smaller later layers) as a controlled geometry comparison, with fixed total rank/energy/cost and rank-matched random/PCA references. Investigate why current activity basis captures much less than oracle; do not redesign feedback prematurely. Keep RC1 unchanged pending confirmation. Full source and results packaged locally; commit protocol and report to research branch.