# MECH29/30 — final actuator and dynamics selection

**MECH29: numerical gate PASS, full timing promotion gate FAIL.** Keep MECH27 reference; fused Numba path is optional, not default. Close CPU implementation optimization for this prototype.
**MECH30: neither stochastic candidate passes.** Freeze current magnitude-aware, current-credit Bia-inspired actuator. Preserve deterministic mean and norm-matched mean controls for integrated comparison. No claim of independent stochastic advantage or faithful historical Bia. No additional mechanism sweep.

## MECH29
24 runs, six paired seeds 290000–290005, depths 4/8, rank50, 400 steps, batch64, seed-specific stratified Digits split, MECH26/27 fixed. Compiled no-fastmath loop fuses probability, amplitude and sign with original NumPy reductions and float64 RNG draws. First warmup invocation 0.373s, subsequent invocations 0.185/0.150s; excluded from resident timing. All 12 final weight hashes match, sampled move errors and sign mismatches zero, zero solver failures. Mean CE .131494/.184460 identical; capture .847689/.795127, projected weight-credit alignment .934154/.884830 identical. Original vs fused sampling seconds .099815/.077452 (22.40% savings), .188394/.147283 (21.82%). Whole-loop seconds .270999/.251259 (7.28%), .515079/.470431 (8.67%). Faster 6/6 each depth, but misses predeclared >=10% total savings at both depths; retain reference. Timing is CPU-only, diagnostic checks excluded from whole-loop and sampling timing (MECH29 actuation category includes audit overhead, so use sampling and total only).

## MECH30
60 runs, six paired seeds 300000–300005, depths 4/8, rank50, 400 steps, batch64, same seed-specific split protocol; MECH27 reference fixed. Arms: reference magnitude-aware Bernoulli, conditional mean, norm-matched mean, mean+half centered Bernoulli residual, historical compact coordinate-work surrogate. All same current estimated credit, scale schedule and underlying random stream; history replaces probability credit by abs(previous compact move) times average previous/current estimated compact weight credit. Replay same current batch at prior weights using current frozen U/F; reset history at init and basis refresh. 398 replays per history run; actual loss delta is not used, no exact credit in training, no paper-faithful historical claim. Deterministic diagnostic arms still generate original random draws to preserve matched instrumentation; not optimized deterministic runtime baselines. No solver failures.

| Arm | CE 4L | CE 8L | Seconds 4L | Seconds 8L | Paired wins vs reference 4L/8L |
|---|---:|---:|---:|---:|---:|
| reference | .153758 | .171332 | .302624 | .516222 | — |
| half | .153570 | .171328 | .324920 | .564924 | 3/6, 3/6 |
| mean | .153761 | .171107 | .288124 | .550948 | 3/6, 2/6 |
| normmean | .149490 | .168983 | .316942 | .552182 | 6/6, 4/6 |
| history | .173004 | .201914 | .407701 | .670231 | 0/6, 0/6 |

Half-noise gives 0.12%/0.002% mean improvement, not >=5%; history worsens CE 12.52%/17.85% and time 34.72%/29.84%. Norm-matched deterministic gives 2.78%/1.37% improvement, not a convincing general advantage; it is a control, not promoted Bia. Conditional mean nearly identical. No independent stochastic benefit established. Retain reference for identity and simplicity, not because it beats deterministic controls. This confirms no need to invent another history or noise mechanism for the current prototype; it does not rule out other tasks, stochastic effects, historical formulations, or tuning regimes.

## Frozen prototype and next gate
MECH26 reuse64_200 (512 init; earlier-layer PCA, last credit-aware), rank50 preactivation manifolds, MECH25 gamma=.50 compact vector regression, MECH27 POSV+feedback buffers, existing magnitude-aware Bernoulli actuation, local batch outer product and lifting, analytic output SGD. No dedicated probes. MECH29 optional path. Next: integrated matched-budget comparison against historical classical and activation-space ALOPEX, plus deterministic matched manifold and backprop controls; distinguish historical Bia reproduction from current-credit Bia-inspired prototype. No integrated benchmark executed in these tests. Same Digits dataset, fixed schedules, short 400-step horizon and single-threaded CPU; no general superiority or accelerator claim. Raw results and source scripts preserved locally.