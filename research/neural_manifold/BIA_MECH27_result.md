# MECH-27 — Computational overhead: equivalent compact-feedback systems changes

**Decision: PROMOTE posv_buffer for the bounded MECH26 rank50 prototype.** Both candidates meet all predeclared gates; primary posv_buffer wins. Do not change manifold geometry, feedback rate, credit estimator or Bia dynamics. This is a CPU implementation improvement, not an algorithmic FLOP or competitiveness claim.

## Design
36 runs (6 paired seeds 270000–270005, 4/8 hidden layers, rank50, 400 steps, batch64, seed-specific stratified Digits 80/20 splits). MECH26 reuse64_200 (512 initial examples; reused minibatch refresh at step200), gamma=.50, existing current-credit magnitude-aware Bia-inspired actuator, output SGD, basis transport, schedules fixed. Randomized arm order per seed/depth, sequential single-thread NumPy CPU. Arms: original generic LU; LAPACK single-precision POSV with LU fallback on nonzero info; POSV plus reusable augmented activation buffers and in-place equivalent EMA updates. Per-stage timers common across arms; exact diagnostic oracles/evaluation excluded. Protocol created before runs. No BP timing arm executed. 180 curve rows, 5184 layer diagnostics.

## Mean outcomes
| Depth | Arm | CE | Accuracy | Loop seconds | Feedback seconds | Capture | Credit cosine |
|---|---|---:|---:|---:|---:|---:|---:|
|4|LU|.143095|.960185|.324158|.144890|.849452|.937306|
|4|POSV|.143056|.959722|.297549|.116600|.849477|.937370|
|4|POSV+buffers|.143056|.959722|.281356|.104760|.849477|.937370|
|8|LU|.160251|.955093|.715229|.338944|.795262|.886661|
|8|POSV|.160258|.957870|.616398|.258883|.794834|.886184|
|8|POSV+buffers|.160258|.957870|.570227|.219385|.794834|.886184|

Primary: feedback savings 27.6973%/35.2738%, loop savings 13.2038%/20.2735% at depth4/8; all 12 paired runtime comparisons favorable. Mean paired CE delta -.000039063/+.000006542; max paired CE delta +.000211/+ .001750, 6/6 within +.02 each. Capture delta +.002438/-.042857 pp; cosine delta +.006418/-.047746 pp. Secondary POSV alone loop savings 8.2086%/13.8182%, feedback 19.5255%/23.6208%; both POSV variants same final CE per seed. Required >=15% feedback, >=5% whole-loop savings, mean CE delta <=.01, >=5/6 within .02, credit cosine loss <=1pp, capture loss <=3pp. All pass.

Fixed-state audit on diagnostic steps compares POSV to LU on identical G,C within each candidate trajectory: maximum relative F error .000051/.000156; maximum recursive credit q error .000068/.000187; max relative full ridge residual 1.91e-7/2.18e-7 at depths4/8. Zero POSV failures in timed runs (all 24 candidate runs). Both numerical gates <=.01. Mathematically same SPD system in exact arithmetic; finite-precision symmetry and roundoff differ, no bitwise parity to LU claimed. The candidate uses upper triangle; actual solve residual tested against full matrix. EMA rescaling is equivalent at fixed rate and batch size; no new estimator statistics. Buffers add sum B*(k+1)*4 bytes (29,696 / 63,488 bytes at depth4/8; check dims: depth4 3*33+17=116, depth8 7*33+17=248); transient memory trade-off, not a claim of reduced peak memory. Baseline allocation and candidate buffers were initialized outside loop for common instrumentation.

## Profiling
| Eight-layer stage | LU seconds | POSV+buffers seconds |
|---|---:|---:|
| Forward | .083357 | .076103 |
| Moment construction | .127626 | .083238 |
| Solve | .131579 | .069926 |
| Recursive credit | .078408 | .065130 |
| Synaptic reconstruction and Bia actuation | .271212 | .251929 |
| Parameter commit | .007125 | .006251 |
| Manifold maintenance | .013270 | .015348 |
| Total | .715229 | .570227 |
Feedback timer includes moments, solve, recursion and minor orchestration. Baseline feedback ~47.39% of loop; after optimization ~38.47%. Reconstruction/actuation now ~44.18%, largest remaining measured category. Next profile this category separately before changing any mechanism. No additional basis sweep or feedback-rate changes.

## Limitations
Small Digits MLPs, fresh splits of same dataset, no independent dataset, short training. CPU timings noisy, e.g. depth8 seed270004 LU ~1.038s vs other LU runs .543–.756s; aggregate mean gains sensitive to scheduling, but all 12 paired candidate times lower. Per-stage timer overhead common but not zero; diagnostic CPU work outside timers may affect caches. No GPU or larger-width results. No actual peak-memory measurements or BP comparison. Actuator remains current-credit Bia-inspired, not paper-faithful historical ALOPEX-B. Code and CSV outputs retained; source imports `mnist00.sm` from earlier local reference. Promotion only within current bounded prototype.