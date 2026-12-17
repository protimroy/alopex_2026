# MECH-37 — fixed hidden movement calibration

**Decision: REJECT half-movement promotion. Retain nominal MECH31/33 stochastic reference.** MECH36's one-step monitor counterfactual does not transfer to sustained learning. No automatic amplitude sweep or objective-consequence controller; no BP integration or Noise adaptation.

## Frozen protocol and execution
144 completed training runs + six independent-seed timing pilots (379990–379992 at each depth); six fresh paired seeds 370000–370005, 4/8 hidden layers, Digits stratified 80/20 plus unused 256-example monitor, 64 batch, 64-width hidden layers except final32. Same initializations and minibatch streams. Frozen rank50 hybrid, initial512/reuse64_200, gamma=.50, POSV/buffers, Bia normalization, head SGD .15. Only hidden amplitude and stochastic/deterministic transformation vary among candidates. BP SGD .15 and AdamW .001, .9/.999, wd .01 are fixed historical references, not tuned frontier. Fixed400 and direct CPU budgets .24/.45s based on pilot median; single-thread BLAS explicitly verified by threadpoolctl. Decay follows step fraction in fixed mode and budget fraction in budget mode. BP constant rates as historical protocol. Evaluation and setup outside timed training; calibration and basis transport inside. 4,134 curve records, zero solver failures, maximum budget overshoot 0.7004%, no cap reached. No checkpoint selection. Candidate never uses exact hidden backprop; BP controls do.

## Mean final CE
| Arm | 4L 400 | 4L budget | 8L 400 | 8L budget |
|---|---:|---:|---:|---:|
| Nominal stochastic | .143303 | .140561 | .156816 | .153424 |
| Half stochastic | .172385 | .171763 | .194234 | .196134 |
| Norm-matched deterministic | .140364 | .138020 | .154966 | .139630 |
| Half norm-matched deterministic | .163730 | .148405 | .185665 | .174521 |
| BP SGD | .122227 | .095661 | .115722 | .102778 |
| BP AdamW | .126109 | .101594 | .127452 | .113776 |

Half stochastic vs nominal CE delta, paired-seed descriptive percentile bootstrap 95% intervals (10k resamples; n=6): 4L steps +.029082 [.024839,.033028]; budget +.031203 [.020871,.039898]; 8L steps +.037418 [.023959,.051093]; budget +.042709 [.032661,.052666]. 0/6 paired wins in all four cells. Relative deterioration 20.29/22.20% at 4L and 23.86/27.84% at 8L. Quality gate fails; execution gate passes. Half deterministic also inferior to nominal stochastic in mean CE in all four cells; evidence is not simply stochastic noise. Norm-matched deterministic budget gain 1.81%/8.99%, 5/6 at both depths, but descriptive paired intervals include zero (4L [-.016327,.016033], 8L [-.026653,.001587]); not a newly promoted mechanism. This control was previously investigated and is not independent proof of stochastic harm or benefit.

## Direct budget gap
Mean reference versus BP SGD fixed400 CPU: .229692/.067563s (4L), .430732/.121004s (8L). Budget updates reference 434.67/425.33 versus SGD 1399.33/1489; AdamW 948.83/997. Budget test CE reference about 47%/49% higher than SGD; accuracy 95.46/95.23% vs SGD 97.13/96.90%. Unlike capped MECH31, this direct comparison permits faster methods to use their full budgets. This is strong evidence of a systems and learning-efficiency gap on these tasks, not a general lower bound.

## Interpretation
MECH36 measured immediate held-out monitor improvement for modified movements at identical states. End-to-end movement reduction changes trajectories, feature evolution, and credit statistics. One-step counterfactual preference is not sufficient to calibrate a learning schedule. A smaller movement early may impede acquisition, but this experiment does not causally identify when or why. Do not infer that exploration is necessary from a larger amplitude performing better: half deterministic also loses. No new historical feedback mechanism is justified by these data. Next recommendation is a bounded competitive bottleneck audit (theory and profiling first), not another speculative Bia controller or amplitude sweep: distinguish cost of estimating compact maps every step from useful credit delivery and stochastic actuation; compare actual implementation against same-hardware BP and compute scaling. Keep original credit architecture fixed unless a concrete bottleneck justifies a targeted revision. No claim of parity or new mechanism.

## Limitations
Small Digits MLPs, only six paired seeds, short CPU budgets with schedule fraction tied to time in budget mode, no independent dataset, no GPU, fixed rather than tuned BP references. Timing jitter can alter the number of updates, hence trajectories. The monitor split reduces training examples compared to MECH31; compare only within MECH37. Same seeds across depths/modes are not independent cohorts. No claim that every possible movement schedule is inferior. The source retains unreachable legacy diagnostic branches inherited from MECH33; only listed arms executed.