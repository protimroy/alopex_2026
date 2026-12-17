# MECH-33 — matched-computation confirmation of mean-direction correction

Decision: REJECT promotion of MECH32 corrected stochastic actuator under matched computation. Retain MECH31 stochastic reference. Corrected deterministic mean is a useful nonstochastic comparator, not a resolution of historical Bia. No further automatic actuator sweep.

## Protocol and deviation
96 fresh-seed runs (330000–330005, depth4/8, four arms, fixed 400 steps or direct CPU budget, same Digits dataset and MECH31 rank50 learner). No tuning. CPU-budget mode uses a time-fraction hidden LR schedule and may exceed 400 steps; head LR fixed. Independent reference pilot 339999 establishes per-depth budgets. Training-only process CPU time includes calibration/refresh and excludes test evaluation, setup and imports. Initial cohort used five NumPy BLAS threads despite environment settings, discovered by CPU/wall discrepancy and threadpoolctl. Retain initial cohort as exploratory, rerun all 96 with verified explicit one-thread limit and recalibrated pilot budgets. Total 192 confirmation runs plus four pilots; same seeds across timing configurations, not independent replications. All 48 fixed-step parameter hashes agree across threading conditions. Zero solver failures; maximum budget overshoot 1.283% single-thread (1.109% initial). No external dataset, hardware or generalized historical Bia claims.

## Primary verified single-thread cohort
Budgets .23/.49 CPU seconds at depths4/8. Mean values:

| Arm | 4L fixed CE | 8L fixed CE | 4L budget CE | 8L budget CE | 4L budget steps | 8L budget steps |
|---|---:|---:|---:|---:|---:|---:|
| reference | .141840 | .174011 | .140469 | .160973 | 411.83 | 451.33 |
| corrected | .134482 | .157494 | .153895 | .172360 | 318.67 | 359.50 |
| corrected_mean | .134537 | .156182 | .133327 | .143428 | 419.00 | 504.33 |
| normmean | .137780 | .168097 | .125458 | .159572 | 456.17 | 513.50 |

Corrected stochastic equal-step CE gain 5.19/9.49%, paired wins 6/6 and5/6; fixed-step CPU ratio 1.2379/1.2592. Budget CE degradation 9.56/7.07%, paired wins 0/6 and3/6; fails primary depth8 >=5% improvement and >=5/6 wins, fails depth4 <=.005 absolute degradation. Corrected mean budget improvement 5.08/10.90%, wins4/6 and5/6 versus reference; wins12/12 vs corrected stochastic. Fixed-step CPU ratio .8782/.9017 versus reference. Normmean budget gain10.69/.87%, wins6/6 and4/6. No claim corrected mean dominates all controls or stochasticity has no value in general.

## Exploratory initial five-thread cohort
Budgets1.08/2.14 CPU seconds. Budget CE reference .136490/.163443, corrected .137893/.169088, corrected_mean .119900/.137841, normmean .124399/.158991. Corrected stochastic fails both settings; mean correction wins6/6 per depth in initial cohort. Differences between cohorts demonstrate timing/horizon sensitivity. No pooling. Fixed-step values identical (parameter hashes).

## Interpretation
MECH32 identifies useful mean direction correction, but the specific variance-preserving signed sampler is not compute-efficient. The deterministic corrected direction is scaled gradient-like movement, not historical Bia. No evidence that stochastic signed movement adds independent value in this task. Preserve manifold and feedback architecture. Do not automatically replace stochastic reference with deterministic method under the same name; distinguish a correlative manifold learner from Bia-inspired variant. No BP comparison in this cohort. Timing includes active CPU training only, not full application runtime; short runs and clock variability, small MLPs, repeated Digits dataset, time-dependent LR schedule differ from equal-step mode. The same data exposure is not enforced in direct budget mode by design.