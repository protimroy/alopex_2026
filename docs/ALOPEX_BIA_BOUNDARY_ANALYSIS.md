# Boundary Conditions for ALOPEX-BIA and FastStart Zeroth-Order Optimization

## Evidence-backed project report

## Abstract

This report consolidates the ALOPEX-BIA/FastStart experiments across dense supervised
learning, convolutional networks, and a black-box recurrent-agent task. The accumulated
evidence supports a narrow but coherent conclusion: structured ALOPEX-BIA credit can
drive forward-only learning when the scalar objective is dense and sufficiently smooth,
but it is not competitive with first-order optimization on conventional differentiable
CNN training and becomes brittle when rewards are sparse, binary, discontinuous, or
misaligned with the decisive evaluation metric. FastStart's additional split-outcome,
actual-memory, uphill-acceptance, and adaptive-radius mechanisms did not establish
benefit in fixed-batch supervised regimes and never reached a valid component gate in
the recurrent-agent experiments. The work therefore defines useful boundary conditions
rather than supporting a general optimizer-superiority claim. See [audit errata](AUDIT_ERRATA_2026-12-15.md) for confounds and withdrawn causal interpretations.

## 1. Claims and status

| Claim | Status |
|---|---|
| ALOPEX-BIA can learn from dense forward-only scalar credit | Supported |
| The CNN local-credit bridge is algebraically and operationally valid | Established |
| Fixed-batch P1/F2 behavior is reproducible | Established |
| P1/F2 generalizes beyond a memorized CIFAR-10 batch | Established on the registered subset protocol |
| P1/F2 is competitive with AdamW on CIFAR-10 | Not supported |
| Longer training closes the AdamW gap | Rejected in the tested ladder |
| Split outcome improves fixed-batch supervised training | Rejected in that regime |
| Actual memory, uphill acceptance, or adaptive radius improve fixed-batch training | Not supported |
| Sparse binary T-maze returns provide usable zeroth-order credit | Rejected in the tested formulations |
| Dense expected-success credit increases nonzero contrast | Observed; historical q-SNR is not a validated SNR |
| Head-only optimization of a frozen random GRU robustly solves delayed-cue T-maze | Rejected |
| FastStart improves a validated black-box agent baseline | Not tested; no valid gate was reached |

## 2. Dense supervised starting point

The original MNIST/softmax work provided the favorable reference regime:

- a linear or shallow differentiable model;
- dense cross-entropy credit;
- direct logit perturbation;
- antithetic directions; and
- direct projection of output credit to a small parameter target.

In this setting, perturbations ordinarily change the objective, so the estimator
receives frequent nonzero credit. These results establish feasibility in a dense,
low-dimensional regime; they do not establish superiority over backpropagation.

Representative artifacts include the FastStart v3–v5 notebooks under
[`current_experimentation/`](../current_experimentation/).

## 3. CNN bridge

### 3.1 Internal validity

The CNN sequence repaired an initially weak control, verified the local estimator in
fp64, reproduced fixed-batch behavior across seeds, and isolated the stable method:

```text
BIA credit
orthogonal structured basis
stochastic proposal
sparse high-energy mask
hard relative safety cap
no preview/outcome split
```

The locked fixed-batch configuration learned reliably. The v70 generalization ladder used spatial_modes=1 (channel-DC-only), an extra AdamW forward, and unpaired arm RNG; the resulting gap is configuration-specific. This establishes a valid CNN
bridge rather than a toy algebraic result.

### 3.2 FastStart component ablations

The fixed-batch knock-in sequence found:

- stochastic proposal preserved the parent signal;
- sparse high-energy selection preserved the parent signal;
- split preview/outcome was destructive in the fixed-batch regime;
- proposed split repairs remained inferior to the no-split parent;
- small actual-memory doses were safe but did not improve the parent;
- uphill acceptance was neutral; and
- adaptive radius was operationally valid but unnecessary and did not stabilize near
  its target.

These are regime-specific negative findings. They do not prove that the components can
never help when preview and outcome episodes are genuinely independent.

### 3.3 Generalization replication

On the locked CIFAR-10 10,000-train / 5,000-validation subset protocol over 390 steps:

| Method | Final validation accuracy |
|---|---:|
| AdamW 1e-3 | 48.58% ± 1.70% |
| AdamW 3e-3 | 52.31% ± 1.19% |
| P1/F2 no-split | 39.56% ± 0.93% |

P1/F2 passed the preregistered viability requirements with a 38.18% minimum seed and
healthy proposal-preview credit. It therefore generalizes and is not merely a
fixed-batch memorizer. The 12.75-point gap and large logical-evaluation cost exclude a
competitiveness claim.

Evidence: [v69 aggregate](../current_experimentation/results_alopex_bia_cnn_bridge_v68/generalization_seed_replication/train10000_steps390_5seeds/aggregate.csv).

### 3.4 Training-length ladder

| Steps | P1/F2 | AdamW 3e-3 | Gap |
|---:|---:|---:|---:|
| 390 | 39.14% ± 0.89% | 51.95% ± 1.57% | 12.80 points |
| 780 | 40.83% ± 0.72% | 55.86% ± 1.29% | 15.03 points |
| 1170 | 42.26% ± 0.58% | 58.06% ± 1.26% | 15.79 points |

P1/F2 gained 3.12 points from 390 to 1170 steps, showing continued learning. AdamW
improved faster, so additional training widened rather than closed the gap. Simple
length scaling is not a path to competitiveness.

Evidence: [v70 aggregate](../current_experimentation/results_alopex_bia_cnn_bridge_v70/generalization_length_ladder/train10000_steps390_780_1170_5seeds/aggregate.csv).

## 4. Black-box recurrent-agent boundary

### 4.1 V1: task-observability failure

The first T-maze required a random policy to wait repeatedly before making a meaningful
choice. Every arm achieved zero success. More than 92% of perturbation steps produced
zero return contrast, neutral proposals were counted as accepted, and adaptive radius
saturated without learning. V1 provides no optimizer comparison.

### 4.2 V2: environment repaired, estimator gate failed

Auto-advance, balanced cues, and final-choice-only evaluation repaired task validity:

```text
random policy:       49.95%
oracle policy:      100.00%
constant policies:  50.00%
```

The best full-policy calibration cell reached only 20% nonzero contrast and q-SNR
0.390, below the unchanged 25% and 0.5 thresholds. Optimizer arms correctly did not
run.

### 4.3 V3: policy sensitivity established

The head-only target was near its decision boundary and reacted to perturbations. The
best deterministic binary cell achieved 23.44% nonzero contrast and q-SNR 0.420—close,
but still below threshold. In contrast, dense correct-probability diagnostics were
nonzero for 95–100% of directions with q-SNR approximately 0.76–0.86. This localized
the failure to deterministic argmax and binary measurement rather than the hidden
state, head sensitivity, or perturbation subspace.

Evidence: [v3 calibration](../black_box_agent_optimization/results/v3_estimator_sensitivity_calibration/calibration.csv).

### 4.4 Stochastic binary smoothing

Paired stochastic binary evaluation retained a strong dense diagnostic but did not
pass the binary gate. Its first implementation reused uniform streams across direction
banks and used a sigma grid too small to enter the intended probability-change band.
Those results are preserved as an implementation-limited diagnostic, not a definitive
rejection of stochastic smoothing.

Evidence: [historical v4 calibration](../black_box_agent_optimization/results/v4_stochastic_binary_smoothing_calibration/calibration.csv).

### 4.5 Decisive dense head optimizer gate

The final timeboxed experiment optimized dense expected success and evaluated
deterministic binary success across three seeds:

| Arm | Dense return | Final binary success | Minimum seed |
|---|---:|---:|---:|
| ARS | 0.500 → 0.503 | 66.0% ± 17.3% | 50.0% |
| SPSA | 0.500 → 0.501 | 50.0% ± 0.0% | 50.0% |
| Minimal BIA | 0.500 → 0.507 | 70.7% ± 20.4% | 50.2% |

Dense contrast was frequent (the reported q-SNR is not calibrated estimator SNR): nearly
every direction produced nonzero credit, all checkpointed dense curves increased, and
there was no late dense collapse. Minimal BIA produced the largest dense gain.

Nevertheless, no arm met the registered requirement of at least 80% mean deterministic
success with no seed below 70%. All three frozen seeds were linearly separable to over 99% deterministic peak accuracy across the tested arms (11: 99.80%; 23: 99.61%; 37: 99.32%). The failed final gate is not evidence of representational incapacity. At small margins, balanced expected probability is first-order insensitive to a common logit offset; the observed dense/argmax divergence is consistent with offset drift, but causality requires a controlled intervention. SPSA received 25,600 training episodes versus 204,800 for ARS/BIA. The historical q-SNR statistic is not calibrated estimator SNR. Post-hoc best-checkpoint selection does not rescue the
registered final-result gate.

Evidence: [dense-gate aggregate](../black_box_agent_optimization/results/v4_dense_head_optimizer_gate/aggregate.csv) and [per-seed summary](../black_box_agent_optimization/results/v4_dense_head_optimizer_gate/summary.csv).

## 5. Mechanistic synthesis

### 5.1 Scalar credit quality is the dominant variable

Across domains, estimator behavior tracks the density and smoothness of the scalar
objective:

```text
dense cross-entropy                  -> regular credit and learning
dense expected action success       -> regular credit and learning
deterministic sparse binary success -> zero/quantized credit
fixed-batch held-out acceptance     -> destructive acceptance mismatch
```

This is a general zeroth-order constraint, not merely an implementation detail.

### 5.2 Effective dimension and representation quality matter

Low-dimensional head optimization makes credit observable, but it cannot compensate
for a frozen body that fails to encode the task consistently. Full-policy perturbation
raises variance; head-only perturbation inherits representation limitations when those actually exist. The v4 results do not establish such a limitation. A credible
scaling path therefore requires trained bases, low-rank adapters, structured layerwise
targets, or tasks whose small policies are directly optimizable.

### 5.3 FastStart remains empirically unvalidated where it is most motivated

The additional mechanisms are intended for noisy, independent black-box outcomes.
Fixed-batch supervised experiments were not favorable to split outcomes, and the
agent sequence never produced a robust parent optimizer gate. It would be incorrect
to claim either success or universal failure for FastStart in continuous noisy control.

## 6. Defensible conclusion

The project supports the following claim:

> ALOPEX-BIA is a viable structured zeroth-order learning mechanism when forward-only
> scalar credit is dense and informative. It transfers from simple supervised models
> to a CNN and to a recurrent-agent dense surrogate, but it remains less effective
> than first-order optimization on standard differentiable CNN training and is brittle
> under sparse, binary, discontinuous rewards. FastStart's additional components did
> not improve the tested fixed-batch supervised regimes and have not yet been validated
> behind a robust noisy black-box optimizer gate.

The project does **not** support these claims:

- ALOPEX-BIA replaces AdamW on differentiable supervised learning.
- FastStart is generally superior to ARS, ES, SPSA, or plain BIA.
- Sparse binary agent rewards are a demonstrated strength.
- The delayed-cue T-maze was robustly solved.
- Best-checkpoint results override preregistered final criteria.

## 7. Decision and closure

The T-maze line is closed. No further T-maze calibration, representation repair, or
FastStart ablation is authorized under the existing program.

Two future paths remain legitimate, but neither is started by this report:

1. A strictly timeboxed Pendulum continuous-control pilot using random policy, ARS,
   ES, SPSA, and minimal BIA, with no FastStart until the parent passes.
2. Expansion of this report into a full boundary-conditions paper with figures,
   statistical tests, method details, and an artifact appendix.

Starting the continuous-control pilot requires an explicit decision because it opens
a new task family and compute budget. Until then, the accumulated boundary result is
the active project conclusion.

## 8. Suggested paper structure

1. Motivation for forward-only and black-box optimization.
2. Structured ALOPEX-BIA credit and FastStart mechanisms.
3. Dense supervised feasibility on MNIST.
4. CNN estimator validation, fixed-batch replication, and component ablations.
5. CIFAR-10 generalization and AdamW gap.
6. Black-box recurrent-agent gated failures and dense-credit repair.
7. Boundary conditions: signal density, discontinuity, effective dimension, and
   representation quality.
8. Limitations, reproducibility, and future continuous-control work.

