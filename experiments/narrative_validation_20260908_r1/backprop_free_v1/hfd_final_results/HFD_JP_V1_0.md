# HFD-JP v1.0 — Jacobian-Prior HFD

**FINAL HFD FOUND — minimum criterion passed, strong parity not yet reached.**

This public name refers to the already frozen `jacobian_prior16` configuration. It is a naming and specification clarification, not a new training run or a changed algorithm. `frozen_algorithm.json`, source hashes and per-run records remain authoritative. The executable dispatch key stays `estimator="control_variate"` with `correction=false` for compatibility.

## Validated configuration

Real CIFAR-10; flattened 3072→512 residual MLP; seven hidden transformations; six residual blocks with scale 0.5; non-affine LayerNorm; batch 128; label smoothing 0.05; random crop and horizontal flip; FP32 parameters/moments; BF16 tangent GEMMs; FP32 LayerNorm tangent algebra. Rank is 16 at every hidden stage: 3.125% of width, 112 total forward channels per step.

```json
{
  "estimator": "control_variate",
  "rank": 16,
  "lr": 0.001,
  "prior_rate": 1.0,
  "correction": false
}
```

The exact serialized configuration is in `frozen_algorithm.json`; load it rather than reselecting an arm. Parameters use the notebook's initialization. Adam moments start at zero, betas=(0.9,0.999), epsilon=1e-8, matrix-only decay=0.01. Cosine LR spans the full training horizon, with no warmup. The first hidden update has zero predicted credit because the credit operators start at zero; the classifier head still receives its exact local update.

## Forward-only credit operator

Let J_i,b = ∂z_b/∂h_i,b, written as a W×C matrix with C=10. Store A_i∈R^(W×C), initialized to zero. A_i is an estimated shared operator, not the current example's exact Jacobian.

On each minibatch, one primal pass produces cached local inputs, GELU derivatives, the output derivative e_b=softmax(z_b)−q_b, and s_b, the inverse standard deviation at the final head LayerNorm. With the **old** A_i, predict:

```
ĝ_h,i,b = s_b A_i e_b
```

Draw U_i=diag(signs) H[:,columns], with fresh random signs and 16 sampled columns of the normalized Walsh-Hadamard matrix. Inject these directions at hidden state h_i and propagate analytic forward JVPs through downstream layers:

```
M_i,b = U_iᵀ J_i,b       # shape 16×10, measured by forward transport
```

Use those measurements to update the operator **after decoding this step's credit**:

```
A_i,new = A_i + U_i [mean_b(M_i,b / s_b) − U_iᵀ A_i]
```

No current residual correction is added to ĝ. This is a **biased learned forward-credit predictor**. Conditional isotropy of U does not make this prior-only credit unbiased. The unbiased residual-correction identity belongs to the separate `correction=true` variant and is not a guarantee for HFD-JP v1.0.

Realize parameter credit locally:

```
ĝ_a,0 = GELU′(a_0) ⊙ ĝ_h,0
ĝ_a,i = 0.5 GELU′(a_i) ⊙ ĝ_h,i       # residual stages
Ĝ_W,i = (1/B) Σ_b ĝ_a,i,b x_i,bᵀ
Ĝ_b,i = (1/B) Σ_b ĝ_a,i,b
```

The classifier gradient is computed exactly from its local input and e_b. Apply the standard matched Adam actuator with bias correction. All cross-layer derivative transport uses forward JVPs. Operator fitting has no reverse-mode teacher; oracle diagnostics are isolated in a separate module. Runtime guards and disabled parameter autograd flags remain part of the implementation.

## Evidence and interpretation

Across seeds 1523,1524,1525 after 50 epochs:

| Method | Test accuracy, mean ± sample SD | Online augmented train accuracy |
| --- | --- | --- |
| HFD-JP v1.0 | 57.79 ± 0.50% | 63.63 ± 0.34% |
| AdamW | 60.93 ± 0.34% | 68.88 ± 0.26% |

Paired test gaps are 3.30, 2.96 and 3.14 pp. The 3.13-pp mean gap meets the fixed ≤5-pp criterion, misses ≤2 pp, and does not establish AdamW equivalence.

At matched rank 16, prior-only calibration accuracy was 55.88% versus 53.84% for residual-corrected CV16. CV32 reached 55.52%; that smaller difference is from a single calibration seed. The prior's mean shadow post-Adam cosine was 0.827 versus 0.236 for the original coordinates and 0.310 for CV16. These observations support learning reusable cross-minibatch credit structure and favor temporal prediction over the tested instantaneous corrections. They are consistent with a useful bias–variance tradeoff, but do not uniquely prove variance is the sole cause of the earlier gap or establish that all instantaneous sparse estimators fail.

The exact-actuator/full-rank anchors and prior LR/moment/basis controls are in the result JSON. Oracle linear and subspace controls show representational headroom; they are not deployable HFD algorithms or independently trained HFD trajectories.

## Cost and limits

Mean training-only time is 470.6 s versus AdamW 239.0 s (1.97×). Peak allocated PyTorch memory is 213.1 versus 78.4 MiB (2.72×). This result establishes credit-assignment feasibility, not computational parity.

Operator state is O(LWC), tangent storage O(BW Σ_i r_i), and the implementation stores an O(W²) Hadamard matrix. Leading tangent GEMM work is:

```
2 B W² Σ_{j=1}^{L−1} Σ_{i<j} r_i + 2 B W C Σ_i r_i
```

This excludes primal work, local gradient realization, Adam and elementwise operations. Fixed per-layer rank does not remove the quadratic depth dependence of downstream channel transport.

**Validated:** this W512, seven-transformation CIFAR-10 residual MLP over three seeds.

**Unvalidated:** quality scaling to larger widths/depths, CNNs, transformers and large output spaces. Compute-only scaling benchmarks do not establish quality scaling. C=10 is central to the small operator state; large-vocabulary output-factorization remains a separate, untested design problem.

**Not claimed:** opaque black-box optimization, verifier-only learning, general framework-wide drop-in support, statistical equivalence to AdamW, or a memory/runtime advantage.
