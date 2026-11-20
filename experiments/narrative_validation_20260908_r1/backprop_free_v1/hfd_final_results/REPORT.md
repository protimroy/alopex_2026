FINAL HFD FOUND



Minimum criterion passed on this benchmark; strong parity not yet reached. Not AdamW-equivalent.

The algorithm is frozen using held-out training validation only. No official-test-driven refinement is performed.



## Diagnosis and anchors

Exact-actuator/full-forward/new-channel audit passed: True.

| Step | Oracle actuator update cosine | Oracle actuator update rel. error | Full-forward update cosine | Full-forward update rel. error | Full-forward parameter rel. error |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.00000000 | 4.41e-07 | 0.99999994 | 3.6e-05 | 1.3e-06 |
| 2 | 1.00000012 | 8.11e-07 | 1.00000000 | 8.78e-06 | 1.32e-06 |
| 3 | 1.00000000 | 9.22e-07 | 0.99999988 | 7.07e-06 | 1.33e-06 |
| 4 | 1.00000000 | 1.17e-06 | 1.00000000 | 7.4e-06 | 1.34e-06 |
| 5 | 1.00000012 | 1.58e-06 | 1.00000012 | 8.25e-06 | 1.35e-06 |
| 6 | 1.00000000 | 2.02e-06 | 1.00000000 | 9.24e-06 | 1.35e-06 |
| 7 | 1.00000000 | 3.08e-06 | 1.00000000 | 1.25e-05 | 1.35e-06 |
| 8 | 1.00000000 | 6.36e-06 | 1.00000000 | 2.26e-05 | 1.35e-06 |

These controls test actuator implementation and full-rank realization. They do not establish compressed-estimator quality. Reverse-mode oracle measurements are isolated in hfd_final_oracle_diagnostics.py.

| Diagnostic estimator | Tail mean post-Adam cosine | Tail mean parameter-gradient relative error |
| --- | --- | --- |
| coordinate | 0.2362 | 1.6688 |
| coordinate_moment_corrected | 0.1522 | 1.6688 |
| coordinate16 | 0.1474 | 2.0523 |
| orthogonal | 0.1657 | 2.1488 |
| independent | 0.1799 | 2.0636 |
| control_variate | 0.3098 | 1.0187 |
| learned_prior_only | 0.8272 | 0.1821 |
| oracle_current_linear | 0.9903 | 0.0480 |
| oracle_previous_linear | 0.9860 | 0.0547 |
| oracle_previous_subspace16 | 0.9910 | 0.0439 |

Oracle linear/subspace rows are representational controls, never HFD candidates. Spectrum and temporal-energy measurements by layer are preserved in JSON. Large gradient errors with improved post-Adam cosine require trajectory validation; the table is not a substitute for training.



## Calibration, failed hypotheses and ablations

| Candidate | Final train CE | Online train (%) | Clean train (%) | Validation (%) | Training seconds |
| --- | --- | --- | --- | --- | --- |
| adamw | 1.2684 | 60.05 | 60.41 | 57.08 | 100.1 |
| coordinate_matched_lr | 1.6047 | 46.53 | 48.54 | 48.48 | 158.1 |
| coordinate_moment_corrected | 1.6180 | 45.90 | 48.24 | 48.62 | 158.1 |
| coordinate_original | 1.6023 | 46.53 | 48.82 | 48.44 | 160.4 |
| coordinate_uniform16 | 1.7013 | 42.49 | 44.98 | 45.48 | 161.3 |
| independent16 | 1.6801 | 43.51 | 45.64 | 45.46 | 161.0 |
| jacobian_cv16 | 1.4213 | 53.73 | 55.42 | 53.84 | 198.3 |
| jacobian_cv32 | 1.3846 | 55.28 | 56.84 | 55.52 | 178.9 |
| jacobian_prior16 | 1.3172 | 57.97 | 58.02 | 55.88 | 179.4 |
| orthogonal16 | 1.6744 | 43.73 | 45.83 | 45.98 | 165.2 |

Compare original vs matched-LR coordinates for LR; matched-LR vs moment-corrected for Adam scaling; uniform16 coordinates vs orthogonal16 for basis geometry at matched allocation; orthogonal16 vs independent16 for batch-shared sketch noise; orthogonal16 vs CV16 for the learned predictor; CV16 vs prior16 for residual correction. CV32 is a targeted refinement of a new estimator, not another middle-coordinate bandwidth sweep.

A failed ablation limits that explanation in this experiment; it does not prove all alternatives impossible. All completed and failed-run artifacts remain visible.



## Frozen algorithm

Selected: **HFD-JP v1.0** (run identifier `jacobian_prior16`), calibration gap 1.20 pp.

```json
{
  "estimator": "control_variate",
  "hyperparameters": {
    "estimator": "control_variate",
    "rank": 16,
    "lr": 0.001,
    "prior_rate": 1.0,
    "correction": false
  },
  "ranks": [
    16,
    16,
    16,
    16,
    16,
    16,
    16
  ],
  "rank_over_width": [
    0.03125,
    0.03125,
    0.03125,
    0.03125,
    0.03125,
    0.03125,
    0.03125
  ],
  "directions_per_step": 112,
  "width": 512,
  "hidden_transformations": 7,
  "classes": 10,
  "primal": "a0=W0 x+b0; h0=GELU(a0); ai=Wi LN(h[i-1])+bi; hi=h[i-1]+0.5 GELU(ai); z=Wh LN(h6)+bh",
  "output_derivative": "e=softmax(z)-[(1-0.05)*onehot(y)+0.05/10], per example before batch averaging",
  "local_realization": "For hidden-state credit gh: ga0=GELUprime(a0)*gh0; gai=0.5*GELUprime(ai)*ghi. GWi=mean_b gai_b outer xi_b; Gbi=mean_b gai_b. Head uses e.T @ LN(h6)/B and mean(e).",
  "adam": "m=0.9m+0.1 G; v=0.999v+0.001 G^2; bias-correct by global step; matrices decay by (1-lr*0.01), biases do not decay; theta-=lr*mhat/(sqrt(vhat)+1e-8).",
  "schedule": "lr(t)=base_lr*(1+cos(pi*(t-1)/(T-1)))/2, T=epochs*floor(Ntrain/128)",
  "initialization": "Notebook Xavier input/head weights; residual weights Xavier gain 0.7; biases zero; non-affine LayerNorm; FP32 parameters/moments; BF16 tangent GEMMs, FP32 LayerNorm tangent algebra.",
  "jvp_gemm_flops": "2 B W^2 sum_{j=1}^{L-1} sum_{i<j} r_i + 2 B W C sum_i r_i; excludes primal, decoding, local gradients, Adam and elementwise tangent operations.",
  "memory": "O(P) parameters and two FP32 Adam moments, O(BLW) primal caches, O(BW sum_i r_i) maximum tangent bank; shared Hadamard cache O(W^2). No reverse activation graph.",
  "scope": "Reference for this differentiable residual MLP, not yet a framework-wide drop-in optimizer. Requires JVP access, not opaque verifier-only signals.",
  "direction_rule": "U=diag(signs)*H[:,selected_columns], H normalized Walsh-Hadamard. Fresh columns/signs each step, orthonormal columns; E[U U.T]=(r/W)I.",
  "forward_measurement": "M[b,k,c]=D_{U[:,k]} z_b[c], injected at hidden state hi; transport all active channels downstream with analytic forward JVPs. d_b=M_b e_b.",
  "credit": "ghat_b=p_b (biased learned forward-credit predictor).",
  "persistent_credit_state": "A_i in R^(W x C), initialized to zero, plus dedicated direction RNG; state fitted only from forward logit JVP channels.",
  "primal_feature": "s_b = inverse standard deviation cached at the final head LayerNorm.",
  "prediction": "p_b=s_b A_i e_b.",
  "predictor_update": "AFTER decoding the current credit: A_i <- A_i + eta U [mean_b(M_b/s_b)-U.T A_i], eta=1. The current random sketch cannot affect its own prior before decoding.",
  "residual_correction_enabled": false,
  "unbiased_with_exact_jvps": false,
  "residual_guarantee": null,
  "estimator_property": "Biased learned predictor. Sparse forward measurements update a persistent credit operator; no unbiased-gradient guarantee applies.",
  "additional_memory": "O(L W C) FP32 estimated common-Jacobian state. It is not the exact per-example Jacobian; C=10 here, so large-output scaling is unvalidated.",
  "name": "HFD-JP v1.0",
  "implementation_dispatch_note": "The historical estimator=control_variate key is retained for executable configuration compatibility; correction determines the estimator actually used."
}
```



## CIFAR-10 holdout comparison

| Seed | Method | Online train (%) | Clean train (%) | Final test (%) | Best test (%) | Test CE | Seconds | Train examples/s | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1523 | hfd | 63.24 | 61.82 | 57.25 | 57.27 | 1.2257 | 510.3 | 5175 | 213.1 |
| 1524 | hfd | 63.80 | 62.19 | 58.24 | 58.32 | 1.2036 | 493.5 | 5354 | 213.1 |
| 1525 | hfd | 63.85 | 62.37 | 57.89 | 57.93 | 1.2121 | 490.4 | 5387 | 213.1 |
| 1523 | adamw | 68.66 | 67.44 | 60.55 | 60.71 | 1.1405 | 268.8 | 10332 | 78.4 |
| 1524 | adamw | 69.16 | 67.41 | 61.20 | 61.23 | 1.1299 | 265.2 | 10457 | 78.4 |
| 1525 | adamw | 68.80 | 67.23 | 61.03 | 61.12 | 1.1242 | 263.6 | 10541 | 78.4 |

| Method | Final test mean ± sample SD (%) | Online train mean ± sample SD (%) |
| --- | --- | --- |
| hfd | 57.79 ± 0.50 | 63.63 ± 0.34 |
| adamw | 60.93 ± 0.34 | 68.88 ± 0.26 |

AdamW−HFD gap: 3.13 pp. Total-time ratio: 1.87×; training-only ratio: 1.97×.

Minimum criterion passed on this benchmark; strong parity not yet reached. Not AdamW-equivalent.



## Width/depth compute scaling

| Width | Depth | Method | Channels | JVP GEMM FLOPs | ms/step | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 7 | hfd | 112 | 5710544896 | 49.51 | 110.5 |
| 256 | 7 | adamw | 0 | 0 | 7.48 | 40.3 |
| 512 | 3 | hfd | 48 | 3284140032 | 6.03 | 109.5 |
| 512 | 3 | adamw | 0 | 0 | 4.43 | 57.9 |
| 512 | 7 | hfd | 112 | 22695378944 | 16.52 | 212.8 |
| 512 | 7 | adamw | 0 | 0 | 5.52 | 77.9 |
| 512 | 15 | hfd | 240 | 113057464320 | 28.03 | 419.4 |
| 512 | 15 | adamw | 0 | 0 | 9.39 | 118.0 |
| 1024 | 7 | hfd | 112 | 90487914496 | 15.78 | 445.3 |
| 1024 | 7 | adamw | 0 | 0 | 6.78 | 198.1 |

Compute/memory scaling only, not quality validation at other widths/depths. Includes strict HFD guard overhead; excludes loaders/evaluation. FLOPs count large JVP GEMMs only, not primal/local-gradient/Adam/elementwise work.



## Remaining limitations

- Selection/calibration use one seed; final comparison uses three.

- Shadow-moment diagnostics do not by themselves establish a causal training mechanism.

- Positive/negative conclusions apply only to the tested family, architecture and budget.

- Width/depth benchmarks measure compute, not preserved quality at those scales.

- No support for opaque black-box/verifier-only optimization is claimed.

- Model-specific analytic JVP implementation is not a general drop-in library.

- A full-rank diagnostic is not counted as a sparse-forward method.

- GPU sharing/clock variation can affect timings; no hardware-isolated causal efficiency claim.



![Learning curves](learning_curves.png)
