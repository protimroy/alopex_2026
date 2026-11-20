# Fused local credit products

This systems candidate preserves indexed transport, sample16, rank16, lookahead8,
the fused actuator, RNG sequences and the current FP32/FP16 precision policy.
The predictor and parameter-reconstruction GEMMs are unchanged. One pointwise
kernel replaces three FP32 scaling operations at each hidden stage:

    prediction = lossgrad @ old_prior.T
    ga = ((head_scale * prediction) * gelu_derivative) * residual_scale

The first stage uses residual_scale=1. The kernel overwrites the temporary
prediction buffer with ga. Floating-point contraction is disabled to preserve
the original multiplication stages. Every local derivative is materialized
before any prior is updated. The prior-learning equations, bias reduction,
full-batch matrix gradients, output-head gradient and actuator are unchanged.
This removes two pointwise launches and intermediate products per stage; it
does not claim to fuse the predictor GEMM or promise the remaining 2x target.

Run manually on the local GPU from the repository root:

```bash
python current_experimentation/hfd_credit.py check
python current_experimentation/hfd_credit.py audit
python current_experimentation/hfd_credit.py benchmark
python current_experimentation/hfd_credit.py profile
```

CPU reconstruction/ordering checks and offline sm86 kernel compilation passed.
The ordering check changes measurements and requires unchanged current gradients
but changed future priors. It also compares every local matrix/bias gradient
against the original implementation and requires exact prior updates.

CUDA audit repeats that check, then runs the existing 25-step trajectory audit
at initialization and a trained depth32 checkpoint. It verifies fresh directions,
sample indices, RNG, capture state, finite tensors, parameters, moments, priors
and logits across real queue refills and changing/zero learning rates. Gates:
local gradients <1e-5 relative error, trajectory updates <0.002, parameter state
<1e-5 and priors/moments/logits <0.001. Failed audits block benchmarking.
Short numerical checks do not establish full-training accuracy equality.

The benchmark compares indexed HFD, credit-fused HFD, fused AdamW and graph-fused
AdamW in four rotated rounds of 128 real steps. All direction refill work is
included. Warmup/capture remains separate. The shared FP32 primal/TF32-off policy
is unchanged. Inspect round variability before claiming a 2x time ratio.

The kernel profile includes 16 steps and actual refills. Inspect the new
`scale_credit_inplace` kernel and remaining elementwise costs. Profile durations
are not benchmark wall time; malformed traces remain invalid.

Send `audit.json`, `benchmark.json`, and `kernel_profile.json` from this folder.
Previous audited source and result files are unchanged. Local CUDA correctness
and speed remain unverified until these commands complete.
