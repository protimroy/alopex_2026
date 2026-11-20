# Fused FP32 HFD actuator experiment

This backend inherits sample16, rank16, direction fusion and eight-frame
lookahead unchanged. Only `TensorControlledAdam.apply` is replaced. Each
parameter tensor uses one Triton kernel for weight decay, first/second moments,
bias correction, denominator and parameter update. Parameters and moments
remain FP32, as do coefficients uploaded through the existing control buffer.

For each element (operations in the stated order):

    p = p * decay                        # matrices only; biases have no decay
    m = (m * beta1) + (g * (1 - beta1))
    v = (v * beta2) + (((1 - beta2) * g) * g)
    denominator = sqrt(v / bc2) + eps
    p = p + (-lr) * ((m / bc1) / denominator)

The kernel uses correctly rounded FP32 division/square root and disables
implicit floating-point contraction. Eager CUDA add/addcmul may contract
operations differently, so equivalence is audited numerically rather than
claimed bitwise. No estimator, rank, sampling, prior-learning or precision
policy changes are introduced. Kernel launch grouping across tensors is not
part of this candidate.

Run from the repository root on the local GPU:

```bash
python current_experimentation/hfd_actuator.py check
python current_experimentation/hfd_actuator.py audit
python current_experimentation/hfd_actuator.py benchmark
python current_experimentation/hfd_actuator.py profile
```

CPU emulation and offline sm86 compilation passed during implementation.
The CPU test exercises both decay groups, changing/zero LR and small/zero/large
gradients for 32 updates. It does not execute the CUDA kernel.

The CUDA audit repeats the isolated actuator test and compares complete
25-step, batch128 HFD trajectories at initialization and a trained checkpoint.
It verifies unchanged directions/RNG/sampled indices, preserved capture state,
finite state, parameter trajectories, moments, priors and logits. Relative-error
gates are fixed before the run:

- Isolated updates: <0.001; isolated moments: <1e-5.
- Full-trajectory updates: <0.002; parameter state: <1e-5.
- Full-trajectory priors, moments and logits: <0.001.

Benchmarking is blocked if any audit fails. Short audits alone do not establish
full-training accuracy equality.

Timing compares current lookahead HFD, candidate actuator-fused lookahead HFD,
fused AdamW and graph-fused AdamW. Four rotated rounds each time 128 steps;
all direction refills are included. FP32 primals and TF32-off policy are shared.
Capture/warmup is reported separately. Inspect round variability and memory
baselines; neither profiler time nor warmup time is the steady-state benchmark.

The profile includes 16 steps and real queue refills. Inspect `adam_fp32`
kernel time and remaining small kernels in `kernel_profile.json`; malformed
traces remain invalid rather than being repaired into timing evidence.

Send `audit.json`, `benchmark.json`, and `kernel_profile.json` from this folder.
Existing audited sources and result files are unchanged. CUDA numerical
equivalence and actual speed remain unverified until the local run completes.
