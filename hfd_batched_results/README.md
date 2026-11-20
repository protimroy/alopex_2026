# Layer-batched prior prediction and learning

This experiment inherits the frozen single-product tile selection from
`hfd_tiles_results/tuning.json`. Rank16, sample16, batch128, width512, depth32,
lookahead8, indexed transport, credit scaling and fused actuator remain unchanged.
Previous implementation and result files are preserved.

The per-layer priors share a persistent contiguous FP32 bank [L,W,C]. Canonical
`credit.priors` entries are views into that bank, so existing capture snapshots
and diagnostics still reference the live state. Each step performs:

    predictions = bmm(expand(lossgrad, L), transpose(prior_bank))
    ga_i = ((scale * predictions_i) * gelu_derivative_i) * residual_scale_i
    observed = mean_sample(stack(JVPs) / sampled_scale)
    residual = observed - bmm(transpose(stack(directions)), prior_bank)
    prior_bank += bmm(stack(directions), residual)

All ga values are materialized using OLD priors before mutation. Prior rate,
sample normalization and local parameter reconstruction are unchanged. At depth32,
three batched calls replace 96 individual prediction/prior GEMMs. Direction and
measurement stacks have a cost, which is included in the full-step comparison.
No faster runtime or exact floating-point equality is assumed from batching alone.

Run manually from the repository root on the local GPU:

```bash
python current_experimentation/hfd_batched.py check
python current_experimentation/hfd_batched.py audit
python current_experimentation/hfd_batched.py benchmark
python current_experimentation/hfd_batched.py profile
```

No retuning is required. The prior tile selection and its audit are checked by
identity/hash before use. Both HFD controls use the same tile selection.

CPU checks passed for gradients, prior updates, old-prior ordering and prior-bank
view restoration. Maximum CPU local-gradient relative error was about 8e-8.
The GPU audit repeats local checks at W512/L32/B128 and compares 25-step full
trajectories at initialization and a trained checkpoint. It includes direction
refills, varied/zero LR, capture restoration, exact sampling/RNG and finite state.
Fixed relative-error gates: local gradients/priors <1e-4, trajectory updates
<0.002, parameter state <1e-5, priors/moments/logits <0.001. Failed audits block
benchmarking. Batched BLAS can change rounding; full-run quality is not established
by short numerical audits.

The benchmark compares tuned HFD, batched HFD, fused AdamW and graph-fused AdamW
in four rotated rounds of 512 steps. Refills and stack construction are included;
capture/warmup is separate. Shared FP32 primal and TF32-off policy remains.
The result reports whether full-step time falls by at least 10% versus tuned HFD
and separately reports the ratio against optimized AdamW. Negative results remain.

The profile covers real steps and refills. Inspect batched GEMMs, stack operations
and remaining per-layer costs in `kernel_profile.json`; kernel time is not
benchmark wall-clock time.

Send `audit.json`, `benchmark.json`, and `kernel_profile.json` from this folder.
CUDA numerical fidelity and performance remain unverified until the local run.
