# Direct sampled-row tangent transport

This isolated backend inherits the fused FP32 actuator, sample16 learning,
rank16, eight-frame lookahead and original direction/sample RNG sequences.
Only the residual tangent kernels' reads of primal features change.

For a flattened tangent row `row`, the example within the sample is
`row % sample_count`. The full minibatch example is then
`indices[row % sample_count]`. The normalization kernel loads its normalized
activation and inverse standard deviation from that full-cache row; the GEMM
residual epilogue loads the GELU derivative from the same row. Tangents still
occupy the small sampled bank and the GEMM shape/arithmetic remain unchanged.

The code no longer constructs a sampled cache for all layers. At depth32 this
removes 95 per-step index_select calls (62 residual LN features, 32 GELU
derivatives, one logits gather). The two small head-normalization gathers and
the prior decoder's scale gather remain. This is a code-path count, not a
measured speed claim. Indexed reads can have different memory-access costs.

Run manually from the repository root on your local GPU:

```bash
python current_experimentation/hfd_indexed.py check
python current_experimentation/hfd_indexed.py audit
python current_experimentation/hfd_indexed.py benchmark
python current_experimentation/hfd_indexed.py profile
```

CPU checks cover channel flattening, one-example/full-batch cases and unsorted,
nonconsecutive indices. Offline sm86 compilation covers both modified kernels.
These checks passed during implementation; no CUDA execution was performed.

The CUDA audit compares indexed and gathered JVP measurements using identical
full primal caches and directions on four fresh batch128 inputs, at initialization
and a trained checkpoint. Every layer must have relative measurement error <1e-4.
The existing varied-LR trajectory harness then compares 25 optimizer steps
(including queue refills) against fused-actuator HFD. It checks exact directions,
sampling and RNG, capture state, finite tensors, updates, priors, moments and
logits. Gates remain update error <0.002, parameter-state error <1e-5, and
prior/moment/logit error <0.001. These are short numerical audits, not full-run
accuracy claims. Failure closes the benchmark gate.

The benchmark compares current fused-actuator HFD, indexed HFD, fused AdamW
and graph-fused AdamW. Four rotated rounds each time 128 real steps with all
refill work included and capture/warmup separate. Both algorithms retain the
matched FP32 primal and TF32-off policy.

The profile includes real refills. Inspect the remaining indexSelect kernel
time and the new `ln_indexed_kernel` / `indexed_gemm_residual` timings in
`kernel_profile.json`; profiler times are not benchmark wall times.

Send `audit.json`, `benchmark.json`, and `kernel_profile.json` from this folder.
Previous hashed implementations and experimental results are unchanged.
