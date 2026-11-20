# Single FP16 tangent product experiment

This candidate preserves frozen HFD-JP v1.0 rank16, direction sequence,
decode-before-prior-update ordering, local reconstruction and optimizer.
Only residual tangent arithmetic changes:

    v = LN_JVP(t)                         # FP32
    delta = GEMM_FP32acc(FP16(v), FP16(W).T)
    t = t + (delta * GELU_prime(a)) * 0.5 # FP32

The primal, tangent bank, normalization reductions, output projection,
priors and optimizer state remain FP32. There is one Tensor Core product
instead of three. No finite differences or reverse-mode HFD credit are added.
FP16 has rounding error and limited range; this is an experimental precision
policy, not an exact replacement or a proven full-training result. The legacy
`split_bf16` constructor argument is retained solely for parent API compatibility.

Run from the repository root on your local GPU:

```bash
python current_experimentation/hfd_half.py check
python current_experimentation/hfd_half.py audit
python current_experimentation/hfd_half.py benchmark
python current_experimentation/hfd_half.py profile
```

The audit requires the existing fair AdamW audit and the trained depth32 HFD
checkpoint. It compares measurements with FP32 transport on identical cached
primals at initialization and the trained checkpoint (two batches each), then
checks optimizer trajectories, evolving priors, fresh directions, capture state
restoration and graph/eager equivalence. Measurement relative error must remain
below 1% and cosine above 0.999 at every layer. Existing trajectory gates remain
2% update error versus the previous backend, 1% prior error, and 1e-4 graph/eager
relative error. Failure closes the benchmark gate; thresholds are not relaxed.

The benchmark compares previous split-BF16 HFD graph replay, candidate FP16 HFD
graph replay, fused AdamW and graph-captured fused AdamW. Four rotated rounds
time 50 full steps each, including directions and graph copies. Shared FP32
primal policy and TF32-off settings remain in force. Warmup/capture is separate.
Do not infer a threefold end-to-end speedup from threefold fewer products.
Depth-quadratic channel transport is unchanged.

Send `audit.json`, `benchmark.json`, and `profile_summary.json` from this folder.
Existing sources and prior result directories are unchanged.

For full quality validation after the numerical and speed checks:

```bash
python current_experimentation/hfd_half.py train
```

This selects the faster audited HFD implementation (which may be the previous
backend) and faster AdamW control using calibration timing only. It freezes the
selection, trains paired seeds 1523–1525 for 50 epochs, and writes
`hfd_fair_results.json` in this folder. The original 5/2 pp accuracy-gap criteria
are retained. Check which backend was selected before attributing results to FP16.

CPU rounding emulation and offline sm86 compilation passed during implementation.
CUDA accuracy, speed and full-run FP16 stability remain to be measured locally.
