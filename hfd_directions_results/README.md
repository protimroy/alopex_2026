# Exact-RNG direction fusion for sampled HFD

This systems experiment keeps sample16 HFD's rank16 directions, width512,
depth32, batch128, 16 measured examples, FP16 tangent operands and FP32 state.
It does not reduce measurement count or alter prior learning.

The original sequence of `randperm(width)` and `randint(0,2,(width,))` calls
is retained for every layer. One Triton kernel then loads selected Hadamard
columns, converts integer signs, multiplies and writes directly to the static
direction buffer. Sampling retains its independent RNG. Random-number
generation remains outside graph replay; it has not been eliminated or batched.
The captured training body and actuator are inherited unchanged.

Run on the local GPU from the repository root:

```bash
python current_experimentation/hfd_directions.py check
python current_experimentation/hfd_directions.py audit
python current_experimentation/hfd_directions.py benchmark
python current_experimentation/hfd_directions.py profile
```

`check` validates CPU direction construction and RNG state for ten consecutive
draws, and compiles the direction kernel for sm86 without running it.
`audit` requires exact CUDA direction, sampled-index, RNG, logits and optimizer
state equality versus the previous sampled backend for twelve steps, including
changing/zero LR and changing batches, at initialization and a trained checkpoint.
It verifies capture warmup preserves state. Benchmarking requires this audit.

The benchmark uses four rotated rounds of 100 steps by default. Controls are
previous sample16 HFD, candidate direction-fused sample16 HFD, fused AdamW and
graph-captured fused AdamW. All use the same FP32 primal policy and TF32-off
setting. Sampling, directions and graph copies are timed; warmup is separate.
Inspect all rounds because the previous benchmark showed substantial variability.

The phase profile uses CUDA events rather than the Kineto JSON trace exporter.
It separates sampling, input copies, directions, control upload and graph replay
for the previous and candidate direction paths. These instrumented results are
for attribution, not speed claims. Stream intervals may include idle time waiting
for host submissions. Host and GPU intervals overlap and must not be summed.

Send `audit.json`, `benchmark.json`, and `phase_profile.json` from this folder.
The CPU check and offline compilation passed during implementation; local CUDA
correctness and any additional speedup remain unverified. Existing validated
sources and results are preserved. This driver does not select a new estimator
or launch full training.
