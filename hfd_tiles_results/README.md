# Targeted single-product sample16 GEMM tuning

Objective fixed before results: at least 10% less full optimizer-step time
than current credit-fused HFD, retaining optimized AdamW controls. This is a
target, not a predicted or guaranteed result.

The estimator, rank16, sampled examples16, precision, prior learning, actuator,
indexed reads and direction lookahead remain unchanged. Eight bounded launch
configurations test tile reuse, reduction tile size and pipeline depth for the
existing single-product GEMM. The baseline remains a candidate. These are the
current sample16 shapes, not the older three-product/full-minibatch experiment.

Run on the local CUDA GPU from the repository root:

```bash
python current_experimentation/hfd_tiles.py check
python current_experimentation/hfd_tiles.py tune
python current_experimentation/hfd_tiles.py audit
python current_experimentation/hfd_tiles.py benchmark
python current_experimentation/hfd_tiles.py profile
```

All eight kernels compiled offline for sm86 during implementation. CUDA timing
and numerical validation remain pending. No GPU experiments were run here.

`tune` evaluates all 31 actual row counts (256 through 7936 in increments of256)
on deterministic synthetic operands. Each candidate must have <1e-4 relative
output error versus the current configuration before timing. Three rotated
timing rounds use graph-replayed kernel blocks to limit host launch interference.
Every numerical result and raw timing is retained. A candidate must beat the
baseline kernel median by at least 3% to replace it at a shape. No official test
set or training accuracy is involved. The completed configuration is frozen in
`tuning.json`; compatible subsequent runs reuse it. Interrupted tuning restarts.

`audit` uses the frozen selection and compares 25 full optimizer steps at both
initialization and a trained checkpoint, including varied/zero LR and queue
refills. Existing trajectory error gates are unchanged: update <0.002, parameter
state <1e-5, and priors/moments/logits <0.001. Directions, sampling and RNG must
remain exact. Different reduction tiles can change FP32 rounding, so tuning
cannot bypass the full audit. All artifacts record the tuning file hash.

`benchmark` defaults to four rotated rounds of 512 full steps per method:
current credit-fused HFD, tuned HFD, fused AdamW and graph-fused AdamW. Direction
refills are included; warmup/capture is reported separately. Matched FP32 primal
and TF32-off policies remain. The result explicitly reports
`time_reduction_fraction` and `ten_percent_target_passed`. A larger GEMM-only
speedup is not sufficient. Failed/negative full-step results must be retained.

`profile` includes real refills and produces `kernel_profile.json`. Profiler
kernel durations are not benchmark wall-clock timings. Short numerical audits
do not establish final full-training accuracy parity.

Send `tuning.json`, `audit.json`, `benchmark.json`, and `kernel_profile.json`
from this folder. Previous audited sources and results are unchanged.
