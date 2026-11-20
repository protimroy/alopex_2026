# Matched HFD / AdamW systems comparison

Run from the repository root on the local CUDA GPU:

```bash
source current_experimentation/.venv/bin/activate
python current_experimentation/hfd_fair.py check
python current_experimentation/hfd_fair.py audit
python current_experimentation/hfd_fair.py benchmark
python current_experimentation/hfd_fair.py profile
```

The comparison includes fused-v2 HFD eager and graph replay, plus original,
fused, and fused graph-captured AdamW. Five rotated rounds use identical
initialization and resident calibration batches, with 50 timed steps per method.
Capture/warmup time is reported separately. Timed steps include HFD direction
generation and graph input/LR copies. Loading and evaluation are excluded.
Keep the GPU otherwise idle. Inspect round variability and allocated memory
before each model when interpreting results.

Both algorithms use W512, depth32, batch128, FP32 primal computation,
parameters and optimizer moments, with TF32 disabled. HFD retains the already
audited split-BF16 tangent products and rank16. No frozen HFD sources are changed.
This is a matched FP32 comparison, not a claim that AdamW cannot be faster with
AMP or additional compilation. Those policies would need separate validation.

The audit revalidates existing HFD graph source hashes and tests AdamW graph
capture state restoration, changing batches, changing/zero learning rates,
parameter updates, moment state and step counters. It also uses a trained
checkpoint if available. Reverse-mode code is isolated in
`current_experimentation/hfd_adamw_systems.py`, exclusively for AdamW controls.
CPU checks do not validate CUDA graph behavior; run the CUDA audit first.

Inspect/share `audit.json`, `benchmark.json`, and `profile_summary.json`.
The benchmark reports both graph-to-graph and fastest-audited-to-fastest-audited
time ratios. Profile kernel durations are not wall-clock benchmark times.

For the full accuracy check after the audit and benchmark:

```bash
python current_experimentation/hfd_fair.py train
```

This freezes the fastest implementation of each algorithm using calibration
timings only, then runs 50 epochs for paired seeds 1523, 1524 and 1525. It uses
the existing data/augmentation, cosine LR schedule, label smoothing and weight
decay. Official test accuracy never selects the systems implementation. It
reports the final epoch, with unchanged mean-gap thresholds of 5 and 2 percentage
points. Completed compatible seed runs are reused; interrupted seeds restart.
`hfd_fair_results.json` contains paired results and aggregates. Benchmark speed
and short numerical audits alone do not establish full-training accuracy parity.

AdamW settings follow the installed PyTorch API:
https://docs.pytorch.org/docs/main/generated/torch.optim.adamw.AdamW_class.html
Graph capture follows:
https://docs.pytorch.org/docs/main/notes/cuda.html
