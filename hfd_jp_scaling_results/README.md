# Frozen HFD-JP v1.0: depth and width validation

This is a separate validation of the canonical algorithm in `hfd_final_results`.
No estimator search, rank changes, learning-rate tuning, or test-set selection.
The four canonical implementation files and existing results are preserved.
The runner refuses execution if their hashes differ from the frozen selection.

Protocol: depths 16, 32, 64 at width 512, followed by widths 1024, 2048
at depth 7. Depth counts hidden transformations, including the input transform;
there are depth minus one residual blocks. Width tests isolate width scaling.
Each case runs seeds 1523, 1524, 1525 with matched initialization, augmented
minibatches, 50 epochs, batch 128, label smoothing .05, residual scale .5,
cosine LR .001 and canonical AdamW dynamics/decay. AdamW is a matched fixed-LR
control, not independently retuned at each shape. Final-epoch accuracy is used.
The canonical W512/depth7 runs are reused only as the reference row.

Rank stays 16 per layer: 3.125% at W512, 1.5625% at W1024, .78125% at W2048.
The `control_variate` compatibility key dispatches the frozen **biased** learned
Jacobian predictor with `correction=false`, prior rate 1, zero initial priors,
and prediction before the current prior update. No unbiasedness claim applies.
Genuine HFD steps use the canonical runtime forward-only guard. Reverse mode
appears only in the matched AdamW control and separate diagnostic module.

## Commands, from repository root

```bash
source current_experimentation/.venv/bin/activate
python current_experimentation/hfd_jp_scaling.py check
python current_experimentation/hfd_jp_scaling.py audit
python current_experimentation/hfd_jp_scaling.py preflight
python current_experimentation/hfd_jp_scaling.py run --cases depth16 depth32 depth64
python current_experimentation/hfd_jp_scaling.py report
python current_experimentation/hfd_jp_scaling.py run --cases width1024 width2048
python current_experimentation/hfd_jp_scaling.py report
```

`check` uses small CPU models; no CIFAR training. `audit` uses one real
calibration-training minibatch of 8 per shape to compare BF16 directional
loss derivatives against a reverse-mode diagnostic. It requires every layer's
cosine >.999 and relative error <.01 before a case may train. This is a sampled
numerical sanity check, not a proof for all training states. No automatic
precision fallback or algorithm modification occurs if it fails.

`preflight` uses batch 128, two warmup and three measured optimizer steps per
method and shape. Its repeated-batch compute estimates exclude data loading
and evaluation. Read the estimates before committing to the long runs.
All-layer tangent transport costs approximately O(B r W² L²), despite the fixed
rank per layer; the analytic dense tangent FLOP count explicitly includes this
cost. Peak memory, step throughput and estimated 50-epoch compute hours are
saved. An OOM is recorded as a resource limitation, not an accuracy failure;
the runner never silently shrinks batch size, rank, or depth.

Audit and preflight accept `--cases` too. Completed compatible runs are skipped
on rerun. An interrupted run restarts that seed from initialization, preserving
its interrupted progress file; epoch checkpoint resume is not implemented.
Keep the scaling source files unchanged after instrumentation begins because
all instrumentation and runs record their hashes. No GPU runs were launched
when preparing this runner.

## Results to return

Send `hfd_jp_scaling_results/hfd_jp_scaling_results.json`. It includes all paired
runs, epoch curves, clean-train metrics, timing, peak allocated/reserved memory
(in individual runs), JVP audits, preflight measurements, and failures.
`REPORT.md` is the compact table. You can run `report` between completed seeds;
three-seed aggregate statistics remain absent until all three pairs complete.
Statistics use sample standard deviation; gap statistics are paired by seed.
The minimum threshold remains a mean gap ≤5 pp and strong threshold ≤2 pp.
The report also records each gap's change from the canonical 3.13 pp gap.

Stable depth gaps would support this residual-MLP family on CIFAR-10. They
would not establish architecture generalization, output-space scaling, or
black-box optimization. Accuracy and measured computational cost must both
be considered when interpreting scalability.
