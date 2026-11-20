# HFD-JP hardware launch tuning

The fused GEMM accounts for about 75% of profiled CUDA time. This backend tunes
its tile size, warp count and pipeline-stage count. It keeps the same kernel
formula, three independent FP32 accumulators, BF16 splits, FP32 residual state,
rank16 estimator and optimizer. Existing audited sources/results are preserved.

Eight bounded configurations, including the validated 32×64×32 baseline, are
considered. Larger tiles may improve data reuse and reduce launch-grid size,
but may reduce occupancy through register/shared-memory use. These are hardware
tradeoffs measured directly, not estimator hyperparameters or test-set tuning.

## Commands on your local machine

```bash
source current_experimentation/.venv/bin/activate
python current_experimentation/hfd_tuned.py check
python current_experimentation/hfd_tuned.py tune
python current_experimentation/hfd_tuned.py audit
python current_experimentation/hfd_tuned.py benchmark
python current_experimentation/hfd_tuned.py profile
```

`check` compiles all eight configurations for Ampere sm86. This passed during
implementation. CPU interpreter tests also passed on masked tiles for all eight
geometries, using quantized FP32 operand storage. These are not CUDA arithmetic
or performance results. All remaining commands require your local CUDA GPU.

`tune` uses synthetic operands at all 31 actual residual-GEMM shapes for
W512/depth32/batch128/rank16: M=2048,4096,...,63488. It first checks every
configuration's residual-update error against the validated baseline (<1e-4
relative error), then measures three rotated timing rounds with CUDA events,
three warmup launches and twelve timed launches per round. Compilation and
warmup are outside kernel timing. Each stage keeps the baseline unless another
configuration's median is at least 3% faster. Timing noise is still possible;
full-step benchmarking is the decisive performance check.

The selection is stored by injected channel count, so batch8 trajectory audits
exercise the same selected configurations as batch128. Unsupported widths or
channel counts use the baseline tile. The tuning budget is restricted to these
eight configurations; no learning rate, rank, loss or official-test metric is
used. All numerical failures and per-configuration timing samples are retained.

`tuning.json` is frozen once completed. Rerunning `tune` preserves a compatible
completed selection. Its hash is included in subsequent audit, benchmark and
training metadata. Interrupted tuning saves progress but restarts on rerun.
Changing source files or copying an incompatible selection requires preserving
old outputs and running a fresh protocol, not silently reusing old audits.

`audit` checks selected geometries on masked tiles, then uses the existing
initial/trained-checkpoint JVP and eight-step optimizer-trajectory audit. It
also compares full batch128 JVPs. All numerical thresholds remain unchanged.
An incomplete or failed full-batch audit blocks benchmarking and training.

`benchmark` compares **validated fused v2** (the 87.6 ms backend) against this
tuned version, original FP32 HFD, and AdamW. It freshly measures four rotated
rounds of full optimizer steps with matched initialization and resident
calibration batches. Kernel-only tuning predictions are not full-step speedup
claims. Peak allocated/reserved memory and warmup are reported separately.
`profile` compares fused v2 versus tuned v3.

## Optional full quality validation

Only after the audit passes and the full-step benchmark beats fused v2:

```bash
python current_experimentation/hfd_tuned.py train
```

The speed gate is enforced. The three-seed, 50-epoch validation and original
≤5 pp criterion remain unchanged. No depth64 run is opened by this tuning.

## Send back

- `hfd_tuned_results/tuning.json`
- `hfd_tuned_results/audit.json`
- `hfd_tuned_results/benchmark.json`
- `hfd_tuned_results/candidate_profile.txt`
- Any `*_failure.json` if a command fails.
