# Tangent GEMM cache-reuse experiment

Run on the local GPU from the repository root:

```bash
python current_experimentation/hfd_gemmcache.py check &&
python current_experimentation/hfd_gemmcache.py audit &&
python current_experimentation/hfd_gemmcache.py benchmark &&
python current_experimentation/hfd_gemmcache.py profile
```

This starts from the audited primal HFD backend, not the slower grouped
normalization experiment. It changes only the mapping of GPU program IDs to
output matrix tiles. Groups of eight row tiles visit the output-column tiles
before moving to the next row group, aiming to reuse normalized tangent inputs
in cache. Scheduling and performance are hardware-dependent; this is a hypothesis,
not an asserted speedup.

Frozen per-shape tile sizes, K reduction order, precision, normalization, rank16,
sample16, eta1, directions, priors and actuator remain unchanged. No new tuning
or accuracy selection is performed. Exact FP32 GEMM output equality is required
on every actual active-bank size and two masked-tail cases. Existing HFD
trajectory gates run at initial and trained weights. Failed audits block timing.

`check` verifies tile coverage bijectively on CPU and compiles all eight existing
tile configurations for sm86. CUDA numerical validation remains separate.

The full-step benchmark rotates old/new HFD and both previously audited graph
AdamW implementations. Its primary outputs are HFD ms, fastest AdamW ms, delta ms,
and the additional fractional HFD time reduction needed for 2x AdamW. The fixed
advancement gate is a 5% reduction relative to the previous HFD in the same run;
the inherited 10% indicator is also retained. GPU-resident batches and warmup
exclusion follow the previous protocol. Profiling does not replace wall-clock
step timing. Nothing here guarantees reaching 2x in one experiment.

Inspect `audit.json`, `benchmark.json`, and `kernel_profile.json`. All prior
source files and experimental results are preserved.
