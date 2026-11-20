# HFD-JP pipeline-buffering experiment

The previous run reduced registers/thread from 100 to 88, but the reported
24 KiB shared-memory allocation still limited residency to four blocks/SM.
This experiment changes only the two-accumulator kernel's requested pipeline
stage count from three to two. Tile32×64×32, four warps, arithmetic, precision,
rank, predictor, local reconstruction and optimizer stay fixed.

No change is made to the kernel formula or to the validated source files.
The hypothesis is that lower buffering can remove the shared-memory residency
limit. The tradeoff is less overlap between loads and computation. Either
outcome is possible; more occupancy alone is not a speed guarantee.

## Run locally

```bash
source current_experimentation/.venv/bin/activate
python current_experimentation/hfd_sram.py check
python current_experimentation/hfd_sram.py audit
python current_experimentation/hfd_sram.py benchmark
python current_experimentation/hfd_sram.py profile
```

`check` compiles both stage counts for Ampere sm86 without launching the GPU.
Both compile. The generic offline compilations report the same 12 KiB allocation;
runtime specialization can differ (prior device traces report 24 KiB). Therefore
we do not claim that setting two stages necessarily reduces runtime SRAM use.
The actual profiler resource report is required to test that hypothesis.

`audit` retains the individual GEMM comparisons, masked tails, repeated updates,
initial/trained-checkpoint JVP checks, eight optimizer steps and full batch128
check. No numerical thresholds are relaxed. The full-batch gate remains closed
until completed successfully. All real-data commands require your local GPU.

`benchmark` uses five rotated timing rounds with five methods:

- `reference`: original FP32 HFD.
- `previous`: validated three-accumulator fused v2.
- `twoacc_control`: unchanged two-accumulator kernel, three stages.
- `candidate`: two-accumulator kernel, two stages.
- `adamw`: matched AdamW.

Each uses matched initialization and four resident calibration batches,
batch128/W512/depth32/rank16, three warmup steps and thirty measured steps.
Loading/evaluation are excluded. Warmup/compilation and memory are separately
reported. Existing saved timings are not mixed into these comparisons.

`profile` compares the three HFD variants excluding the original FP32 reference.
`kernel_resources.json` reports registers, shared memory, occupancy estimates
and limiting factors for each. The numerical audit establishes correctness;
this resource report tests the mechanism; the full-step benchmark tests speed.

No GPU runs were launched during implementation. Previous artifacts are
preserved. Source hashes and backend settings are recorded in new artifacts.

## Optional training

```bash
python current_experimentation/hfd_sram.py train
```

This requires a passing audit and measured full-step improvements over both
fused v2 and the unchanged two-accumulator control. The same three-seed,
50-epoch accuracy protocol and ≤5 pp criterion apply. Depth64 remains gated.

Return `audit.json`, `benchmark.json`, `kernel_resources.json`, and
`candidate_profile.txt` from `hfd_sram_results/`, or any `*_failure.json`.
