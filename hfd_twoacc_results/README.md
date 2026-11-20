# HFD-JP two-accumulator kernel experiment

This changes only the accumulation structure of the validated fused-v2 GEMM.
The fixed tile remains 32×64×32, with four warps, three stages and FP fusion
outside Tensor Core operations disabled. No tile tuning, new pipeline, CUDA
Graphs, estimator change, rank increase or optimizer change is combined here.
All validated source files and results remain unchanged.

Previously three independent FP32 tiles accumulated:

```
main = sum_k(Xh_k Wh_kᵀ)
correction1 = sum_k(Xh_k Wl_kᵀ)
correction2 = sum_k(Xl_k Wh_kᵀ)
delta = (main + correction1) + correction2
```

The new kernel retains one main tile and one correction tile. At each K tile:

```
main = dot(Xh_k, Wh_kᵀ, main)
correction = dot(Xh_k, Wl_kᵀ, correction)
correction = dot(Xl_k, Wh_kᵀ, correction)
```

The epilogue uses `main + correction`. This is the same real-arithmetic
expression but changes floating-point reduction order. It is not asserted to
be bitwise identical, unbiased, or automatically interchangeable for 50 epochs.
The existing numerical audit and original accuracy criterion remain in force.

Accumulator tile storage drops from three tiles to two. Total register count
need not fall by one-third, and occupancy need not improve: the validated
kernel is also shared-memory limited. The three matrix products, BF16 splitting,
FP32 persistent tangent bank, direction RNG, predictor ordering, local gradient
reconstruction and reference Adam actuator are unchanged. Runtime forward-only
guards remain active.

## Local commands

```bash
source current_experimentation/.venv/bin/activate
python current_experimentation/hfd_twoacc.py check
python current_experimentation/hfd_twoacc.py audit
python current_experimentation/hfd_twoacc.py benchmark
python current_experimentation/hfd_twoacc.py profile
```

`check` compiles for Ampere sm86 and verifies Tensor Core instructions in PTX.
This passed during implementation. CPU interpreter tests also passed for masked
tiles and repeated updates using quantized FP32 operand storage. Neither is a
CUDA numerical or performance result; all other commands require the local GPU.

`audit` compares individual GEMMs against the three-product library computation,
then checks initial and saved trained-checkpoint JVPs, eight optimizer steps,
and full batch128 JVPs. The full-batch gate stays closed until that audit completes.
All previous thresholds remain: per-layer JVP relative error <.001 and cosine
>.9999, gradient/prior error <.01 and update/displacement error <.02. Individual
GEMM comparisons require relative error <1e-4.

`benchmark` freshly compares original FP32 HFD, **validated three-accumulator
fused v2**, this two-accumulator candidate, and AdamW. The four rotated rounds,
matched initialization, resident calibration batches and full optimizer-step
timings are unchanged. Compilation/warmup and memory are reported separately.
Data loading and evaluation are excluded. No official-test accuracy is used.

`profile` compares fused v2 and this candidate and additionally writes
`kernel_resources.json`, containing profiler-reported registers/thread, shared
memory/block, occupancy estimates, limiting factors and kernel time. The intent
is to test both the speed hypothesis and the register-pressure explanation.
An occupancy estimate is not a measurement of achieved SM utilization.

No GPU experiment was launched while preparing these files. Source hashes and
backend settings are included in all artifacts. Do not change source files
between audit, benchmark and training.

## Optional full quality validation

Only after a passing audit and a measured speedup over fused v2:

```bash
python current_experimentation/hfd_twoacc.py train
```

These gates are enforced. Training retains the original three seeds, 50 epochs,
rank16 and ≤5 pp criterion. It does not reopen depth64 or erase the original
FP32 depth32 miss. Interrupted seeds restart as in the reference runner.

Return these files from `hfd_twoacc_results/`:

- `audit.json`
- `benchmark.json`
- `kernel_resources.json`
- `candidate_profile.txt`
- Any `*_failure.json` if a command fails.
