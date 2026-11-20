# HFD-JP custom CUDA kernels

A separate implementation of the existing three-product split-BF16 transport.
The previous GPU backend, canonical estimator and completed results are unchanged.
No new rank, prior, estimator, optimizer or direction-generation mechanism.

## Kernels

- `ln_split_kernel`: FP32 LayerNorm JVP reduction and high/low BF16 splitting
  in a single row kernel. Avoids writing and rereading a full FP32 normalized
  tangent array and the eager split's subtraction/cast intermediates.
- `weight_split_kernel`: creates both BF16 weight components in one launch.
- `residual_kernel`: sums the three FP32 GEMM outputs, multiplies by the local
  GELU derivative and residual scale, and updates the FP32 tangent bank in one
  launch. Avoids separate full-tensor sum passes.

The high-part conversion uses explicit PTX round-to-nearest BF16, preventing
elimination of the round trip needed to form the low part. FP fusion is disabled
in these kernels. The order of the three-product addition and residual update
matches the previous implementation. Reduction order can still differ.

Dense products continue to use the library Tensor Core kernels with FP32 output.
The three products remain Xh Whᵀ, Xh Wlᵀ and Xl Whᵀ; the low-low term remains
omitted exactly as in the existing approximate numerical backend. The head
projection, priors, local reconstruction and Adam remain FP32. The runtime
forward-only guard is inherited. No oracle is imported by this backend.

Tangent split buffers and all three GEMM output buffers are allocated once and
reused across layers/steps. This removes allocation churn but keeps those buffers
live: peak allocated VRAM must be measured, not assumed to decrease. The
quadratic-in-depth transport work and three GEMM arithmetic counts are unchanged.

Implementation references: Triton's [row reduction tutorial](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)
and [language API](https://triton-lang.org/main/python-api/triton.language.html).

## Commands on the local GPU

```bash
source current_experimentation/.venv/bin/activate
python current_experimentation/hfd_custom.py check
python current_experimentation/hfd_custom.py audit
python current_experimentation/hfd_custom.py benchmark
python current_experimentation/hfd_custom.py profile
```

`check` compiles every custom kernel to Ampere sm86 PTX/cubin without launching
GPU work. This passed during implementation. Compilation is not a numerical
correctness or performance result.

`audit` first runs individual CUDA kernel tests for BF16 rounding, normalization,
indexing, masked tails and residual updates. It then runs the previous JVP and
eight-step optimizer-trajectory audit, including the saved trained depth32
checkpoint if available. All thresholds are unchanged. Failure is recorded and
blocks benchmarking/training. There is no silent fallback to previous kernels.

`benchmark` compares **four** methods in four rotated rounds:

1. Original FP32 HFD.
2. Previous optimized split-BF16 HFD (the measured 2.24× backend).
3. Custom-kernel split-BF16 HFD.
4. Matched AdamW.

Each uses the same initial parameters and four resident calibration batches,
batch128, W512, depth32, rank16. Three warmup and thirty timed full optimizer
steps are used per round. Warmup/compilation time and peak allocated/reserved
memory are recorded. Data loading and evaluation are excluded. No official
test accuracy is used to choose kernels. `profile` compares previous versus
custom backends and writes text summaries and Chrome traces.

Do not modify source files between audit, benchmark and training; identities
include previous and new source hashes, backend settings, PyTorch/Triton versions
and the GPU name. No CUDA work was run while preparing this implementation.

## Optional full quality validation

Only after the custom backend passes the audit and beats the previous GPU
backend in the local benchmark:

```bash
python current_experimentation/hfd_custom.py train
```

The gate enforces both requirements. This reuses the existing three-seed,
50-epoch quality protocol in a separate directory; the ≤5 pp criterion remains.
It does not reopen the depth64 gate or claim accuracy from a speed benchmark.

## Return

- `hfd_custom_results/audit.json`
- `hfd_custom_results/benchmark.json`
- `hfd_custom_results/candidate_profile.txt`
- Any `*_failure.json` if a command fails.
