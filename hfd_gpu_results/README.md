# HFD-JP GPU backend

This implements a systems optimization of the frozen rank-16 predictor, with
separate results and no edits to the canonical or completed scaling modules.
It targets W512, depth32, batch128. It does not reopen the depth64 gate or tune
on the official test set. No GPU speedup is claimed until locally measured.

## Changes

1. Store tangents as [channels, batch, width]. A growing prefix is contiguous
   for matrix multiplication. Reuse one FP32 bank and inject channels in place,
   removing the reference's per-layer concatenation of the growing bank.
2. Compile layer-normalization JVP reductions and residual accumulation into
   pointwise/reduction kernels. Mark the changing channel dimension dynamic;
   compilation failures are explicit, not silently timed as eager execution.
3. Provide `split_bf16` transport for Tensor Core matrix products while keeping
   tangent state, normalization, residual additions, GEMM outputs, the head
   projection, local parameter reconstruction, priors and Adam state FP32.
4. Keep `--mode fp32` as the layout/kernel-only control and `--eager` as the
   pointwise compilation ablation. Both have separate output directories.

For each tangent matrix X and residual weight A, compute:

```
Xh = BF16(X); Xl = BF16(X - FP32(Xh))
Ah = BF16(A); Al = BF16(A - FP32(Ah))
X Aᵀ ≈ FP32_GEMM(Xh, Ahᵀ)
      + FP32_GEMM(Xh, Alᵀ)
      + FP32_GEMM(Xl, Ahᵀ)
```

Each GEMM uses BF16 operands and **FP32 output**, rather than casting a rounded
BF16 output afterward. The low-low term and residual representation error are
omitted: this is a numerical approximation, not exact FP32 arithmetic or an
unbiased estimator claim. Actual accuracy is measured, not assumed. TF32 and
BF16 reduced-precision reductions are disabled explicitly. Split weights are
recomputed from current parameters, so no stale weight cache enters training.

This retains the frozen predictor, direction RNG, old-prior decode ordering,
local credit reconstruction, actuator and runtime reverse-mode guard.
It does not change forward rank or infer credit through a reverse traversal.

The transport's O(B r W² L²) cost remains. The split backend uses three dense
products per residual tangent projection, trading more arithmetic for faster
arithmetic on suitable GPUs. Width/depth asymptotic scaling is not solved by
these kernel changes. The dense Hadamard direction generator is also unchanged.

## Run locally

From the repository root:

```bash
source current_experimentation/.venv/bin/activate
python current_experimentation/hfd_gpu.py check
python current_experimentation/hfd_gpu.py audit
python current_experimentation/hfd_gpu.py benchmark
python current_experimentation/hfd_gpu.py profile
```

`check` runs eager CPU numerical emulation of both backends, short parameter
trajectories, and a compiled CPU regression. It is not a CUDA kernel test. All other commands require your local
CUDA GPU; there is no CPU timing fallback. PyTorch must support CUDA
`torch.mm(..., out_dtype=torch.float32)` for BF16 inputs (the installed environment
has this API). Unsupported kernels or compilation errors produce failure JSON.
See the [PyTorch mm API](https://docs.pytorch.org/docs/main/generated/torch.mm.html)
and [compiler documentation](https://docs.pytorch.org/docs/stable/generated/torch.compile).

The audit uses calibration-training data only. It compares every layer's full
rank16-by-output10 JVP channels against the audited FP32 reference, at
initialization and at the existing seed1523 depth32 final checkpoint if present.
Eight evolving optimizer steps also compare parameter gradients, priors, Adam
updates and accumulated parameter displacement. Gates: JVP relative error <.001,
cosine >.9999, gradient/prior relative error <.01, update/displacement relative
error <.02. The reference is itself forward-only; this tool imports no oracle.
This sampled audit cannot prove unchanged 50-epoch accuracy.

The benchmark measures batch128 full optimizer steps, not just GEMM throughput.
It uses four resident calibration batches, three warmup steps, twenty timed
steps per method, and three rounds with rotated method order. Models are reset
for each timing round; methods use matched initial weights and batches. It
reports median step time, examples/sec, peak allocated/reserved VRAM, warmup
(including initial compilation), speedup over original FP32 HFD and cost versus
AdamW. Data loading and evaluation are excluded. Warmup times and profiler
traces expose costs that are excluded from steady-state timing.

## Isolate the speedup components

Optional controlled comparisons (no estimator search):

```bash
python current_experimentation/hfd_gpu.py audit --mode fp32
python current_experimentation/hfd_gpu.py benchmark --mode fp32
python current_experimentation/hfd_gpu.py audit --eager
python current_experimentation/hfd_gpu.py benchmark --eager
```

Do not change source files between the audit, benchmark and training. Source
hashes and backend settings are checked at each gate. Runtime failures are
recorded as failures; they do not trigger a silent precision fallback.

## Optional quality revalidation after a measured speedup

```bash
python current_experimentation/hfd_gpu.py train
```

This requires a compatible passing numerical audit and a benchmark speedup >1.
It runs three matched 50-epoch HFD/AdamW pairs in the separate backend directory.
The original ≤5 pp quality criterion remains. No success is claimed from a
speedup alone, and the original FP32 depth32 miss remains part of the record.
The CPU/GPU precision policy and backend are recorded in the final result.
Interrupted seeds restart from initialization, as in the original runner.

## Files to return first

- `hfd_gpu_results/split_bf16_compiled/audit.json`
- `hfd_gpu_results/split_bf16_compiled/benchmark.json`
- `hfd_gpu_results/split_bf16_compiled/candidate_profile.txt`
- Any `*_failure.json` if a command fails.

Chrome traces are saved beside the text profiles. Keep them locally unless
needed for investigating a specific kernel or launch bottleneck.

## Local implementation checks

Eager CPU checks passed for the new layout and the split-product approximation,
including short optimizer trajectories. A compiled CPU regression also checks
the transport. An initial attempt to compile the BF16 high/low split exceeded
the numerical gate in CPU emulation (about .16% JVP relative error). The final
implementation leaves the quantization split eager, forcing BF16 rounding to
materialize before forming the low component. Compilation is restricted to
normalization and residual accumulation. This rejected implementation is not
used by the GPU backend. CUDA numerical behavior must still pass the local audit.
