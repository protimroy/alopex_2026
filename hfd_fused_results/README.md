# HFD-JP fused GEMM backend (v2)

The last profile places approximately 56% of CUDA operator time in matrix
multiplication and 25% in the separate residual kernel. This backend targets
both by computing the three BF16 products in a single tiled Tensor Core kernel
and applying the FP32 residual update before writing the output.

The products use independent FP32 accumulators:

```
p0 = Xh Whᵀ
p1 = Xh Wlᵀ
p2 = Xl Whᵀ
tangent += (((p0 + p1) + p2) * GELU_derivative) * residual_scale
```

Each output tile owns its tangent elements. Inputs to the GEMM are separate
high/low buffers, so updating the tangent bank cannot corrupt another tile's
matrix inputs. No atomics or reverse transport are used. The reduction order
inside GEMM may differ from the library, so numerical equality is audited.

The three FP32 product buffers and separate residual pass are removed. At
W512/L32/B128/r16, their nominal live storage was about 372 MiB. This is an
analytic scratch-buffer reduction, not a measured peak-VRAM reduction. High/low
buffers, FP32 tangent state and the normalization/weight split kernels remain.
The algorithm, rank, direction generation, predictor, local reconstruction and
Adam actuator are unchanged. Three matrix products' arithmetic and quadratic
depth complexity remain; performance is not guaranteed from kernel fusion alone.

A fixed 32×64×32 tile, four warps and three pipeline stages are used. No test-set
or estimator search. Compilation for sm86 succeeds and the generated PTX contains
Tensor Core MMA instructions. Runtime CUDA correctness and speed require the
local commands below. See Triton's [matrix multiplication tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)
for tiled GEMM and epilogue fusion.

## Run locally

```bash
source current_experimentation/.venv/bin/activate
python current_experimentation/hfd_fused.py check
python current_experimentation/hfd_fused.py audit
python current_experimentation/hfd_fused.py benchmark
python current_experimentation/hfd_fused.py profile
```

`check` compiles kernels without launching the GPU. `audit` tests the existing
split kernels plus fused GEMM on masked row/column tiles and repeated in-place
updates. It then reuses the FP32 reference audit at initialization, a trained
checkpoint if available, and eight evolving optimizer steps. It also compares
full batch128 JVPs. The numerical thresholds are unchanged; benchmark execution
requires all stages to pass. A failure in the full-batch audit leaves the audit
gate closed, including an OOM.

`benchmark` uses the established four-round rotated full-step protocol. Here
**previous means custom-kernel v1**, the validated 92.3 ms backend, rather than
the earlier 145.9 ms implementation. Reference is original FP32 HFD. Candidate
is this fused GEMM backend. AdamW is also measured. Timings are freshly measured
on identical initial weights and resident calibration batches; old timings
are not spliced into the new comparison. Loading/evaluation are excluded,
while warmup/compilation and allocated/reserved memory are separately recorded.

`profile` compares custom v1 against fused v2. All real-data commands require
the local GPU. Existing files and results are unchanged. New artifacts go to
`hfd_fused_results`; all previous and new source hashes enter provenance.

## Quality validation, only after a measured additional speedup

```bash
python current_experimentation/hfd_fused.py train
```

The command requires a passing audit and a speedup over custom v1. It retains
the three-seed 50-epoch protocol and the original accuracy criterion, and does
not reopen the depth64 gate. Benchmark speed is not a full-training accuracy
claim. Interrupted seeds restart from initialization as in the original runner.

Return `hfd_fused_results/audit.json`, `benchmark.json` and
`candidate_profile.txt`, or any `*_failure.json` if a command fails.
