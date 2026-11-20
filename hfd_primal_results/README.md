# Current revision: native special functions, fused epilogue

Both earlier candidates failed the unchanged trajectory gate at step 2. The
activation-only revision had update error 0.00239915 and parameter error
2.39007e-5. Local activation and derivative differences were about one FP32 ULP;
those measurements do not isolate the amplification mechanism.

The current revision retains native PyTorch GELU and the original erf/exp and
scaled-exponential terms, fusing only the derivative epilogue and residual add.
Normalization remains native. CUDA activation tests now require exact output
and derivative equality, followed by the unchanged trajectory thresholds.
AdamW receives the same candidate forward path, while its original graph
implementation remains a benchmark control. No speedup is claimed yet.

Run check, audit, benchmark, profile with && as documented below. Older revision
descriptions below are retained as experiment history, not current behavior.

---

# Revision after the failed combined-fusion audit

The original combined activation/normalization candidate failed at HFD step 2:
update relative error 0.00246089 (limit 0.002), parameter relative error
2.45158e-5 (limit 1e-5). It is not approved for benchmarking or training.

The revised candidate retains each optimizer's original normalization path and
fuses activation/derivative/residual only. It also uses reciprocal multiplication
for the derivative's scalar divisions to better match eager CUDA arithmetic.
This is an isolation experiment, not a confirmed diagnosis of the entire error.
Both thresholds remain unchanged. A new standalone CUDA activation audit records
output and derivative errors before the existing full-depth trajectory checks.
Normalization kernels remain in the module for reference but are not used by
this candidate or the matched AdamW model. Source identity has changed; rerun audit.

Use a fail-fast command chain so benchmarks only run after a successful audit:

```bash
python current_experimentation/hfd_primal.py check &&
python current_experimentation/hfd_primal.py audit &&
python current_experimentation/hfd_primal.py benchmark &&
python current_experimentation/hfd_primal.py profile
```

The following describes the original combined-fusion experiment and its shared
benchmark/audit protocol; normalization fusion is disabled in this revision.

---

# Fused primal/cache experiment

Run on the local CUDA GPU, from the repository root:

```bash
python current_experimentation/hfd_primal.py check
python current_experimentation/hfd_primal.py audit
python current_experimentation/hfd_primal.py benchmark
python current_experimentation/hfd_primal.py profile
```

This experiment preserves the batched HFD estimator, rank 16, sample size 16,
eta=1, FP32 primal/cache/state policy, FP16 tangent GEMM operands, and existing
transport/optimizer kernels. It replaces multi-kernel primal computations with:

- one GELU + GELU derivative + optional residual-add kernel;
- one rowwise normalization kernel producing normalized values and inverse std.

The kernels reuse intermediates in registers; no estimator change is intended.
Reduction order and floating-point rounding can differ, so numerical equivalence
is audited rather than assumed. Existing files and source-hashed results are
untouched. The existing batched audit, tile configuration, and trained depth-32
checkpoint are required.

`hfd_primal_core.py` has no reverse-mode credit path. Its HFD optimizer inherits
the established forward-only runtime guard. Reverse-mode implementations are
isolated in `hfd_primal_adamw.py` and used only by the matched AdamW control.
That control uses the same forward kernels and explicit GELU/residual and
normalization backward kernels, preserving ordinary differentiable training.

`check` runs CPU cache emulation and offline sm86 compilation for forward and
backward kernels. It does not execute or validate CUDA kernels.

`audit` checks full-depth CUDA caches and AdamW parameter gradients, then 25-step
HFD and AdamW graph trajectories at initialization and trained weights. The HFD
harness also checks capture state restoration and identical direction/sample
streams across queue refills. Thresholds: cache and AdamW raw gradients 1e-4
relative error; trajectory updates .002; parameters 1e-5; moments and HFD
priors/logits .001. Failed audits block benchmarks. These short checks do not
establish full-training accuracy parity.

`benchmark` rotates four methods across four repeats, 512 timed steps each:
original batched HFD, fused-primal HFD, original graph/fused AdamW, and
fused-primal graph/fused AdamW. Data are GPU-resident; warmup/capture are excluded
and reported separately. The success gate is at least 10% HFD time reduction.
The competitiveness ratio uses the faster AdamW median, so optimizing AdamW
can move the 2x target. Initialization hashes must match.

`profile` records 16 complete candidate HFD steps including queue refills.
Inspect `audit.json`, `benchmark.json`, and `kernel_profile.json`. Do not adopt
this backend for final training solely on an assumed kernel speedup.
