# Revision: sequential rows preserve the reduction layout

The original 2D grouped tile failed exactness at M=256: 10 of 131072 FP16
outputs differed, relative error 1.91099e-6. No benchmark was approved.

The revised kernel loops over four rows per CTA using the original 1D row
reduction with four warps. This aims to reduce CTA count without changing
reduction layout. The exact FP16 gate and trajectory limits remain unchanged.
GPU exactness and performance still require validation; sequential row work
may offset any scheduling savings. Run the same fail-fast command chain below.

The original experiment description follows for context; four rows are now
processed sequentially rather than as a 2D tile.

---

# Four-row tangent normalization

Run on the local GPU:

```bash
python current_experimentation/hfd_normgroup.py check &&
python current_experimentation/hfd_normgroup.py audit &&
python current_experimentation/hfd_normgroup.py benchmark &&
python current_experimentation/hfd_normgroup.py profile
```

The latest primal profile attributes roughly 9.8% of summed kernel time to
one-row-per-CTA tangent normalization. This experiment groups four rows into
one CTA with four warps, aiming to reduce CTA scheduling overhead. It preserves
all matrix products, tangent directions, sampled examples, prior learning,
FP16 normalized scratch, and FP32 tangent state. It builds on the audited native
special-function primal backend. Existing sources and results remain unchanged.

`check` verifies source provenance and compiles the kernel for sm86 without
running CUDA. `audit` first requires exact FP16 output equality against the
original kernel at every active-bank row count (256 through 7936), plus a masked
tail case. Different parallel reduction layouts may change rounding; failure
blocks the candidate rather than allowing an unmeasured precision change.
Then the existing 25-step trajectory audit runs at initialization and trained
weights, including capture restoration and direction/sample queue refills.
Existing trajectory thresholds are unchanged. Full training equivalence is not
established by these short tests.

The benchmark uses the same four-method rotating protocol as the primal
experiment: old/new HFD and original/new-primal graph AdamW. AdamW implementations
are unchanged and already audited by the parent experiment. The reported ratio
uses the faster AdamW median. Warmup is excluded; inputs are GPU-resident.
The fixed target for this bounded optimization is a 5% complete-step reduction.
The inherited benchmark also retains its 10% indicator for transparency.

Read `audit.json`, `benchmark.json`, and `kernel_profile.json`. No accuracy or
speed improvement is assumed before local validation. This optimization alone
is not expected to guarantee reaching 2x AdamW.
