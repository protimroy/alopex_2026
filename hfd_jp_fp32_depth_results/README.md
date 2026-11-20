# HFD-JP v1.0 — FP32 tangent depth validation

This is a numerical variant of the frozen estimator, not an unchanged-precision
replication. The existing canonical and BF16 scaling artifacts remain untouched.
Only tangent dtype changes to FP32; TF32 is explicitly disabled for both methods.
Rank stays 16, prior correction stays false, prior rate stays 1, and the same
50-epoch protocol, batch 128, seeds 1523–1525, LR .001 and matched AdamW apply.
The original training loop is reused. The wrapper hash is recorded with the
canonical and scaling source hashes in every run identity.

The supplied assessment agrees with the saved three-seed results: mean gaps
are 3.13 pp (W512/L7), 3.01 pp (W1024/L7), 4.12 pp (W2048/L7), and 4.37 pp
(W512/L16). These support fixed-rank width scaling on this dataset and model
family, not AdamW parity or an asymptotic constant-rank guarantee.

BF16 depth32 and depth64 audits had maximum relative errors 1.221% and 1.740%
and therefore blocked training. No optimization result exists at either depth.
High directional cosine alone does not prove the remaining errors are harmless.

## Run locally, in order

```bash
source current_experimentation/.venv/bin/activate
python current_experimentation/hfd_jp_fp32_depth.py check
python current_experimentation/hfd_jp_fp32_depth.py audit --cases depth32
python current_experimentation/hfd_jp_fp32_depth.py preflight --cases depth32
python current_experimentation/hfd_jp_fp32_depth.py run --cases depth32
python current_experimentation/hfd_jp_fp32_depth.py report
```

Read the depth32 report. If the completed three-seed mean gap is ≤5 pp:

```bash
python current_experimentation/hfd_jp_fp32_depth.py audit --cases depth64
python current_experimentation/hfd_jp_fp32_depth.py preflight --cases depth64
python current_experimentation/hfd_jp_fp32_depth.py run --cases depth64
python current_experimentation/hfd_jp_fp32_depth.py report
```

Depth64 training enforces this gate automatically. It does not relax the
criterion, select a seed, retune the estimator, or use a best-test epoch.
All real-data work requires the local CUDA GPU. Only `check` uses tiny CPU models.
No GPU work was launched when preparing these files.

## Numerical and resource gates

Each audit compares BF16 and FP32 against the reverse-mode diagnostic on the
same calibration-training batch of eight and identically initialized weights.
It records the batch hash and both complete per-layer audits. The original gate
is retained: every layer must have cosine >.999 and relative error <.01 for FP32
training to proceed. An additional <1e-4 flag reports whether FP32 agreement is
close to FP32 numerical precision; it is not a newly relaxed training threshold.
A successful paired audit can isolate precision-related error for that batch.
It cannot conclusively exclude other credit problems or errors later in training.
Oracle imports are confined to diagnostic execution; genuine HFD uses the
canonical forward-only runtime guard.

Preflight measures full batch 128 without automatic batch/rank reduction.
FP32 may increase both runtime and memory, and tangent work remains quadratic
in depth in this implementation. Compute-only time estimates exclude data
loading and evaluation. OOM and failed audits are recorded separately from
accuracy outcomes. Existing complete compatible runs are skipped; interrupted
training restarts from initialization, preserving the progress file.

## Return this file

`hfd_jp_fp32_depth_results/hfd_jp_scaling_results.json`

It includes the numerical variant definition, precision audits, resource
measurements, paired per-seed results and curves. `REPORT.md` is the readable
summary. Missing three-seed results stay incomplete. Historical canonical
accuracy is a BF16 reference, not a newly matched FP32 depth7 control.
