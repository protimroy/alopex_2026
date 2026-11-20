# HFD-JP v1.0: FP32 tangent depth validation

Numerical variant: FP32 tangents; TF32 disabled for both methods. Canonical reference used BF16.
Estimator, rank, optimizer, seeds and schedule are unchanged.

Final-epoch accuracy; three matched seeds. Gaps are AdamW minus HFD in percentage points.
Minimum threshold: mean gap ≤5 pp. Strong threshold: ≤2 pp. No algorithm selection.

| Case | W | Hidden stages | Status | HFD % | AdamW % | Gap pp |
|---|---:|---:|---|---:|---:|---:|
| canonical | 512 | 7 | complete | 57.79 ± 0.50 | 60.93 ± 0.34 | 3.13 ± 0.17 |
| depth32 | 512 | 32 | complete | 58.00 ± 0.63 | 63.16 ± 0.19 | 5.16 ± 0.54 |
| depth64 | 512 | 64 | incomplete | — | — | — |
