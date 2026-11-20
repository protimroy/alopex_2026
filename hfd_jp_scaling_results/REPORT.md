# Frozen HFD-JP v1.0 scaling

Final-epoch accuracy; three matched seeds. Gaps are AdamW minus HFD in percentage points.
Minimum threshold: mean gap ≤5 pp. Strong threshold: ≤2 pp. No algorithm selection.

| Case | W | Hidden stages | Status | HFD % | AdamW % | Gap pp |
|---|---:|---:|---|---:|---:|---:|
| canonical | 512 | 7 | complete | 57.79 ± 0.50 | 60.93 ± 0.34 | 3.13 ± 0.17 |
| depth16 | 512 | 16 | complete | 58.33 ± 0.30 | 62.70 ± 0.04 | 4.37 ± 0.33 |
| depth32 | 512 | 32 | incomplete | — | — | — |
| depth64 | 512 | 64 | incomplete | — | — | — |
| width1024 | 1024 | 7 | complete | 58.53 ± 0.07 | 61.54 ± 0.35 | 3.01 ± 0.42 |
| width2048 | 2048 | 7 | complete | 57.96 ± 0.34 | 62.09 ± 0.31 | 4.12 ± 0.03 |
