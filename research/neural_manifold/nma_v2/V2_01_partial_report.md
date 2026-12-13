# V2-01 — Value-only transport sufficiency pilot (2026-12-13)

Decision: FAIL first-seed necessary sufficiency gate; do not promote or tune the value-only learned candidate. Preserve V1 RC1 and P0. Six unique completed runs, not 24: parallel attempt timed out after three full-exact controls; single-seed comparisons completed separately. Learned/shuffled training not executed. Original P0 source recovered from P0/D1 library archives; SHA256 eda4b298357e99f98512ed3f3da03061c738f06ef5a03eff55f0f35430e7bc74 matches both copies. No V1 changes.

Protocol: original 16,640 parameter two-block model, rank16, batch64, 600 updates, fixed Bia actuation and head SGD, exact terminal credit in every arm. Seeds 452010–452012; evaluation seed 918275 (2048 examples). Proposed necessary gate: exact query + exact value context within 5 percentage points of full exact for every seed. Planned learned/shuffled gate not assessed.

| Seed | Arm | CE | Accuracy |
|---|---|---:|---:|
| 452010 | Full exact | 0 | 100% |
| 452010 | Exact query | .841023 | 65.7715% |
| 452010 | Passive query | .955813 | 60.3027% |
| 452010 | Exact query + exact value pathway | .906444 | 62.3535% |
| 452011 | Full exact | 0 | 100% |
| 452012 | Full exact | 0 | 100% |

All paired initialization hashes match; no duplicates. Forward decomposition exactly matches original forward outputs on initial batches for three seeds; context credit = value + key-score derivative paths with maximum relative error 2.03e-7. Exact-query+value trajectory context cosine .9561 -> .1832, norm ratio .9576 -> .2577, steps 0/599. On full-exact trajectory, value-only cosine temporarily fell to .2831 at step199 then recovered; trajectory dependence matters. First seed misses necessary gate by 37.65 pp; not a population estimate.

Interpretation: value-token positions are not the value derivative pathway. Omitted score-path information can dominate context credit. Next decision: test economical approximations of value plus score transport against exact projected credit on shared states, before learning new feature maps or changing actuation. No claim of fully correlative Transformer, novel algorithm, or compute advantage; exact diagnostic work inflates timing. No independent final test or learned candidate assessment. Local bundle contains original P0 source, new experiment, verification, protocol and raw outputs; this GitHub commit is the decision report only.