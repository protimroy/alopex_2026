# ALOPEX-U — STOP, 2026-12-02 UTC

Decision: archive the pre-v0.1 ALOPEX-U campaign without retuning. No orthogonal, nondifferentiable, remaining Phase B runs, or v0.1 release authorized. Frozen source, notebook, thresholds and historical artifacts remain unchanged.

## Evidence provenance

Transcribed from the user's workstation audit in the research conversation. Raw Parquet files and execution log remain on the workstation; this record does not assert independent inspection of their bytes.

- Bundle: results/phase_b/adamw_null/20261202T024734.310773Z-df4464262e (relative to alopex-u).
- Protocol/schema: phase_b_1; version 0.0.1.
- Run git hash: 01c35484f4ed15746c167248d15c0aa723df44d4.
- Embedded source SHA256: 36bd22de598eb84b9e50cb44968c88e6e5886f99873e0424a39d703dcba487d9.
- Notebook SHA256: 277536899cb4e3b9523232d9cecc5be1798a0d55047f46a36b69d28cd37ec269.
- User audit reports expected/recorded hashes match, provenance PASS.
- RTX 3080, CUDA device cuda:0, WSL2, Python 3.10.12, torch 2.12.0+cu130.
- Seeds 11,23,37,53,71; 35 method-seed runs, 375 probe events across five overlay arms; 480 PE each.

## Paired endpoints

| Seed | Known loss | U loss | Relative degradation | AUC effect |
|---:|---:|---:|---:|---:|
| 11 | 0.41118255 | 0.62361604 | 0.51664032 | -0.33953861 |
| 23 | 0.39720893 | 0.60421193 | 0.52114387 | -0.34347039 |
| 37 | 0.43440139 | 0.63819420 | 0.46913480 | -0.33843580 |
| 53 | 0.42394471 | 0.62985927 | 0.48571088 | -0.33040804 |
| 71 | 0.40537474 | 0.61382526 | 0.51421687 | -0.33338295 |

Median degradation 51.421687%; mean 50.136935%; zero of five positive endpoint effects. All five equal-step reported losses match exactly (max discrepancy zero). Known: 240 steps, 240 FE + 240 BE. Overlay: 120 steps, 360 FE + 120 BE. PE is the frozen example-based proxy, not a wall-time/FLOP equivalence.

## Gate

| Requirement | Observed | Decision |
|---|---|---|
| 75 fresh U events, 15/seed | 75 | PASS |
| Zero U acceptances | 0 | PASS |
| No gate-invariant violations | all pass | PASS |
| 480 PE per run | all pass | PASS |
| Median relative degradation <=1% | 51.421687% | FAIL |

## Interpretation

U coefficients, estimator, proposed/applied correction norms and observed verifier deltas are all zero across 75 events. This demonstrates exact reported null cancellation and no actuation, not general verifier calibration. The random arm made 75 nonzero proposals, 20 accepted/applied, 0 false accepts and 18 false rejects by the protocol's same-batch truth labels. The ungated arm applied 75 nominal zero corrections. Memoryless and shuffled arms also had zero coefficients and proposals. Equal reported loss at step 120 and zero corrections strongly support the fixed probe/verification overhead as the source of endpoint harm; they do not prove bitwise parameter identity. This is an economic failure under phase_b_1, not a universal impossibility result or evidence that nonzero hidden gradients cannot be recovered. No comparative inference against unrun methods or regimes is warranted.

## Closure

Original frozen stop rule is binding. Do not change cadence, add adaptive gating or pursue another optimizer variant. A1/A2 remain parked, B-R01 closed independently. Phoenix v2 publication remains a separate outstanding closure commitment. Preserve raw bundle and log; do not overwrite or relabel. Public wording remains pre-v0.1, version 0.0.1. No experimental source changes.
