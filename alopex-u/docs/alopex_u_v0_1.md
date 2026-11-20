# ALOPEX-U v0.1 milestone status

**Status: not yet complete.** The installable package is version `0.0.1` and
the qualifying evidence protocol is `phase_b_1`. Passing unit tests or a smoke
run demonstrates software behavior only. The v0.1 label is reserved for a
completed five-seed campaign that satisfies every predeclared threshold below.

The detailed, auditable specification is in the
[Phase B protocol](phase_b_protocol.md). Existing notebooks and results are
preserved Phase-A mechanics artifacts; they are not qualifying evidence for
this milestone.

## Definition of Done

The exact numerical thresholds in this section are predeclared before the
qualifying runs. A failed or inconclusive criterion remains failed or
inconclusive; it is not repaired by selecting steps, seeds, or regimes after
inspection.

All of the following must hold:

1. **Null safety:** gated ALOPEX-U has exactly 0 acceptances across the 75
   fresh null-regime probe events (15 events x 5 seeds), with no gate-invariant
   violations.
2. **No material compute-matched harm:** in every regime, the median
   compute-endpoint relative degradation of ALOPEX-U versus the corresponding
   known-gradient baseline is no greater than 1% at 480 PE. Relative
   degradation is
   `(u_compute_loss - known_compute_loss) / abs(known_compute_loss)`; negative
   values are improvements.
3. **Estimator recovery:** each of the five AdamW-orthogonal seed-level median
   estimator/gap cosines is positive, and the median of the five AdamW-medium
   seed-level median cosines is positive.
4. **Compute-matched benefit:** at least one of AdamW `orthogonal`, `medium`, or
   genuine `conflict` has a positive compute-endpoint effect in all five seeds
   and a positive median normalized-LOCF AUC effect. Endpoint effect is
   `known_compute_loss - u_compute_loss`, so positive favors ALOPEX-U.
5. **Same-step gap closure:** the five-seed median same-step gap closure is
   positive in both AdamW-medium and AdamW-orthogonal, and is at least `0.20`
   in AdamW-orthogonal.
6. **Controls:** in both AdamW-medium and AdamW-orthogonal, `random_control` and
   `shuffled_residual` each have lower true-improvement yield than `alopex_u`.
7. **Muon transfer:** Muon-orthogonal has positive five-seed median recovery
   and positive five-seed median same-step gap closure.

Until all criteria above have qualifying five-seed evidence under
`protocol_id = schema_version = phase_b_1`, public wording must remain
"pre-v0.1", and the package version remains `0.0.1`.

## Execution Checklist (November 2026)

- [x] `phase_b_1` protocol, disjoint pools, BLAKE2b RNG streams, and `PE` compute ledger implemented and unit-tested.
- [x] Ten standalone notebooks generated and hash-locked in `experiments/phase_b/manifest.json`.
- [x] Single-seed (`seed=11`, `8` base steps) CPU smoke bundles verified across all ten experiments.
- [ ] **Triage Gate (`EVIDENCE_RUN = True`, 5 seeds, 480 PE):** Run `adamw_null`, `adamw_orthogonal`, and `adamw_nondifferentiable`. Abort and archive as a bounded negative result if Criterion 1, 2, 3, or 5 fails on these primary checks.
- [ ] **Full Qualifying Matrix:** Run remaining seven experiments (`adamw_small`, `adamw_medium`, `adamw_strong`, `adamw_conflict`, `adamw_noisy`, `muon_medium`, `muon_orthogonal`) and run `evaluate_v0_1_definition` across all 345 method-seed runs.
