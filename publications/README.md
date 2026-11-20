# Frozen Publication Bundles (`publications/`)

All directories and `.zip` archives beneath `publications/` are **immutable release records** feeding the public research articles. Do not edit files inside any extracted bundle or replace `.sha256` sidecars.

## Bundle inventory

| Bundle | Role | Verification command |
|---|---|---|
| [`backprop_free_v1/`](backprop_free_v1/README.md) & `backprop_free_v1.zip` | Frozen `HFD-JP v1.0`, `FS-2T`, GPU systems chain, and historical `v70` CNN evidence | `python backprop_free_v1/reproduce.py verify` |
| [`backprop_free_review_v1/`](backprop_free_review_v1/) & `backprop_free_review_v1.zip` | First statistical and hash audit | Retained for revision history |
| [`backprop_free_review_v2/`](backprop_free_review_v2/README.md) & `backprop_free_review_v2.zip` | Corrected lineage audit (`778` checks + `224` workspace consistency matches) and future-work contracts | `cd backprop_free_review_v2 && python verify_review.py` |
| [`backprop_free_blog_v1/`](backprop_free_blog_v1/README.md) & `backprop_free_blog_v1.zip` | Blog release entry point combining `backprop_free_v1.zip`, `narrative_verified.zip`, and `VERIFIED_REPORT.md` | Checked by the downstream `alopex_article` publication pipeline |
| `narrative_validation_r1_manual.zip` | Paired `Forward-CS` vs `FS-2T` sensor-substitution calibration, final depth-32 rerun, and corrected `5.203 ms` vs `2.104 ms` resident-step benchmark | Extracted in `../experiments/narrative_validation_20260908_r1/` |

## Maintenance checklist

- [x] Verify all `.sha256` sidecars and inner manifests.
- [x] Propagate `W512/D32` layerwise oracle prior diagnosis (`../hfd_prior_diagnostic_results/prior_diagnosis.json`) and `v70` CNN horizon ladder to the companion `alopex_article` and `pro-log` repositories.
- [ ] Keep all archives read-only; if `alopex-u` (`../alopex-u/`) completes its 5-seed `phase_b_1` campaign, package it as a separate `alopex_u_v0_1/` bundle rather than mutating `backprop_free_*`.
