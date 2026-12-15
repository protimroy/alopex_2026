# ALOPEX 2026 — Research Workspace & Program Status

**Last updated:** December 15, 2026  
**Program status:** Optimizer research closed; ALOPEX-U failed its frozen null economic gate. Preserve evidence and complete outstanding publication commitments. The historical work queue below is retained for context; it is not authorization for new experiments. See the [December 15 audit and errata](docs/AUDIT_ERRATA_2026-12-15.md) for corrected interpretations and the immutable December branch index.

---

## 1. Subproject & Directory Index

| Subproject / Path | Scope | Status | Next Action |
|---|---|---|---|
| [`alopex-u/`](alopex-u/README.md) | Known-gradient + gated black-box residual overlay (`phase_b_1`, 480 PE compute-matched protocol) | **Archived · Pre-v0.1 (`0.0.1`)** — null safety passed (0/75), economic gate failed (+51.42% median degradation) | Preserve [STOP decision](alopex-u/docs/STOP_DECISION_2026-12-02.md) and raw evidence; remaining runs cancelled |
| [`current_experimentation/`](current_experimentation/README.md) | MNIST/CIFAR/AirBench (`v2`–`v70`), char-RNN (`v53`–`v60`), `HFD-JP`, `FS-2T`, and GPU kernel suites | **Closed / Archival** — frozen evidence packaged; no new from-scratch MLP/CNN/RNN runs authorized | Preserve hashes and unit tests (`test_v59_math.py`, `test_v60_math.py`, `hfd_prior_diagnostic.py`) |
| [`black_box_agent_optimization/`](black_box_agent_optimization/README.md) | Sequential POMDP / delayed-cue T-maze (`v1`–`v4`) forward-only policy optimization | **Closed (T-maze line)** — failed cross-seed deterministic gate (final accuracy gate failed despite >99% peak accuracy for each seed across arms; objective/offset and budget confounds) | Keep locked; any future continuous-control or pretrained-adapter test requires a separate preregistered folder |
| [`hfd_prior_diagnostic_results/`](hfd_prior_diagnostic_results/README.md) | Off-policy oracle layerwise Jacobian diagnosis at `W512/D32` (epoch 20, seeds `1519`, `1520`) | **Complete · Published** — isolates input-conditioned Jacobian variation at early stages (`0.998` cos at stage 31 → `0.675` at stage 0) | Retain immutable `prior_diagnosis.json` (`234bf6f53323...`) |
| [`publications/`](publications/README.md) | Immutable release archives (`backprop_free_v1`, `backprop_free_blog_v1`, `backprop_free_review_v2`) | **Frozen** — 778 verification checks passing | Do not modify inner frozen archives; run `verify_review.py` to audit |
| [`animation/`](animation/README.md) | Standalone Python 3.11 / Manim narrated tour of the 1994 feed-forward/recurrent paper | **Complete / Standalone** — deterministic simulator and media build pipeline | Run `uv run pytest` before any narration or scene edits |
| [`docs/`](docs/alopex_master_log.md) | Master research log, April narrowing memo, and cross-domain boundary analysis | **Reference** — updated with November 2026 empirical post-mortem | Consult [`docs/alopex_master_log.md`](docs/alopex_master_log.md) and [`docs/ALOPEX_BIA_BOUNDARY_ANALYSIS.md`](docs/ALOPEX_BIA_BOUNDARY_ANALYSIS.md) |

---

## 2. Settled Empirical Boundaries (Do Not Re-Run)

1. **Directional precision $\neq$ directional coverage:** In the paired 390-step `W512/D7` CIFAR-10 sensor calibration, substituting exact activation JVPs (`Forward-CS`) for finite probes (`FS-2T`) while holding correlative state and actuation fixed changed validation accuracy by `+0.04` and `-1.94` pp (`28.75%` vs `29.70%` mean). The shared C/S normalization clips strongly and basis transport is heuristic, so this comparison does not isolate directional coverage.
2. **Input-conditioned hidden credit breaks shared priors at depth:** `HFD-JP` meets the `<= 5 pp` practical gap criterion on `W512/D7` (`57.79%` vs `60.93%`, `3.13 pp` gap) through `W2048/D7` and `W512/D16`, but crosses `5.16 pp` at `W512/D32` (separate `2.473×` resident-step timing with 16/128 measurement examples and FP16 tangent GEMM operands; not the full-batch FP32 quality run). Even a noise-free oracle `fresh_mean` Jacobian reaches only `0.721` cosine at stage 0 (`0.732` with shared ridge).
3. **Cross-token / cross-example activation priors:** Context-dependent credit can limit shared priors. The earlier numerical MSE ratios lack a located master artifact and are withdrawn pending provenance; the v59 implementation has additional unresolved confounds.
4. **Spatial weight sharing & sparse binary rewards:** Extending CIFAR-10 CNN training (`v70`) from 390 to 1,170 steps widened the first-order gap from `12.80` to `15.79` pp. The v70 configuration used channel-DC-only spatial probes, an extra AdamW forward and unpaired arms. T-maze dense return and final deterministic accuracy diverged; each frozen seed had a >99% peak in at least one arm. Offset-insensitive small-margin credit is a plausible mechanism, not a proven unique cause. Historical q-SNR is not an estimator SNR; SPSA received one eighth the episodes.

---

## 3. Historical Work Queue (Superseded by December STOP Decision)

The following is the previous work queue, preserved for historical context. No new optimizer runs are authorized:

- [ ] **W1 — Decisive 3-notebook `alopex-u` Phase-B triage (GPU, ~20 min):** Flip `EVIDENCE_RUN = True` in `adamw_null`, `adamw_orthogonal`, and `adamw_nondifferentiable` (`5` seeds, `480 PE`) before running the remaining 7 notebooks. Immediately archive `alopex-u` if any predeclared gate in [`alopex-u/docs/alopex_u_v0_1.md`](alopex-u/docs/alopex_u_v0_1.md) fails.
- [ ] **W2 — Fix ambient innovation before any `SPSA-Alopex-LPS` prototype:** Never feed an in-span projection $\hat g_{d,b} = P_b \hat g_{r,b}$ directly into Oja's rule ($P_b y_b y_b^\top - P_b(y_b y_b^\top) \equiv 0$). Require at least one orthogonal ambient exploration probe $u_\perp \perp \operatorname{col}(P_b)$ per basis-update step (documented in [`docs/alopex_master_log.md`](docs/alopex_master_log.md)).
- [ ] **W3 — Optional companion boundary note:** If publishing the black-box agent findings separately, format [`docs/ALOPEX_BIA_BOUNDARY_ANALYSIS.md`](docs/ALOPEX_BIA_BOUNDARY_ANALYSIS.md) with its locked `v1`–`v4` CSV artifacts without reopening T-maze tuning.
- [ ] **W4 — Repository hygiene:** Keep `.env` untracked, preserve `*:Zone.Identifier` exclusions, and leave all `hfd_*_results/` and `publications/` hashes untouched.
