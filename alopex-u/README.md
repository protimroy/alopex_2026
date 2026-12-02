# ALOPEX-U

**Archived — frozen Phase B null gate failed (2026-12-02 UTC).** Zero of 75 gated proposals accepted, but median compute-matched degradation was 51.421687% against the predeclared 1% limit. See [STOP decision](docs/STOP_DECISION_2026-12-02.md). Remaining experiments cancelled; no v0.1 release. Historical protocol and execution queue below are retained for reproducibility, not authorization.

ALOPEX-U is a pre-v0.1 research package for testing whether scalar evaluations
can recover a useful correction to an exact but deliberately incomplete base
gradient. The base optimizer receives only
`grad(L_known)`; the residual channel may evaluate, but may not differentiate,
`J = L_known + lambda * L_hidden`.

The package version is **0.0.1**. The public v0.1 milestone is not complete and
no experimental win is claimed. Phase B is the evidence campaign that decides
whether the project meets the predeclared v0.1 Definition of Done.

## Phase B evidence protocol

Both the protocol identifier and output schema identifier are `phase_b_1`.
The qualifying campaign contains ten experiments:

| Experiment | Optimizer | Regime | Role | Auxiliary weight |
| --- | --- | --- | --- | ---: |
| `adamw_null` | AdamW | null | negative control | 0.00 |
| `adamw_small` | AdamW | small | supporting | 0.05 |
| `adamw_medium` | AdamW | medium | secondary | 0.25 |
| `adamw_strong` | AdamW | strong | supporting | 1.00 |
| `adamw_orthogonal` | AdamW | orthogonal | primary | 0.25 |
| `adamw_conflict` | AdamW | conflict | secondary | 0.50 |
| `adamw_noisy` | AdamW | noisy | robustness | 0.25 |
| `adamw_nondifferentiable` | AdamW | nondifferentiable | robustness | 0.25 |
| `muon_medium` | Muon | medium | secondary | 0.25 |
| `muon_orthogonal` | Muon | orthogonal | replication | 0.25 |

The qualifying standalone notebooks live under
[`experiments/phase_b/notebooks`](experiments/phase_b/notebooks). They default
to `EVIDENCE_RUN = False`; changing that single selector to `True` chooses the
untouched five-seed configuration. Generate or audit them with:

```bash
uv run python scripts/build_phase_b_notebooks.py
```

The evidence configuration uses seeds `11, 23, 37, 53, 71`, 120 overlay base
steps, six antithetic directions every eight steps, and an exactly matched
480-pass-equivalent budget. A smoke configuration uses one seed and one probe
only to check execution. Smoke output is not milestone evidence.

See the [Phase B protocol](docs/phase_b_protocol.md) for the estimator, gate,
controls, exact compute definitions, seed-level inference, and output bundle.
See [v0.1 milestone status](docs/alopex_u_v0_1.md) for the predeclared decision
rule.

## Preserved Phase-A artifacts

The existing files in [`experiments/notebooks`](experiments/notebooks) and any
existing result files are preserved **Phase-A mechanics artifacts**. They are
useful for mathematical validation, standalone implementation inspection, and
historical continuity. They do not implement the `phase_b_1` qualifying
protocol and must not be cited as Phase-B evidence or proof that v0.1 is done.

In particular, names such as `aligned`, `conflicting`, and
`10_muon_overlay_medium_gap_mnist.ipynb` belong to that preserved Phase-A set.
The Phase-B experiment matrix above is authoritative for the milestone.

## Setup and checks

From this directory:

```bash
uv sync
uv run python -m ipykernel install --user --name alopex-u
uv run python -m unittest discover -s tests -v
```

MNIST is reused from a nearby `data/MNIST` directory when found and downloaded
otherwise. Set the Phase-B configuration's `data_root` to override discovery.

The Phase-A notebooks are generated standalone artifacts. Regenerating them is
a Phase-A maintenance operation; it does not create Phase-B evidence.

## Current status & staged execution work items (November 2026)

- **Software & smoke verification:** Unit tests and all ten `phase_b_1` standalone notebooks have passed 1-seed (`11`), 8-base-step (`32 PE`) CPU smoke runs under `results/phase_b/`. Those bundles verify schema, gate invariants, and compute ledgers only.
- **Frozen embedded source hashes:** Do not edit `src/alopex_u/` before executing the qualifying campaign unless regenerating [`experiments/phase_b/manifest.json`](experiments/phase_b/manifest.json) via `scripts/build_phase_b_notebooks.py`.
- **Two-stage execution queue (fail-fast triage before full 345-run campaign):**
  - [ ] **Stage 1 (Decisive 3-notebook triage):** Set `EVIDENCE_RUN = True` (`5` seeds, `120` base steps / `240` baseline continuation steps = `480 PE`) on:
    1. `adamw_null` — must achieve `0 / 75` false acceptances and `<= 1%` median compute-matched degradation.
    2. `adamw_orthogonal` — must show positive estimator/gap cosine in all `5` seeds, median same-step gap closure `>= 0.20`, and positive compute-matched endpoint benefit.
    3. `adamw_nondifferentiable` — tests the primary non-differentiable verifier habitat where no exact hidden-gradient oracle exists.
  - [ ] **Stage 2 (Remaining 7 notebooks, conditional on Stage 1 passing):** Run `adamw_medium`, `adamw_conflict`, `adamw_small`, `adamw_strong`, `adamw_noisy`, `muon_orthogonal`, and `muon_medium`, then evaluate `evaluate_v0_1_definition`.
  - [ ] **Stop / archive rule:** If Stage 1 fails either null safety or compute-matched benefit at `480 PE` (i.e., spending the `16 PE` probe/gate overhead on ordinary `known`-gradient steps wins), record the negative result and close `alopex-u` without tuning thresholds or adding new heuristics.
