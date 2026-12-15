# ALOPEX-BIA Black-Box Agent Optimization

This directory is a separate research track for forward-only optimization of
sequential agents. It is intentionally isolated from `current_experimentation/`,
which contains the supervised CNN and earlier ALOPEX studies.

The central question is not whether ALOPEX can replace AdamW on differentiable
supervised learning. It is whether structured ALOPEX-BIA/FastStart can optimize
agents when the environment, reward, evaluator, or policy interface is genuinely
black-box.

## T-maze line closed

The registered dense optimizer gate failed its all-seed success criterion, so the
T-maze program is closed. No further T-maze calibration or FastStart ablation is
authorized. The accumulated cross-project conclusion is documented in
[`../docs/ALOPEX_BIA_BOUNDARY_ANALYSIS.md`](../docs/ALOPEX_BIA_BOUNDARY_ANALYSIS.md).

A continuous-control pilot remains a possible new research program, but it has not
been started and requires an explicit decision.

## Current decisive dense optimizer gate

The active artifact is:

[`alopex_bia_blackbox_agent_v4_stochastic_binary_smoothing_calibration.ipynb`](./alopex_bia_blackbox_agent_v4_stochastic_binary_smoothing_calibration.ipynb)

The existing v4 notebook has been revised in place as the timeboxed exit experiment.
It optimizes dense expected success with a scalar contrast head using only ARS, SPSA,
and minimal BIA across three seeds, while retaining deterministic binary success as
the decisive evaluation metric. If no arm reaches the registered 80% criterion, the
T-maze line stops rather than entering another calibration loop.

The earlier stochastic-binary v4 results remain preserved beneath
`results/v4_stochastic_binary_smoothing_calibration/`; new dense-gate runs write to
`results/v4_dense_head_optimizer_gate/`.

## Previous estimator-sensitivity calibration

The v3 artifact is:

[`alopex_bia_blackbox_agent_v3_estimator_sensitivity_calibration.ipynb`](./alopex_bia_blackbox_agent_v3_estimator_sensitivity_calibration.ipynb)

It is calibration-only. It increases direction-bank resolution, zooms into the v2
sigma region, adds dense confidence and action-flip diagnostics, initializes the
action head near its decision boundary, and evaluates a staged perturbation-target
ladder: head-only, head plus rank-1 adapter, head plus rank-2 adapter, and full policy.
No optimizer arm is present. Head-only must pass the unchanged binary-return gate
before downstream targets are interpreted.

## Previous Gate-0 repair

The v1 experiment is retained as a negative task-design result. Its rare-survival
barrier produced almost no finite-difference contrast, so it cannot support optimizer
comparisons.

The v2 notebook is:

[`alopex_bia_blackbox_agent_v2_gate0_repair.ipynb`](./alopex_bia_blackbox_agent_v2_gate0_repair.ipynb)

It uses an auto-advance delayed-cue task, a deterministic balanced final choice, a
dedicated sigma/episode calibration grid, strict rejection of uninformative steps, and
only the three optimizer-validity arms permitted at Gate 0: ARS, SPSA, and minimal
structured BIA/ALOPEX. FastStart components remain disabled until this gate passes.

## First registered experiment (locked negative result)

Open and run:

[`alopex_bia_blackbox_agent_v1_tmaze.ipynb`](./alopex_bia_blackbox_agent_v1_tmaze.ipynb)

The notebook implements a self-contained delayed-cue T-maze POMDP and a small GRU
policy. The cue is visible only at the beginning of an episode; the agent must retain
it until the final decision. Rewards and sampled actions are non-differentiable, and
the training code never calls backward or uses policy gradients.

The registered comparison contains:

- random search;
- ARS;
- SPSA;
- ALOPEX-BIA without an independent outcome split;
- ALOPEX-BIA with independent preview/outcome episodes;
- split ALOPEX-BIA with realized-credit memory; and
- full agent FastStart with gate-prioritized updates, stochastic proposals, realized
  memory, adaptive radius, and bounded uphill acceptance.

Antithetic plus/minus rollouts use common random numbers. All methods share the same
initial policy and environment tapes within a replication seed. The primary budgets
are training episodes and wall-clock time—not optimizer steps.

## Running

Run the notebook manually from this directory or from the repository root. Its only
required packages are PyTorch, NumPy, and Matplotlib. It does not require Gym,
MiniGrid, an external simulator, or network access.

The v1 final cell writes results beneath:

```text
black_box_agent_optimization/results/v1_tmaze_registered/
```

Expected files are `summary.csv`, `history.csv`, and `manifest.json`.

No smoke or test profile is included. The default configuration is the registered
five-seed experiment, and nothing executes until the notebook cells are run.

## Scientific boundary & prerequisites for any future agent track

The `v1`–`v4` T-maze progression established three mandatory prerequisites before starting any new black-box agent or controller directory:

1. **Validate representation adequacy independently:** all three v4 frozen-GRU seeds reached >99% peak deterministic accuracy in at least one arm. The final gate still failed; small-margin expected probability can be insensitive to common offset. Use a held-out representation/linear-probe control and objective alignment checks rather than attributing failure to random initialization.
2. **Dense / graded verifier credit (never pure `{0, 1}` step-function returns):** `v1`–`v3` showed deterministic binary `argmax` returns yield `< 24%` nonzero contrast and historical `q-SNR <= 0.42`, whereas graded/expected-success scores on the same rollouts yield `95–100%` nonzero contrast and `q-SNR ~ 0.89`. The historical q-SNR is not a calibrated SNR; dense scores must also predict the final decision metric. Use partial-assertion pass rates, continuous control rewards, or calibrated score margins.
3. **Low-dimensional control (`d <= 256`) & strict compute-matched baselines:** Perturb only small routing heads, soft prompts, latent steering vectors, or low-rank adapters, and require wins over `Best-of-N`, ARS, and stateless SPSA at identical episode/token budgets (v4 SPSA received 25,600 vs 204,800 episodes, so arm superiority is not established) before enabling any FastStart component.

### Post-closure work items

- [x] Lock `v1`–`v4` notebooks and CSV artifacts under `results/`.
- [x] Consolidate cross-domain negative/boundary synthesis in [`../docs/ALOPEX_BIA_BOUNDARY_ANALYSIS.md`](../docs/ALOPEX_BIA_BOUNDARY_ANALYSIS.md).
- [ ] Keep this directory read-only as a companion boundary artifact; if a continuous-control (`Pendulum`) or pretrained LLM latent-steering pilot is launched, create a separate preregistered subproject rather than adding `v5` T-maze notebooks.

The original staged research plan and historical decision gates remain archived in [`PLAN.md`](./PLAN.md).

See the [audit errata](../docs/AUDIT_ERRATA_2026-12-15.md). Historical notebooks and CSVs remain unchanged.
