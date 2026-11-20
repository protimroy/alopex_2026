# Phase B protocol and evidence schema

This document specifies the qualifying ALOPEX-U evidence campaign. The frozen
protocol identifier and schema version are both `phase_b_1`. Results with a
different or missing identifier are not pooled into the v0.1 decision.

## Question and information boundary

The base optimizer receives only

\[
g_{\mathrm{known}}=\nabla_\theta L_{\mathrm{known}},
\qquad
J=L_{\mathrm{known}}+\lambda L_{\mathrm{hidden}}.
\]

ALOPEX-U may query scalar, per-example values of \(J\), but it may not
differentiate the hidden term. When an exact hidden gradient exists, it is
computed only on the separately accounted oracle/diagnostic path. It is never
fed to ALOPEX-U or its base optimizer.

Optimization, fresh-verifier, and validation pools are disjoint. Each method
for a seed starts from the same parameters and consumes the same precomputed
optimization schedule. Named random streams make initialization, probing,
noise, and controls independent of method execution order.
Every scheduled batch contains unique sample identities; incomplete epoch
tails are discarded before the next seeded permutation, so confidence bounds
never count a duplicated verifier row as an independent example.

## Qualifying configuration

- Independent seeds: `11, 23, 37, 53, 71`.
- Model: MNIST tiny MLP with hidden width 16.
- Pools: 10,000 optimization examples, 2,000 verifier examples, and 5,000
  validation examples.
- Optimization batch: 128; verifier batch: 256.
- Overlay: 120 base steps.
- Probing: six antithetic directions at steps `1, 9, ..., 113` (15 events),
  with `epsilon = 0.02`.
- Residual scale: `gap_alpha = 0.5`, clipped to at most 0.5 times the base-step
  norm.
- Parameter-space memory: `rho = 0.9`, `beta = 0.95`, `delta = 1e-6`.
- Gate: one-sided `z = 1.645`, complete-loss margin 0, and known-loss
  tolerance `0.002`.
- Budget checkpoints in pass equivalents: `0, 24, 48, 96, 192, 240, 384,
  480`.

Only the fixed eight-step cadence with a newly probed, newly verified
correction qualifies. A one-step cadence remains available as a diagnostic;
adaptive triggers and leased/stale correction reuse are outside Phase B.

Muon applies residual corrections only to true matrix parameters; vector
biases remain base-optimizer-only parameters.

## Ten experiments

Eight AdamW experiments cover `null`, `small`, `medium`, `strong`,
`orthogonal`, `conflict`, `noisy`, and `nondifferentiable`. Two bounded Muon
experiments cover `medium` and `orthogonal`. The auxiliary weights are 0,
0.05, 0.25, 1.0, 0.25, 0.5, 0.25, and 0.25 respectively for the eight regimes.

`small`, `medium`, `strong`, `noisy`, and `nondifferentiable` use a calibrated
representation objective whose initial unweighted gradient norm matches the
known-gradient norm. `orthogonal` uses a parameter-space quadratic with an
initial hidden gradient projected orthogonal to the known gradient. `conflict`
uses cyclic next-label cross-entropy and requires a negative initial
hidden/known cosine. `noisy` adds deterministic keyed per-example Gaussian
noise only to black-box observations. `nondifferentiable` quantizes the hidden
score at `0.0002` and therefore has no exact full-gradient oracle or
gap-gradient cosine.

The `aligned` and legacy `conflicting` notebook names are Phase-A mechanics
artifacts, not additional Phase-B regimes. Phase B calls the latter regime
`conflict` and uses the definition above.

## Arms and controls

Each applicable experiment compares these protocol method keys:

- `known`: incomplete-gradient base optimizer;
- `full_gradient`: differentiable full-objective oracle;
- `alopex_u`: parameter-space memory plus the fresh-batch confidence gate;
- `memoryless_residual`: current residual estimate without memory;
- `alopex_u_ungated`: memory-based residual without the gate;
- `random_control`: compute-matched random correction; and
- `shuffled_residual`: compute-matched shuffled residual control.

The full-gradient oracle is absent from the nondifferentiable regime. Thus the
campaign has 69 experiment-arm combinations: seven arms in each of nine
differentiable experiments and six in the nondifferentiable experiment. Across
five seeds this is 345 qualifying method-seed runs. Random and shuffled
controls are charged the same overlay budget as ALOPEX-U. The oracle is a
scientific upper reference, not an admissible black-box method.

## Residual, memory, and gate

At a probe event, let the columns of \(U\) be the six probe directions. For
each column \(u_k\), paired central subtraction gives

\[
r_k=\frac{[J(\theta+\epsilon u_k)-J(\theta-\epsilon u_k)]-
[L_{\mathrm{known}}(\theta+\epsilon u_k)-
 L_{\mathrm{known}}(\theta-\epsilon u_k)]}{2\epsilon}.
\]

The known-loss contrast is removed so that the estimator targets only the
gap. Reconstruction is the minimum-norm vector consistent with those
directional coefficients:

\[
\widehat g_t=U(U^\mathsf{T}U)^{-1}r.
\]

For the protocol's orthonormal basis this reduces to \(\widehat g_t=Ur\); no
extra division by the number of directions is applied. The structured basis
uses the known gradient, base-optimizer momentum, random Rademacher directions,
and recent successful residual directions. It uses two-pass modified
Gram-Schmidt and rejects relatively near-collinear candidates.

The estimate is represented in flattened parameter space before entering
memory; memory coordinates therefore keep their identity when a later probe
basis rotates.

For flattened estimate \(\widehat g_t\), Phase-B memory is

\[
c_t=\rho c_{t-1}+(1-\rho)\widehat g_t,
\qquad
v_t=\beta v_{t-1}+(1-\beta)\widehat g_t^2,
\]

and the residual descent direction is

\[
-\frac{c_t}{\sqrt{v_t}+\delta}.
\]

The second moment is about zero, not about the updated mean. The residual is
kept outside AdamW or Muon moment state.

The residual gain is applied first; only proposals above the declared norm
limit are clipped. Small or zero proposals are never inflated to the cap.

On a fresh verifier batch, let \(d_J\) and \(d_K\) be paired per-example
candidate-minus-base differences for complete and known loss. The candidate is
accepted only if

\[
\bar d_J + 1.645\,\mathrm{SE}(d_J) < 0
\quad\text{and}\quad
\bar d_K + 1.645\,\mathrm{SE}(d_K) \le 0.002.
\]

Noiseless values on that same fresh batch label false acceptances and false
rejections for scientific analysis; they do not change the online decision.
"True-improvement yield" in the Definition of Done is the fraction of probe
events whose noiseless fresh-batch means satisfy both realized safety
constraints. Gate invariants require, at minimum, that a correction is applied
if and only if the gate passes and never outside a scheduled probe event.

## Exact compute accounting

All counts are stored first as integer example counts. With normalization batch
size \(B_0=128\), the reported units are

\[
\mathrm{FE}=\frac{\text{forward examples}}{B_0},\qquad
\mathrm{BE}=\frac{\text{backward examples}}{B_0},\qquad
\mathrm{PE}=\mathrm{FE}+\mathrm{BE}.
\]

PE means **pass equivalent**, not forward equivalent. One ordinary batch-128
base step costs 1 FE + 1 BE = 2 PE. A probe event costs 12 FE for six
antithetic directions plus 4 FE for paired base/candidate evaluation on 256
verifier examples, for 16 PE overhead. A base step that also probes therefore
costs 18 PE; an eight-step block with one probe costs 32 PE.

The 120-step overlay costs exactly

\[
120(2)+15(16)=480\ \mathrm{PE}
\]

with totals 360 FE and 120 BE. Known and full-gradient baselines continue for
240 ordinary steps, also exactly 480 PE (240 FE + 240 BE). Completed parameter
states are compared at the predeclared PE checkpoints by last observation
carried forward; atomic probe work is never fractionally interpolated.

The ledger has three non-overlapping splits:

- `algorithm`: optimization forwards/backwards, probes, and verifier gate
  calls; this split determines compute matching.
- `validation`: held-out reporting evaluations; excluded from the algorithm
  budget and reported separately.
- `oracle`: exact hidden-gradient and other diagnostic work; excluded from the
  algorithm budget and reported separately.

Wall time is retained for transparency but does not replace example-based
compute matching.

## Seed-level inference

Optimization steps and probe events within a run are correlated measurements,
not replicates. The independent unit is the seed. Trajectories are first
collapsed to one row per `(regime, optimizer, seed)` and only then summarized.
The seed row contains:

- compute-endpoint effect, `known_compute_loss - u_compute_loss`, at 480 PE;
- normalized LOCF AUC effect over `[0, 480]` PE;
- same-step losses at base step 120 and same-step gap closure;
- median estimator/gap cosine over that seed's probe events, when an exact gap
  gradient exists; and
- probe, gate-pass, false-accept, and false-reject counts.

Same-step gap closure is

\[
\frac{J_{\mathrm{known}}-J_{\mathrm{U}}}
     {J_{\mathrm{known}}-J_{\mathrm{full}}},
\]

and is missing when the denominator is non-finite or non-positive (within
`1e-8`). Across the five seed rows, reports include mean, median, sample
standard deviation, a 95% t interval using `t_(0.975,4) = 2.776`, the number
of positive effects, and the exact one-sided sign probability. With five
seeds, all five positive effects correspond to `p = 1/32`.

After concatenating the ten experiments' `seed_summary`, `events`, and `runs`
tables, `evaluate_v0_1_definition(...)` evaluates all seven frozen milestone
criteria. It fails closed when any experiment, seed, or required null event is
missing, so smoke bundles cannot qualify accidentally.

## Smoke runs versus evidence

The smoke configuration uses seed 11, eight base steps, one probe event,
1,536 optimization examples, 512 verifier examples, 1,024 validation examples,
and a matched 32-PE endpoint. It checks imports, shapes, accounting, gating,
and export behavior. It cannot satisfy, weaken, or contradict the five-seed
Definition of Done.

Qualifying evidence uses the complete five-seed configuration without
post-hoc changes. Negative and inconclusive outcomes are exported unchanged.
The standalone notebooks under `experiments/phase_b/notebooks` default to
`EVIDENCE_RUN = False`; changing that one selector to `True` chooses the frozen
qualifying configuration.

## Output bundle (`phase_b_1`)

Each export uses a new, non-overwriting directory:

```text
results/phase_b/<experiment>/<UTC timestamp>-<config digest>/
├── runs.parquet
├── events.parquet
├── checkpoints.parquet
├── seed_summary.parquet
├── trajectory.parquet
├── inference_summary.parquet
├── metadata.json
└── duckdb_export/
    ├── schema.sql
    ├── load.sql
    ├── runs.parquet
    ├── events.parquet
    ├── checkpoints.parquet
    ├── seed_summary.parquet
    ├── trajectory.parquet
    ├── inference_summary.parquet
    ├── summary.parquet
    └── inference.parquet
```

`runs.parquet` contains one metadata/ledger row per method and seed;
`events.parquet` contains probe, estimator, gate, and error-label diagnostics;
`checkpoints.parquet` contains the predeclared PE checkpoint states;
`seed_summary.parquet` contains one independent row per seed;
`trajectory.parquet` preserves the completed-state history used to reproduce
LOCF AUC; and `inference_summary.parquet` persists paired values, descriptive
95% intervals, and sign tests. The DuckDB export mirrors these tables for
portable analysis.

`metadata.json` records the unique run ID, experiment, full configuration,
`schema_version`, UTC creation time, source SHA-256, git hash when available,
Python/Pandas/Torch versions, the actual execution device, and hardware. Data
pool/schedule hashes and named stream seeds in result data make pairing and
provenance auditable.

## Evidence boundary

Existing standalone notebooks and results predate this protocol and are
preserved Phase-A mechanics artifacts. They are intentionally not overwritten
or relabeled. Only bundles carrying `phase_b_1` from the ten experiments above
are eligible for the v0.1 milestone decision.

The exact v0.1 thresholds are frozen in
[the milestone status document](alopex_u_v0_1.md).
