# Research Plan: ALOPEX-BIA for Black-Box Sequential Agents

> **Status:** T-maze program closed after the decisive dense optimizer gate failed the
> registered cross-seed criterion. Do not add another T-maze repair or FastStart arm.
> See [`../docs/ALOPEX_BIA_BOUNDARY_ANALYSIS.md`](../docs/ALOPEX_BIA_BOUNDARY_ANALYSIS.md).

## Current status

The original v1 T-maze is locked as an environment/credit-observability failure: all
arms achieved zero success because a random policy almost never survived to the
junction, more than 92% of perturbation steps had zero return contrast, and neutral
proposals corrupted acceptance/radius diagnostics.

The v2 Gate-0 repair auto-advances to the final choice,
preserves the delayed cue, makes chance performance 50%, uses deterministic actions
and balanced cues, calibrates sigma and episodes on held-out calibration tapes, and
tests only ARS, SPSA, and minimal structured BIA/ALOPEX. No FastStart component may be
interpreted until v2 satisfies the environment, estimator, and optimizer gates.

V2 passed environment validity but stopped at estimator calibration: its best
nonzero-contrast fraction was 20% and best q-SNR was 0.390, below the unchanged 25%
and 0.5 thresholds. The active v3 artifact is therefore calibration-only. It uses 128
direction banks, 64/128/256 balanced episodes, a fine sigma ladder from 0.002 to 0.030,
dense correct-probability credit, action-flip and logit-margin diagnostics, near-boundary
head initialization, and head/adapter/full-policy target staging. Optimizer comparisons
remain prohibited until a target passes binary-return calibration.

V3 then established that the head and perturbation subspace are sensitive: its dense
correct-probability signal was nonzero for 95–100% of directions with q-SNR 0.76–0.86,
and the best deterministic binary cell had a healthy 32.3% action-flip rate. However,
deterministic argmax binary credit still missed the gate (23.44% contrast, q-SNR
0.420). The active v4 repair therefore retains binary rewards while sampling final
actions with paired common uniforms and replaces the redundant two-logit head with a
scalar contrast head. V4 remains calibration-only with the original thresholds.

Course correction: the calibration-only v4 result is retained as historical evidence,
but the v4 notebook is revised in place into one decisive dense expected-success
optimizer gate. It runs head-only ARS, SPSA, and minimal BIA across three seeds and
reports deterministic binary success. Passing authorizes a separate FastStart
component phase; failing kills the T-maze line and triggers either a continuous-control
pivot or a boundary/negative write-up. No further binary calibration loop is planned.

## 1. Research thesis

ALOPEX-BIA/FastStart should be evaluated where gradients through the objective are
unavailable or inappropriate: sequential agents interacting with non-differentiable
environments, tools, external evaluators, simulators, or hardware. The main comparison
class is gradient-free optimization—not AdamW on a supervised surrogate.

The long-term claim under investigation is:

> Structured antithetic credit, independent outcome evaluation, correlation memory,
> and prioritized sparse proposals can improve black-box agent optimization relative
> to standard random-direction methods at matched episode and wall-clock budgets.

## 2. Stage 1A: registered delayed-cue T-maze experiment

### Task

The first notebook uses a locally implemented delayed-cue POMDP. At time zero the
observation reveals a left or right cue. Intermediate observations remove the cue.
At the junction, the agent must choose the remembered direction. Premature decisions
are penalized. Observation noise and stochastic action draws are fixed by an episode
tape, making common-random-number comparisons exact.

This task is deliberately small enough to audit while still requiring recurrent
state. It is not supervised sequence prediction.

### Policy

- Manually expressed GRU with separate update, reset, and candidate gates.
- Small discrete action head: wait, left, right.
- No autograd, BPTT, REINFORCE, PPO, or differentiable environment path.
- Full policy is optimized because this first model is intentionally tiny.
- Gate-separated parameter blocks support structured directions and prioritized
  proposals.

### Variance control

- Every plus/minus perturbation pair receives the same cue, observation-noise, and
  action-uniform tape.
- Arms share initial weights and exogenous episode tapes within each replication seed.
- Optimizer-specific direction and proposal streams are independent per arm.
- Preview and outcome tapes are disjoint only for registered split arms.
- Final evaluation uses a fixed, disjoint set of episodes never used for updates.

### Registered arms

| Arm | Purpose |
|---|---|
| Random search | Minimal black-box reference |
| ARS | Strong random-direction baseline |
| SPSA | Two-evaluation simultaneous perturbation baseline |
| ALOPEX-BIA no split | Structured antithetic credit without independent outcomes |
| ALOPEX-BIA + split | Tests genuinely independent proposal acceptance |
| ALOPEX-BIA + split + actual | Tests realized-credit correlation memory |
| Full Agent FastStart | Adds gate priority, stochastic proposals, adaptive radius, and bounded uphill acceptance |

No policy-gradient method is a primary comparator. PPO or REINFORCE may be added later
as contextual upper bounds if their gradient assumptions are clearly stated.

### Primary metrics

1. Evaluation return versus training episodes.
2. Evaluation success rate versus training episodes.
3. Evaluation return versus wall-clock seconds.
4. Area under the episode-normalized learning curve.
5. Final return, best return, and five-seed variance.

### Mechanistic diagnostics

- logical return evaluations and actual episode count;
- proposal acceptance rate and acceptance EMA;
- proposal/preview-credit cosine;
- active gate-block energy fraction;
- realized-credit memory RMS;
- radius multiplier and uphill-acceptance count;
- finite-difference return contrast.

### Registered success criterion

The result advances if an ALOPEX-BIA/FastStart arm beats both ARS and SPSA on at least
two of the following while avoiding materially worse seed variance:

- final return;
- episode-normalized AUC;
- episodes required to reach 80% success.

The component hypothesis advances only if independent split evaluation and/or actual
memory improves a simpler ALOPEX-BIA parent across seeds. Matching ARS is still
informative, but it does not establish an optimizer advantage.

### Failure interpretations

- If every optimizer remains near chance, audit task solvability, perturbation scale,
  and recurrent-policy initialization before tuning FastStart components.
- If ARS succeeds but all ALOPEX arms fail, inspect structured-direction coverage and
  proposal scaling.
- If no-split succeeds but split fails, increase outcome episodes or soften the
  acceptance rule; do not infer that independent outcomes are universally harmful.
- If split succeeds but actual memory does not help, retain split and remove actual
  memory from the promoted method.
- If full FastStart is worse than its parent, identify the first harmful knock-in
  rather than tuning all components jointly.

## 3. Stage 1B: component knock-in and task replication

After the registered T-maze result, promote the simplest successful ALOPEX parent.
Perform one-component-at-a-time knock-ins in this order:

1. independent preview/outcome episodes;
2. realized-credit memory dose;
3. gate-prioritized sparse proposals;
4. adaptive radius;
5. bounded uphill acceptance.

Then replicate the locked winner on at least two additional memory-dependent tasks,
such as delayed match-to-sample and flickering-observation control. A claim about
black-box recurrent agents requires success beyond one handcrafted POMDP.

## 4. Stage 1C: low-dimensional adapters

If full-policy zeroth-order variance limits scale, freeze a recurrent base policy and
optimize low-rank adapters on its input/recurrent projections. Test ranks 4, 8, 16,
and 32 at matched episode budgets. This is the bridge to larger policies: the estimator
should search an adapter subspace rather than the full parameter space.

Report parameter dimension, perturbed dimension, episode cost, wall time, and retained
performance relative to full-policy optimization.

## 5. Stage 2: LLM/tool-use agents

Proceed only after a recurrent-agent method is locked across multiple tasks.

### Candidate setting

A frozen open or closed LLM interacts with a calculator, SQL executor, code runner,
retriever, or mock web API. Reward combines exact task success, format validity, tool
cost, invalid-action penalties, and termination behavior. Tool execution and the final
evaluator are black-box.

### Optimization target

Prefer, in order:

1. a small tool-selection/termination controller;
2. continuous routing or prompt parameters;
3. low-rank adapters on a frozen open model.

Do not attempt full-model zeroth-order language-model training.

### Required baselines

- random search;
- ARS;
- SPSA;
- OpenAI-ES or Natural ES;
- plain ALOPEX-BIA;
- the locked Agent FastStart method.

When model log-probabilities and gradients are available, policy-gradient methods may
appear as upper bounds, not as equivalent black-box baselines.

### LLM-agent metrics

- exact task success and pass@k;
- reward versus evaluator calls;
- reward versus tool calls and wall time;
- invalid-action and malformed-call rates;
- variance across task splits and optimization seeds;
- cost in tokens, API calls, and dollars where applicable.

## 6. Reporting discipline

Every stage must distinguish optimizer steps from the resources that matter:

```text
return or success vs environment episodes
return or success vs logical evaluations
return or success vs wall-clock seconds
return or success vs monetary/tool cost, when applicable
```

All promoted conclusions require multiple seeds, fixed decision criteria, complete
per-seed artifacts, and explicit negative ablations. Results from one task or one seed
remain pilots. The intended endpoint is a defensible black-box optimization claim,
not a claim that ALOPEX replaces backpropagation where backpropagation is available.
