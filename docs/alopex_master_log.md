# Alopex 2026 Master Log

## Master Research and Engineering Log

> Living master document — created 8 April 2026
> Project: `alopex_2026`
> Status: authoritative synthesis of `docs/research_log.md`, `docs/research_log(2).md`, and `docs/alopex_2026_updated_log.md`
> This document is the master. Older logs remain useful as archives and idea banks, but this file is the source of truth when there is a conflict.

---

## 0. Why This Document Exists

The project now has two different kinds of research notes:

1. The older log preserves the best theory, the classical ALOPEX framing, the failure analysis, and the broad idea inventory.
2. The updated log narrows the thesis, removes weak claims, and gives a much stronger implementation direction.

This master document keeps both, but assigns them different roles:

- Keep from the older log: the mathematics, historical grounding, failure analysis, and reusable strategy inventory.
- Keep from the updated log: the thesis, scope, priorities, benchmark ladder, and kill criteria.

---

## 1. Master Thesis

### 1.1 Primary Goal

Develop an **Alopex-inspired correlative optimizer** that is competitive for **PEFT, fine-tuning, and black-box adaptation** under memory, differentiability, or communication constraints.

### 1.2 Secondary Goal

Explore **correlative attention** as **causal gating, regularization, or distillation**, not as a full replacement for standard Transformer attention.

### 1.3 Current Priority

Prove that **Learned Perturbation Subspace (LPS)** improves signal quality and efficiency over global or random zeroth-order perturbation.

### 1.4 Naming Position

The project still belongs to the ALOPEX lineage because it preserves the correlative credit-assignment idea:

- perturb something,
- observe whether the objective improved,
- remember which directions historically helped,
- and bias future updates using that correlation signal.

However, the project is **not** committed to preserving classic ALOPEX exactly. The modern interpretation is:

> **Alopex = correlative memory + modern zeroth-order engineering**

not:

> **Alopex = preserve the old binary flip rule and hope scale fixes it**.

---

## 2. What We Keep From the Older Log

The following pieces from `docs/research_log.md` and `docs/research_log(2).md` should remain part of the master record.

### 2.1 Classical ALOPEX and BIA Background

Keep the original historical framing and the BIA equations as the foundation for the project's lineage.

For the BIA variant:

| Eq. | Formula | Role |
|-----|---------|------|
| 1 | $E = \sum_p \sum_i (\hat{y}_{p,i} - y_{p,i})^2$ | Current error |
| 2 | $\Delta E = E - E^*$ | Error change |
| 3 | $\mathrm{den}(t) = (1-\lambda)\,\mathrm{den}(t-1) + \lambda\,|\Delta E(t-1)|$ | Adaptive denominator |
| 4 | $E_{\mathrm{ratio}}(t) = -\frac{\Delta E(t)}{\mathrm{den}(t)}$ | Normalized signal |
| 5 | $p(t) = \sigma(E_{\mathrm{ratio}}(t))$ | Keep-flip probability |
| 6 | $x_{ij}(t) \in \{x_{ij}(t-1), -x_{ij}(t-1)\}$ | Direction persistence or flip |
| 7 | $w_{ij}(t) = w_{ij}(t-1) + \delta \cdot x_{ij}(t)$ | Weight update |

We keep this because it explains where the project came from and what is being modernized.

### 2.2 Reference Implementation Lessons

Keep the analysis of the TensorFlow reference implementation:

- the algorithm uses a **one-step-delayed** correlation signal,
- it already contains a **gradient-informed warm start** via `direction()`,
- and the reference behavior already hints that pure classic ALOPEX is too weak for serious modern scaling.

### 2.3 Failure Analysis of Classic ALOPEX

Keep the five bottlenecks because they remain the best compact explanation of why untouched ALOPEX does not scale:

1. One scalar governs all parameters.
2. Binary directions lose information.
3. No momentum or persistent accumulation of good directions.
4. Fragile global temperature or denominator tuning.
5. Poor scaling behavior for modern batched deep learning.

Also keep the empirical fact that vanilla ALOPEX-BIA failed even small XOR-style tests in the current reimplementation. That failure is important because it justifies the redesign.

### 2.4 The Core Mathematical Identity

Keep the key correlative-learning identity from the older log:

$$
\mathbb{E}[\Delta E \cdot x_{kl}] = \delta \cdot \frac{\partial E}{\partial w_{kl}}
$$

This is the most important bridge between classic ALOPEX and modern zeroth-order optimization.

We keep it because it establishes that:

- correlative learning is not mystical,
- it is an unbiased gradient estimator in expectation,
- and the real enemy is **variance**, not sign correctness.

### 2.5 The Variance Story

Keep the older log's variance discussion as part of the master theory:

- full-space perturbation variance scales with dimension,
- zeroth-order methods become useless in large ambient spaces unless the effective dimension is reduced,
- the central problem is signal-to-noise ratio,
- and every serious modernization is a variance-reduction strategy in disguise.

### 2.6 The Useful Strategy Families

Keep the broad inventory of strategies from the older log, but treat them as a menu rather than a commitment.

The durable families are:

- per-parameter or per-block credit assignment,
- continuous directions and momentum-like memory,
- adaptive step scaling,
- subspace or low-rank perturbation,
- structured perturbation by architecture,
- hybrid FO/ZO schedules,
- variance reduction and antithetic sampling,
- optional orthogonalization,
- optional population-style evaluation.

These are still useful as a research map even if the master thesis now elevates LPS above the others.

### 2.7 Use Cases Worth Preserving

Keep the older log's list of contexts where correlative learning may matter even if it never replaces Adam broadly:

- non-differentiable objectives,
- black-box optimization,
- discrete routing or hard attention,
- RL-style external rewards,
- memory-constrained adaptation,
- and forward-only fine-tuning.

### 2.8 Correlative Attention as a Research Branch

Keep the older log's intuition that correlative attention is interesting because it measures **causal effect** rather than feature similarity.

What survives is the concept, not the original scale claim.

### 2.9 FlashAlopex as a Late Systems Track

Keep FlashAlopex only as a late-stage systems idea.

The older log was right that zeroth-order methods map naturally to forward-only memory usage and parallel perturbation evaluation. The part to keep is the systems opportunity, not the timing.

---

## 3. What We Keep From the Updated Log

The updated log should control the master document anywhere it narrows, demotes, or de-risks the older thesis.

### 3.1 Narrowed Scope

Keep the updated statement that the project is **not** currently trying to:

- beat Adam everywhere,
- beat Muon everywhere,
- replace backprop for general deep learning,
- replace Transformer attention wholesale,
- or make full-model pretraining the first milestone.

### 3.2 LPS as the Main Bet

Keep the updated decision that **Learned Perturbation Subspace (LPS)** is the center of gravity of the project.

LPS is the first real algorithmic thesis because it directly attacks the core issue:

> the useful signal lives in a much lower-dimensional structure than the full parameter space.

### 3.3 Alopex-GH as Secondary

Keep the updated role of **Alopex-GH** as:

- a control condition,
- a fallback path,
- and a bridge to hybrid first-order/zeroth-order training.

It is not the main identity of the project.

### 3.4 Correlative Attention Reframing

Keep the updated decision that correlative attention is a **secondary track** best framed as:

- sparse gating,
- auxiliary supervision,
- distillation,
- or routing support.

Do not treat it as a direct replacement for standard softmax attention.

### 3.5 V1 Exclusions

Keep the explicit exclusions from v1:

- TurboQuant,
- TurboBoA,
- full correlative-attention replacement,
- FlashAlopex as a dependency,
- and any universal optimizer-replacement claim.

### 3.6 Benchmark Discipline

Keep the updated benchmark ladder, metrics, and kill criteria. These are among the most valuable additions in the updated log because they force the project to be falsifiable.

---

## 4. What Becomes Canonical in the Master

This section defines the current official project position.

### 4.1 Canonical Algorithms

The master document recognizes three algorithmic levels:

1. **Classic ALOPEX-BIA**
   Reference baseline only. Keep for history, sanity checks, and small-scale comparison.

2. **Alopex-LPS**
   Primary research algorithm. This is the main project thesis.

3. **Alopex-GH**
   Secondary control or hybrid baseline.

### 4.2 Canonical Claims

Claims we are allowed to make:

- Correlative learning remains scientifically interesting.
- Classic ALOPEX is historically important but not scalable as-is.
- The main modern problem is variance, not the absence of a useful signal.
- LPS is the leading proposal for turning correlative learning into a viable optimizer family.
- PEFT, black-box optimization, and discrete objectives are the natural habitat for this work.

Claims we should not make:

- that classic ALOPEX is ready to challenge Adam on mainstream training,
- that correlative attention is ready to replace FlashAttention-class systems,
- or that systems fusion matters before the algorithm earns it.

---

## 5. Master Engineering Roadmap

This roadmap merges the older strategy inventory with the updated scope discipline.

### Phase 0 — Sanity and Geometry

Purpose:

- verify sign behavior,
- inspect alignment with true gradients on tiny tasks,
- and test that the learned basis tracks useful directions at all.

Keep from older log:

- XOR or tiny tasks as sanity checks,
- gradient-alignment diagnostics,
- classical baselines for comparison.

### Phase 1 — The Variance Proof

Purpose:

- prove LPS beats global or random perturbation under a fixed forward-pass budget.

Canonical design choices:

- use **direct online basis updates**, not a student MLP,
- use **antithetic perturbation pairs**,
- compare against **global random perturbation**, **fixed random low-rank subspace**, and **MeZO-style baseline**,
- measure **loss decrease per forward-pass**, **estimator variance**, **wall-clock**, and **memory**,
- keep the implementation **PyTorch-native and NumPy-free**.

### Phase 2 — Practical PEFT Proof

Purpose:

- show the method matters in the regime where it has a real reason to exist.

Canonical targets:

- LoRA,
- soft prompts or prefix tuning,
- routers or discrete control modules,
- and at least one non-differentiable or black-box objective.

Baselines:

- AdamW-LoRA,
- MeZO-style PEFT,
- Alopex-GH where useful.

### Phase 3 — Larger-Scale Validation

Purpose:

- test whether the signal still holds when promoted beyond the initial proof setup.

Keep from older log:

- structured perturbation,
- layer-wise decomposition,
- low-rank scaling ideas,
- and optional transfer or reuse of learned subspaces.

### Phase 4 — Correlative Attention Hybridization

Purpose:

- use stale or sparse causal maps as gating, regularization, or supervision on top of standard attention.

### Phase 5 — Systems and FlashAlopex

Purpose:

- accelerate the winning update rule only after the algorithmic case is already strong.

### Reference Algorithm — SPSA-Alopex-LPS

This is the canonical Phase 1 algorithm.

Its job is to test three questions cleanly:

1. Does correlative memory help beyond plain SPSA?
2. Does a learned perturbation subspace help beyond a fixed random subspace?
3. Can the result remain forward-only, PyTorch-native, and practical for PEFT-scale LLM engineering?

#### Core State Per Trainable Block

For each trainable block $b$ with flattened parameter vector $w_b \in \mathbb{R}^{d_b}$:

- basis $P_b \in \mathbb{R}^{d_b \times r_b}$ with orthonormal columns,
- correlative direction memory $x_b \in \mathbb{R}^{r_b}$,
- second moment state $v_b \in \mathbb{R}^{r_b}$,
- optional BIA-style denominator $\mathrm{den}_b$ used only as an exploration controller,
- block rank $r_b \ll d_b$.

The trainable space should usually be:

- LoRA adapters,
- soft prompts,
- router weights,
- or another small structured adaptation space.

#### Canonical Update Equations

For a fixed minibatch $B_t$ and antithetic perturbation count $k$:

Sample subspace perturbations:

$$
z_{b,j} \sim \text{Rademacher}(\{-1,+1\}^{r_b}), \quad \Delta_{b,j} = P_b z_{b,j}
$$

Evaluate the same batch twice per sample:

$$
L^+_{b,j} = L(w_b + c\Delta_{b,j}; B_t), \quad L^-_{b,j} = L(w_b - c\Delta_{b,j}; B_t)
$$

Compute the SPSA gradient estimate in the learned subspace:

$$
\hat{g}_{r,b} = \frac{1}{k} \sum_{j=1}^{k} \frac{L^+_{b,j} - L^-_{b,j}}{2c} z_{b,j}
$$

Project back to the block parameter space:

$$
\hat{g}_{d,b} = P_b \hat{g}_{r,b}
$$

Update the correlative direction memory:

$$
x_b \leftarrow \beta x_b + (1-\beta) \, \mathrm{normalize}(-\hat{g}_{r,b})
$$

Update adaptive scale state:

$$
v_b \leftarrow \beta_2 v_b + (1-\beta_2)(\hat{g}_{r,b} \odot \hat{g}_{r,b})
$$

Bias-correct and form the subspace step:

$$
\hat{v}_b = \frac{v_b}{1-\beta_2^t}, \quad u_b = \frac{x_b}{\sqrt{\hat{v}_b} + \epsilon}
$$

Apply the parameter update:

$$
w_b \leftarrow w_b + \eta \, P_b u_b
$$

Update the basis with an Oja-style streaming PCA rule **using ambient innovation**:

> **Critical mathematical fix (caught in `current_experimentation` audit):** If perturbations only ever lie inside $\operatorname{col}(P_b)$, then $\hat{g}_{d,b} = P_b \hat{g}_{r,b} = P_b y_b$, which makes the naive Oja residual identically zero:
> $$\hat{g}_{d,b} y_b^\top - P_b(y_b y_b^\top) = P_b y_b y_b^\top - P_b y_b y_b^\top \equiv 0.$$
> For $P_b$ to rotate into new directions, each basis-update step **must** include at least $k_\perp \ge 1$ ambient exploration directions $u_{\perp,j} \perp \operatorname{col}(P_b)$ so that $\tilde{g}_{d,b} = P_b \hat{g}_{r,b} + \hat{g}_{\perp,b}$ contains a nonzero orthogonal component:

$$
y_b = P_b^\top \tilde{g}_{d,b}, \qquad
P_b \leftarrow \mathrm{orth}\left(P_b + \alpha \left(\tilde{g}_{d,b} y_b^\top - P_b(y_b y_b^\top)\right)\right)
$$

This is the defining LPS step. Without ambient innovation $\hat{g}_{\perp,b}$, $P_b$ remains frozen in its initial random span.

#### Optional BIA-Style Controller

If a denominator is used at all, it should be optional and secondary:

$$
\mathrm{den}_b \leftarrow (1-\lambda)\,\mathrm{den}_b + \lambda \, \left|\frac{1}{k}\sum_j (L^+_{b,j} - L^-_{b,j})\right|
$$

Its role is only to modulate exploration scale or basis learning rate. It is **not** the defining mechanism of the modern algorithm.

#### Canonical Pseudocode

```text
for step t:
   choose one block or a small set of trainable blocks
   sample minibatch B_t

   for each selected block b:
      for j in 1..k:
         sample antithetic subspace direction z_{b,j}
         evaluate L^+ and L^- on the same minibatch

      estimate subspace gradient g_r
      update correlative memory x_b
      update second moment v_b
      update parameters with P_b @ u_b
      update basis P_b with Oja-style rank-r rule
      periodically re-orthonormalize P_b
```

#### Canonical Defaults

For the first implementation:

- perturbation distribution: Rademacher in subspace,
- `k = 4` for main training,
- `beta = 0.9`,
- `beta2 = 0.999`,
- orthonormalize every `5-10` steps,
- block-coordinate updates over LoRA groups or logical modules,
- no NumPy anywhere in the training path,
- no student MLP controller,
- no custom kernels.

#### What Makes This "Alopex"

This algorithm is not just "SPSA + Adam in a subspace." The Alopex lineage is preserved by two mechanisms:

- the optimizer keeps **correlative directional memory** rather than treating each SPSA estimate as disposable,
- and the **basis itself** is updated from historical correlation, so the exploration geometry is learned from outcome history.

That is the modern correlative-learning core.

### Phase 1 Benchmark Matrix

The benchmark must separate four different effects:

1. full-space zeroth-order estimation,
2. correlative memory,
3. low-rank dimensionality reduction,
4. learned subspace rotation.

#### Algorithm Comparison Set

| Method | Perturbation Space | Memory State | Learned Basis | Purpose |
|---|---|---|---|---|
| `ZO-SPSA` | Full trainable space | None | No | Baseline zeroth-order estimator |
| `SPSA-Alopex` | Full trainable space | Direction + second moment | No | Isolate value of correlative memory |
| `Random-Subspace SPSA` | Fixed low-rank subspace | None | No | Isolate value of dimensionality reduction |
| `SPSA-Alopex-LPS` | Learned low-rank subspace | Direction + second moment | Yes | Main thesis method |
| `Alopex-GH` | Gradient-access setting only | Direction + adaptive state | Optional | Secondary control, not a Phase 1 requirement |

#### Stage Matrix

| Stage | Setup | Must Compare | Primary Metric | Secondary Metrics | Pass Condition |
|---|---|---|---|---|---|
| A. Geometry | Tiny differentiable task with true gradients available | `ZO-SPSA`, `SPSA-Alopex`, `Random-Subspace SPSA`, `SPSA-Alopex-LPS` | Loss decrease per 1,000 forward-pass equivalents | cosine to true gradient, estimator variance, seed stability | `SPSA-Alopex-LPS` beats `ZO-SPSA` on variance and does not regress on loss progress |
| B. Small Transformer Proof | Small transformer or nanoGPT-scale proof under local VRAM limits | same four methods | Training loss decrease under matched forward budget | wall-clock, peak VRAM, gradient-alignment proxy | `SPSA-Alopex-LPS` beats both `ZO-SPSA` and `Random-Subspace SPSA` on loss decrease per forward-pass budget |
| C. PEFT Benchmark | Frozen pretrained model + LoRA or prompt tuning | `AdamW-LoRA`, `ZO-SPSA`, `Random-Subspace SPSA`, `SPSA-Alopex-LPS` | Task score under fixed forward budget | VRAM, run-to-run stability, effective rank | `SPSA-Alopex-LPS` clearly beats ZO baselines and gets close enough to Adam to justify the memory trade |
| D. Black-Box Benchmark | Judge-scored or discrete objective | `ZO-SPSA`, `Random-Subspace SPSA`, `SPSA-Alopex-LPS` | Direct objective improvement | seed stability, sample efficiency | `SPSA-Alopex-LPS` beats random and fixed-subspace baselines on the real objective |

#### Minimal Decision Thresholds

These are the minimum thresholds for promotion, not stretch goals:

- `SPSA-Alopex` must beat plain `ZO-SPSA` somewhere measurable, or correlative memory is not pulling its weight.
- `Random-Subspace SPSA` must beat full-space `ZO-SPSA`, or the task is too small or the setup is wrong for an LPS claim.
- `SPSA-Alopex-LPS` must beat both `SPSA-Alopex` and `Random-Subspace SPSA`, or the learned-basis thesis is not yet justified.
- if `SPSA-Alopex-LPS` cannot beat the fixed random subspace under matched budgets, the project should not claim that subspace learning itself is the contribution.

#### Local 10GB Implementation Order

Under the local RTX 3080 10GB constraint, the first benchmark order should be:

1. tiny differentiable geometry task,
2. small transformer proof in the `20M-60M` range,
3. frozen-base LoRA benchmark,
4. one black-box LLM engineering objective.

Do not start with full-model `125M+` scratch training locally.

### Other Viable Directions Preserved From `research_log(2).md`

The older log still contains several viable branches that should remain in scope after the Phase 1 proof.

| Direction | Keep? | Why It Survives | Earliest Sensible Phase |
|---|---|---|---|
| LoRA-scale Alopex fine-tuning | Yes | This is the cleanest practical habitat for correlative ZO training | Phase 2 |
| Soft prompt tuning | Yes | Tiny trainable space, cheap and falsifiable | Phase 2 or even an early prototype |
| MoE router optimization | Yes | Routing is discrete and naturally non-differentiable | Phase 2 |
| Judge-scored preference tuning | Yes | Strong LLM-engineering use case once PEFT infrastructure exists | Phase 2 |
| Retriever or RAG optimization | Yes | End-to-end objective is black-box and hard to backpropagate through faithfully | Phase 2 or 3 |
| Tool-use and agent optimization | Yes, but later | High upside but very noisy and expensive | Phase 3 |
| Continual learning and test-time adaptation via Oja-style tracking | Yes, secondary | Oja is already in the stack, so this is a natural extension if Phase 1 works | Phase 3 |
| Correlative natural gradient | Maybe | Interesting if the learned basis proves useful, but not part of the first proof | Phase 3+ |
| Correlative attention as supervision or gating | Yes, secondary | Still viable as an auxiliary signal, not a replacement architecture | Phase 4 |
| Drifting / correlative generative modeling | Archive for now | Interesting but too broad and too entangled for the first proof | Later only |

The strongest near-term branches from the older log are therefore:

- Alopex-LoRA or prompt tuning,
- router or discrete-control optimization,
- judge-scored preference optimization,
- and retriever or RAG optimization.

With server-class compute, the next tier that becomes realistically testable is:

- Activity Perturbation at Scale on transformer blocks,
- Correlative Natural Gradient as a follow-on preconditioner,
- larger-scale continual learning and test-time adaptation,
- and GPT-2-small class forward-only proof attempts after the PEFT case is established.

---

## 6. Local Hardware Constraint

Current local hardware:

- **RTX 3080 10GB**

Available scale-up option:

- **server-class GPU compute up to ~100GB VRAM**

This matters and should be reflected in the master roadmap.

### 6.1 What This Means for Phase 1

On this machine, the safest first proof is **not** a large full-model training run.

Preferred Phase 1 choices:

1. a **small transformer proof** in roughly the `20M-60M` range, or
2. a **frozen pretrained model with small trainable adapters**.

Use `125M`-class models locally only when one of the following is true:

- the base model is mostly frozen,
- the trainable space is PEFT-sized,
- sequence length is reduced,
- batch sizes are tiny but still statistically usable,
- and the goal is a forward-only signal proof, not full scratch training.

### 6.2 What Not to Do First on 10GB

Do not make the first local milestone:

- full-model 125M-300M scratch training,
- full correlative-attention replacement experiments,
- or systems-kernel work.

The machine is sufficient for proof-of-signal and PEFT experiments, which is enough for the current thesis.

### 6.3 What Becomes Viable on 80-100GB Class GPUs

Access to server-class memory changes what is practical to test, but it does not change the thesis or the order of evidence.

What becomes newly practical:

- a `125M-355M` small-to-medium transformer proof with cleaner batch sizes and longer contexts,
- stronger frozen-base or lightly-trainable PEFT experiments,
- larger `k` for SPSA variance reduction studies,
- multi-block or partially parallel perturbation experiments,
- judge-scored preference tuning with larger evaluation batches,
- and router, retriever, or tool-use experiments with more parallel rollouts.

What becomes reasonable but should still not be first:

- GPT-2-small pre-training proof attempts,
- Activity Perturbation at Scale on transformer blocks,
- Correlative Natural Gradient as a follow-on after LPS is validated,
- and sparse or stale correlative-attention supervision on non-toy transformers.

What still remains too speculative to center the project on:

- full correlative-attention replacement,
- claims of general optimizer replacement for mainstream LLM training,
- and systems-kernel work before the algorithm is validated.

### 6.4 Compute-Tier Promotion Rules

- on `10GB`, prove signal behavior and PEFT feasibility,
- on `80-100GB`, stress-test scaling and run stronger PEFT and black-box experiments,
- only after those pass, attempt small pre-training demonstrations.

The extra VRAM should buy stronger experiments and better ablations, not less discipline.

### 6.5 Re-Ranked Idea Ladder by Scale

This is the scale-aware ranking derived from `docs/research_log(2).md`.

Use these columns as follows:

- **Small-model proof:** roughly toy through `1M-60M` parameter experiments.
- **PEFT / frozen-base scale:** roughly `125M-7B+` models with small trainable adaptation spaces.
- **Full-model scale:** full-model `125M+` optimization or pre-training ambitions.

| Idea | Small-model proof | PEFT / frozen-base scale | Full-model scale | Current verdict |
|---|---|---|---|---|
| `SPSA-Alopex-LPS` | High | High | Medium | Core thesis. Best overall bet. |
| LoRA or prompt tuning | High | High | Not the target | Best first product-like application. |
| Router / discrete-control optimization | Medium | High | Not the target | Very good fit because the search space stays small and non-differentiable. |
| Judge-scored preference optimization | Medium | High | Not the target | Strong LLM-engineering application once PEFT infrastructure exists. |
| Retriever / RAG optimization | Medium | High | Not the target | Strong because the real objective is black-box and proxy losses are weak. |
| Continual learning / test-time adaptation with Oja | High | Medium | Low | Viable extension if the Oja machinery proves useful. |
| Red teaming / black-box jailbreak optimization | Medium | High | Not the target | Viable application of correlative ZO search, especially for black-box settings. |
| Activity Perturbation at Scale (APS) | Medium | Medium | Medium | Much more interesting at width-heavy transformer scale than on tiny models. |
| Correlative Natural Gradient (CNG) | Low | Medium | Medium | Follow-on method if LPS gives stable signal worth preconditioning. |
| Alopex-GH hybrid | Medium | Medium | Low | Useful control path, but risks becoming noisy Adam at larger scale. |
| Full-space SPSA-Alopex | High | Low | No | Useful baseline only. Variance kills it as scale grows. |
| Correlative pre-training | Low | Not the target | Medium at best | Frontier-only. Worth attempting only after PEFT wins are established. |
| Correlative attention as gating / supervision | Low | Medium | Low | Secondary track. Could help as auxiliary structure, not as the main thesis. |
| Full correlative-attention replacement | Low | Low | No | Still too expensive and too entangled to be a primary plan. |
| Drifting + correlative learning | Low | Low | Low | Interesting research adjacency, not a near-term core track. |

#### What Works on Smaller Models and Still Matters Later

These are the ideas that are worth validating on small models because a positive result still transfers upward:

- `SPSA-Alopex-LPS`
- LoRA or prompt tuning logic
- router and discrete-control optimization
- retriever or RAG optimization
- judge-scored preference optimization
- Oja-based continual-learning or test-time adaptation mechanisms

#### What Can Look Good on Small Models but Mislead at Scale

These should not be over-interpreted from toy wins:

- full-space SPSA-Alopex
- classic ALOPEX-BIA behavior
- population-heavy or many-perturbation variants that only work because the toy problem is tiny
- Alopex-GH if it is leaning heavily on gradient information

#### What Usually Needs Larger Models or Server-Class Compute to Matter

- APS, because width-driven variance reduction matters more on real transformer blocks
- CNG, because the preconditioning overhead only makes sense once the base signal is already good
- stronger PEFT and judge-scored optimization experiments
- larger-scale continual-learning or test-time-adaptation studies
- GPT-2-small class forward-only proof attempts

#### What Still Probably Will Not Survive Scale-Up

- classic ALOPEX as a general-purpose full-model optimizer
- full correlative-attention replacement
- broad "beat Adam everywhere" framing
- systems-first FlashAlopex work before algorithmic evidence exists

### 6.6 Research Portfolio Buckets

This is the master-log version of re-ranking the broader research inventory into three buckets.

#### Core

These are the ideas the project should actively build, benchmark, and defend.

| Idea | Why It Is Core | Expected Deliverable |
|---|---|---|
| `SPSA-Alopex-LPS` | Main algorithmic thesis. Directly tests whether learned subspaces plus correlative memory beat plain ZO baselines. | Phase 1 variance proof |
| LoRA-scale and prompt-scale correlative optimization | Best practical habitat for the method. Strong memory and black-box story. | Phase 2 PEFT benchmark |
| Router and discrete-control optimization | Keeps trainable dimension small and directly targets non-differentiable decisions. | Phase 2 black-box benchmark |
| Judge-scored preference optimization | High-value LLM-engineering use case with real non-differentiable signal. | Phase 2 preference-tuning experiment |
| Retriever or RAG optimization | Strong proxy-failure use case; fits end-to-end black-box evaluation well. | Phase 2 or 3 retrieval benchmark |

#### Secondary

These are promising extensions, controls, or follow-ons, but not the first thing the project should live or die on.

| Idea | Why It Is Secondary | Promotion Condition |
|---|---|---|
| Alopex-GH hybrid | Useful control and fallback, but can collapse into noisy Adam if overused. | Only if pure forward-only signal is too weak |
| Continual learning and test-time adaptation with Oja | Natural extension once Oja and LPS are working. | Promote after Phase 1 or 2 success |
| Red teaming and black-box jailbreak optimization | Good fit for correlative ZO, but noisy and application-heavy. | Promote after PEFT infrastructure is stable |
| Activity Perturbation at Scale (APS) | Potentially powerful at transformer width, but a separate scaling branch. | Promote after LPS baseline is validated |
| Correlative Natural Gradient (CNG) | Interesting second-order layer on top of LPS, not a first proof. | Promote if LPS signal is stable and scaling gap remains |
| Correlative attention as gating or supervision | Still viable as auxiliary structure, but not central. | Promote only after optimizer story lands |

#### Archive

These ideas should remain documented, but they should not drive the near-term roadmap.

| Idea | Why It Is Archive |
|---|---|
| Classic ALOPEX as a general-purpose optimizer | Historically important, but not competitive as-is |
| Full-space SPSA-Alopex as more than a baseline | Variance dominates as scale rises |
| Full correlative-attention replacement | Too expensive and too entangled with architecture to be the main track |
| Correlative pre-training as an early promise | Frontier-only until PEFT and scaling evidence are strong |
| Drifting + correlative learning as a core track | Interesting adjacency, but too broad for the first paper |
| Systems-first FlashAlopex | Acceleration of an algorithm that has not yet earned it |

#### Bucket Rule

An idea belongs in `Core` only if:

- it is falsifiable within the current benchmark ladder,
- it still matters if it wins on small or medium-scale experiments,
- and it does not require another unproven idea to work first.

### 6.7 Server-Class Benchmark Ladder (125M-355M)

This ladder assumes access to a server-class GPU with roughly `80-100GB+` VRAM.

The purpose is not to jump straight to moonshots. The purpose is to run stronger, cleaner versions of the core story.

#### Ladder Principles

- stay within the current thesis: PEFT, black-box adaptation, and variance-aware forward-only optimization,
- compare against the exact baselines that isolate the contribution,
- keep one full-model proof attempt as an optional stretch, not the main validation,
- and escalate from `125M` to `355M` only if the lower rung passes.

#### Server Ladder Table

| Rung | Model Class | Mode | Task | Compare Against | Primary Success Gate |
|---|---|---|---|---|---|
| S1 | `~125M` transformer | Small-model proof | next-token training or simple sequence modeling | `ZO-SPSA`, `SPSA-Alopex`, `Random-Subspace SPSA`, `SPSA-Alopex-LPS` | LPS wins on loss decrease per forward-pass budget |
| S2 | `~125M` pretrained model | LoRA / prompt PEFT | classification or instruction-following | `AdamW-LoRA`, `ZO-SPSA`, `Random-Subspace SPSA`, `SPSA-Alopex-LPS` | LPS clearly beats ZO baselines and stays close enough to Adam to justify memory trade |
| S3 | `~125M` pretrained model | Black-box PEFT | judge-scored preference, router, or retriever objective | `ZO-SPSA`, `Random-Subspace SPSA`, `SPSA-Alopex-LPS` | LPS wins on the real black-box objective |
| S4 | `~355M` pretrained model | LoRA / prompt PEFT | same task family as S2 | same as S2 | LPS keeps its advantage when model width and context are increased |
| S5 | `~355M` pretrained model | Black-box PEFT | same task family as S3 | same as S3 | LPS remains stable under larger model and batch evaluation load |
| S6 | `~125M` transformer | Optional forward-only pre-training proof | TinyStories or OpenWebText subset | `AdamW`, `MeZO`, `Random-Subspace SPSA`, `SPSA-Alopex-LPS` | reaches a defensible fraction of Adam quality without collapsing |

#### Recommended Datasets Per Rung

Use the smallest dataset that gives a clean signal.

| Rung | Suggested Dataset(s) | Why |
|---|---|---|
| S1 | TinyStories or OpenWebText subset | cheap next-token proof with transformer structure |
| S2 | SST-2, AG News, or a small instruction-tuning subset | standard PEFT-friendly tasks with clear metrics |
| S3 | LLM-as-judge preference subset, ToolBench-style mini benchmark, or retrieval QA subset | forces a real black-box or discrete signal |
| S4 | same family as S2, but larger batch/context | isolates scaling rather than task-switch effects |
| S5 | same family as S3, but larger evaluation batch and harder prompts | tests whether the method survives more realistic engineering conditions |
| S6 | TinyStories first, OpenWebText subset second | avoids pretending full-scale pre-training is already solved |

#### Server-Class Kill Gates

| Rung | Kill Gate |
|---|---|
| S1 | If LPS does not beat fixed random subspace on `~125M` sequence modeling, the learned-basis story is weak |
| S2 | If LPS PEFT is materially worse than ZO baselines or too far from Adam to justify the trade, the practical story weakens |
| S3 | If LPS cannot improve the real black-box objective over fixed-subspace ZO, the LLM-engineering story weakens |
| S4 | If gains seen at `125M` disappear entirely at `355M`, small-model wins are probably not transferring |
| S5 | If variance or instability explodes at `355M`, the method may be PEFT-local but not broadly scalable |
| S6 | If forward-only pre-training is far behind even MeZO-style baselines, pre-training stays archive-tier |

### 6.8 Concrete Experiment Queue

This is the recommended build order for the master log. It is intentionally strict.

#### Queue Table

| Order | Experiment | Model | Dataset / Objective | Baselines | Promotion Gate | Kill Gate |
|---|---|---|---|---|---|---|
| Q1 | Geometry sanity | tiny MLP or tiny transformer | synthetic differentiable task with true gradients | `ZO-SPSA`, `SPSA-Alopex`, `Random-Subspace SPSA`, `SPSA-Alopex-LPS` | LPS reduces variance and does not regress on loss progress | if LPS cannot beat full-space or fixed-subspace baselines here, stop and debug fundamentals |
| Q2 | Small transformer variance proof | `20M-60M` transformer | TinyStories or OpenWebText subset | same four methods | LPS wins on loss decrease per forward-pass budget | if fixed random subspace beats learned subspace, the main thesis is in trouble |
| Q3 | First PEFT proof | pretrained `~125M` model | SST-2 or AG News with LoRA / prompts | `AdamW-LoRA`, `ZO-SPSA`, `Random-Subspace SPSA`, `SPSA-Alopex-LPS` | LPS clearly beats ZO baselines and approaches Adam enough to justify its niche | if it is materially behind both Adam and ZO baselines, PEFT claim weakens |
| Q4 | Prompt-scale black-box proof | pretrained `~125M` model | judge-scored instruction or preference subset | `ZO-SPSA`, `Random-Subspace SPSA`, `SPSA-Alopex-LPS` | LPS wins on direct judge score | if direct black-box optimization does not beat fixed-subspace ZO, deprioritize preference tuning |
| Q5 | Router or discrete-control proof | MoE router or synthetic router head | routing quality / downstream task success | `ZO-SPSA`, `Random-Subspace SPSA`, `SPSA-Alopex-LPS` | LPS wins on routing objective with stable training | if routing stays too noisy, keep it secondary |
| Q6 | Retriever or RAG proof | frozen retriever or retriever adapter | retrieval QA objective or answer quality | contrastive or ZO baseline plus LPS | LPS improves real downstream quality, not just retrieval proxy | if it cannot beat a simple retrieval baseline, deprioritize |
| Q7 | 355M PEFT scaling check | pretrained `~355M` model | same task family as Q3 | same as Q3 | 125M gains survive at 355M | if gains disappear, narrow the thesis to smaller PEFT or more local adaptation |
| Q8 | APS probe | `125M-355M` transformer | next-token or PEFT task | LPS baseline versus APS branch | APS shows cleaner variance or scaling behavior on width-heavy layers | if APS adds overhead without signal benefit, keep it secondary |
| Q9 | CNG probe | same model family as Q8 | same task family | LPS baseline versus LPS+CNG | preconditioning gives measurable improvement on top of LPS | if not, archive CNG until later |
| Q10 | Optional pre-training proof | `~125M` transformer | TinyStories then OpenWebText subset | `AdamW`, `MeZO`, `Random-Subspace SPSA`, `SPSA-Alopex-LPS` | reaches a defensible fraction of Adam or beats MeZO-style ZO | if it is badly behind, keep pre-training out of the core paper |

#### Queue Rule

Only advance when the previous experiment produces one of these outcomes:

- a clean win,
- a clean loss that narrows the thesis,
- or a clearly diagnosed implementation problem.

Do not move to later experiments just because they are more exciting.

#### Concrete First Three Builds

If work starts now, the first three concrete builds should be:

1. `Q1` — geometry sanity benchmark,
2. `Q2` — small-transformer LPS variance proof,
3. `Q3` — first `~125M` LoRA or prompt PEFT benchmark.

Those three determine whether the rest of the queue is worth building.

---

## 7. Canonical Metrics

These metrics from the updated log are now master requirements:

1. **Loss decrease per forward-pass budget**
2. **Estimator variance**
3. **Wall-clock per step**
4. **Peak memory usage**
5. **Alignment with gradient on tiny sanity tasks**
6. **Task metric under fixed compute budget**
7. **Run-to-run stability**

Nice-to-have diagnostics:

- effective rank discovered,
- subspace drift over time,
- basis reuse across nearby tasks,
- perturbation efficiency per trainable parameter.

---

## 8. Canonical Kill Criteria

These are preserved from the updated log and are now authoritative.

### Kill A — LPS Fails the Variance Proof

If LPS does not materially beat random or global perturbation on small-transformer signal tests, the main thesis is probably wrong.

### Kill B — PEFT Advantage Does Not Materialize

If Alopex-LPS is still clearly worse than simple baselines in LoRA, prompt, or router-scale adaptation under matched forward budgets, the project should narrow further toward black-box or discrete settings only.

### Kill C — Correlative Attention Stays Too Expensive

If sparse or stale correlative attention cannot justify itself as an auxiliary mechanism, it should remain an appendix topic.

### Kill D — Systems Work Outruns Algorithmic Evidence

Do not build FlashAlopex for an optimizer that has not yet earned acceleration.

---

## 9. Open Questions We Still Keep Alive

These questions survive the merge and remain worth tracking:

1. Can learned subspaces track useful geometry online with simple Oja-style or rank-1 updates?
2. How much of the gain comes from low-rank structure itself versus correlation memory specifically?
3. Does Alopex-GH help as a true hybrid, or does it collapse into noisy Adam?
4. Which trainable spaces are the natural winners: LoRA, prompts, routers, or discrete controls?
5. Can correlative attention become useful as a sparse teacher or gating signal without blowing up cost?
6. Which parts of the older strategy inventory still matter after LPS is established?

---

## 10. Working Rules for Future Edits

Any future addition to this master log should satisfy at least one of these:

- it clarifies the mathematical basis,
- it sharpens the engineering roadmap,
- it adds a falsifiable benchmark or metric,
- it records a real experimental result,
- or it changes the thesis based on evidence.

Avoid adding material that only increases breadth without changing decisions.

---

## 11. Immediate Next Actions (Updated November 2026)

### 11.1 Empirical Post-Mortem & Closed Tracks

Between April and November 2026, the empirical falsification gates across `current_experimentation/`, `hfd_*_results/`, `black_box_agent_optimization/`, and external benchmarks settled five boundaries:

1. **Retire all from-scratch pretraining tracks (`S1`, `S6`, MLP/CNN/char-RNN):**
   - On CIFAR-10 residual MLPs, `HFD-JP` passed the `<= 5 pp` practical gate through `W2048/D7` and `W512/D16` (`3.01`–`4.37` pp), but failed at `W512/D32` (`5.16 pp` gap; `5.203 ms` vs `2.104 ms` step time).
   - The epoch-20 oracle diagnostic (`hfd_prior_diagnostic_results/prior_diagnosis.json`) proved why: hidden-credit cosine drops from `0.998` at stage 31 to `0.675` at stage 0, and even an oracle `fresh_mean` Jacobian reaches only `0.721` (`0.732` shared ridge). Deep nonlinear gating makes early hidden credit strongly **input-conditioned**, whereas cross-step correlation priors assume stationarity.
   - Local primal-dual equilibrium methods (PC-ALM) and token-parallel stateless perturbation estimators (DUST / Boost→Cut) dominate local/forward-only pretraining because they resolve input-specific credit on the current batch rather than averaging activation credit across steps.
2. **Retire `C/S` (`updated-C-squared` + tight clip) as a general parameter actuator:**
   - When $S_t$ tracks $C_t^{\odot 2}$ with `step_clip = 0.08`, 77%–98% of coordinates saturate at the clip bound, degrading dense outer-product reconstructions into noisy sign steps (`v42` Adam slots `98.41%` vs `v43` `C/S` `97.28%` on MNIST). Use standard raw-second-moment (`v_t` about zero) or AdamW/Muon actuation whenever local outer products exist.
3. **Never feed pure binary `{0, 1}` step functions or untrained random bodies into zeroth-order heads:**
   - Closed in [`docs/ALOPEX_BIA_BOUNDARY_ANALYSIS.md`](ALOPEX_BIA_BOUNDARY_ANALYSIS.md) (`v1`–`v4` T-maze). Always require dense/graded verifier signals and pretrained representations.

### 11.2 Active Post-Article Work Items

1. **`alopex-u` Phase-B Triage Gate (Highest Priority):**
   - Execute the prebuilt standalone notebooks with `EVIDENCE_RUN = True` on `adamw_null`, `adamw_orthogonal`, and `adamw_nondifferentiable` first (`5` seeds, `480 PE`).
   - Run the remaining seven `phase_b_1` notebooks **only** if those three pass null safety (`0/75` false accepts) and positive compute-matched endpoint benefit. If extra `known`-gradient steps beat the overlay at `480 PE`, close `alopex-u` cleanly as a negative result.
2. **Test-Time Latent / Adapter Control on Frozen Backbones:**
   - Restrict correlative persistence to settings where the input prompt/task is **fixed across the inner trajectory** (so $\nabla_z R(x, z)$ is genuinely stationary across steps) or where `alopex-u` targets a non-differentiable auxiliary verifier in a tiny subspace ($d \le 256$), benchmarked strictly against `Best-of-N` and stateless SPSA/ARS at equal token/evaluation budgets.
3. **Fix Oja Ambient Innovation Before Any `LPS` Run:**
   - Enforce $k_\perp \ge 1$ orthogonal ambient exploration probes whenever testing online basis rotation (see Section 5 equation fix above).

---

## 12. One-Sentence Master Summary

> Close from-scratch correlative neural pretraining on its verified coverage and expressivity boundaries, and restrict future ALOPEX experiments strictly to gated black-box residual overlays (`alopex-u`) and low-dimensional test-time/PEFT control on frozen pretrained backbones.