# Correlative Learning Algorithms & Correlative Attention Mechanisms

## Updated Research & Development Log

> **Living Document — Updated from conversation:** 8 April 2026  
> **Project:** `alopex_2026`  
> **Status:** Thesis narrowed and de-risked  
> **This document supersedes the previous high-level framing where it conflicts with it.**

---

## 0. Executive Update

This conversation forced a clearer distinction between three different things:

1. **Classic ALOPEX** as a 1990s correlation-based optimizer.
2. **Modern zeroth-order fine-tuning** as it exists in 2026.
3. **Correlative attention** as a separate architectural research direction.

### Main conclusion

**Classic ALOPEX in its original form is not the right object to scale.**

The viable 2026 path is to keep the **correlative learning principle** and rebuild the optimizer around:
- learned low-rank perturbation subspaces,
- PEFT / LoRA / soft-prompt / router-scale parameter spaces,
- forward-only or black-box objectives,
- variance reduction,
- optional FO/ZO hybridization,
- and only later systems work such as fused kernels.

### Updated project thesis

**New primary goal:**

> Develop an **Alopex-inspired zeroth-order optimizer** that is competitive for **PEFT / fine-tuning / black-box adaptation** under memory, differentiability, or communication constraints.

**New secondary goal:**

> Explore **correlative attention** as a **causal gating / teacher / auxiliary supervision mechanism**, not as a wholesale replacement for standard Transformer attention.

### What is no longer the thesis

The project is **not** currently about:
- making untouched ALOPEX broadly competitive with Adam or Muon for general deep learning,
- replacing full-model pretraining with classic binary flip dynamics,
- or making correlative attention the default attention mechanism in large Transformers.

---

## 1. Reframed Positioning

### 1.1 What survives from ALOPEX

The part worth preserving is the **correlative credit-assignment idea**:
- perturb something,
- observe whether the objective improved,
- and bias future updates toward directions that historically helped.

This remains valuable in 2026 for:
- non-differentiable objectives,
- black-box optimization,
- forward-only memory-constrained fine-tuning,
- discrete routing / tool selection / prompt mutation spaces,
- and settings where gradients are unavailable, too expensive, or only partially useful.

### 1.2 What gets replaced

The following parts of classic ALOPEX should not be treated as sacred:
- global scalar flip probability shared across all parameters,
- binary per-weight direction vectors as the main state,
- full-space perturbation in large ambient dimension,
- fragile global temperature tuning as the main exploration controller,
- and optimizer design that assumes full-model training is the first target.

### 1.3 The modern interpretation

The 2026 update is best viewed as:

> **Alopex = correlative memory + modern zeroth-order engineering**

not:

> **Alopex = preserve the old binary-flip rule and hope scale fixes it**.

---

## 2. Updated Core Bet

## 2.1 Primary bet: Alopex-LPS for PEFT

The strongest idea in the log remains:

> **LPS (Learned Perturbation Subspace)**

This is now the **center of gravity** of the project.

### Why LPS is the right core

Classic ZO methods waste signal by perturbing in the full ambient space.
LPS instead perturbs in a **learned low-rank subspace** that is updated from correlations.

This is the cleanest way to preserve the correlative-learning spirit while addressing the real 2026 bottleneck:

> **signal-to-noise ratio and variance scaling**.

### Updated interpretation of LPS

LPS is no longer just “one strategy among many.” It is the **first serious algorithmic thesis**:
- learn a perturbation basis online,
- perturb only in that basis,
- adapt the basis from correlation signal,
- run in LoRA / PEFT space first,
- and prove improved efficiency versus random/global perturbations.

---

## 2.2 Secondary bet: Alopex-GH / hybrid credit assignment

The gradient-informed hybrid logic from the old log remains useful, but with tighter scope.

### Updated role

Alopex-GH is now:
- a **control condition**,
- a bridge to hybrid FO/ZO training,
- and a backup path if pure forward-only correlation is too weak.

### Updated principle

Use gradients only when they add clear value:
- for credit assignment,
- for occasional refresh / calibration,
- or for modules where gradients are cheap and reliable.

Do **not** use gradients so heavily that the method becomes “Adam with noise and extra overhead.”

---

## 3. Updated Non-Goals

The following are now explicitly demoted:

### 3.1 General optimizer replacement

Do not pitch the project as:
- “beat Adam everywhere,”
- “beat Muon everywhere,”
- or “replace backprop for mainstream full-model training.”

That framing is too broad for the current evidence.

### 3.2 Full-scale pretraining as the first milestone

ZO pretraining at meaningful LLM scale remains a **long-horizon moonshot**, not the first proof point.

### 3.3 Correlative attention as a full attention replacement

This is too computationally expensive relative to the maturity of standard attention kernels.
The cost of estimating influence maps remains the main blocker.

### 3.4 Quantization/runtime systems as phase 1 dependencies

TurboQuant and TurboBoA are useful in a larger stack, but they do **not** answer the first scientific question.
They are removed from v1.

---

## 4. Updated Scope of Correlative Attention

## 4.1 New framing

Correlative attention remains worth keeping, but under a new statement:

> **Correlative attention should be treated as causal attention supervision / gating, not a drop-in replacement for softmax attention.**

### Best near-term uses

1. **Sparse gating over existing attention**  
   Estimate influence sparsely or intermittently, then use it to gate/prune attention edges.

2. **Auxiliary supervision / teacher signal**  
   Compute a stale or amortized correlative influence map every N steps and distill it into a fast student attention pattern.

3. **Hard / discrete attention settings**  
   Use correlative signals where backprop through attention decisions is awkward or unnatural.

4. **Routers / tool selection / cross-module communication**  
   Use “which thing actually changed the output” as a routing signal.

## 4.2 What not to do first

Do not start by removing Q/K/V from a full Transformer and replacing them with perturbation-defined attention maps.
That is too expensive, too entangled, and too hard to benchmark cleanly.

## 4.3 Updated thesis sentence

> Correlative attention is a high-upside secondary direction best explored first as **causal gating, regularization, or distillation** on top of standard attention.

---

## 5. Updated V1 Stack

The v1 stack is intentionally narrower and cleaner.

### 5.1 Included in v1

- LPS / learned perturbation subspace
- forward-only perturbation estimation
- antithetic perturbations
- small-parameter-space adaptation (LoRA / prompts / routers)
- correlation-based update memory
- optional lightweight hybrid gradient refreshes
- strong baselines and kill criteria

### 5.2 Excluded from v1

- TurboQuant
- TurboBoA
- full correlative-attention replacement
- full-model pretraining claims
- FlashAlopex / Triton kernel fusion as a dependency
- claims of universal competitiveness against Adam / Muon

---

## 6. Updated Algorithm Sketch: Alopex-LPS

This is the current best candidate for “updated ALOPEX in 2026.”

### 6.1 Parameterization

Operate only in one of:
- LoRA adapters,
- soft prompts / prefix tuning,
- router logits / discrete control spaces,
- or similarly small structured adaptation subspaces.

### 6.2 Perturbation model

For each trainable block, maintain a learned low-rank basis:

- perturb only in rank-`r` subspace,
- use antithetic perturbation pairs,
- estimate a subspace update direction,
- project back into parameter space,
- and update the basis online from the correlation signal.

### 6.3 Optimizer state

Replace pure binary persistence with:
- momentum / EMA in the subspace,
- second-moment or trust-region style normalization,
- and optional sparsity / blockwise update schedules.

### 6.4 Optional hybrid mode

Support two modes:

**Pure mode:** fully forward-only, used for black-box or non-differentiable objectives.  
**Hybrid mode:** occasional gradient-based calibration or partial-module FO updates.

### 6.5 Intended advantages

- lower variance than global random perturbation,
- much better fit for PEFT than full-space ZO,
- memory close to inference-time fine-tuning regimes,
- natural compatibility with non-differentiable objectives,
- and a cleaner story than “full-model ALOPEX resurrection.”

---

## 7. Updated Research Priorities

## Priority 1 — Prove LPS works

This is now the first and most important question.

### Objective

Show that learned perturbation subspace beats random/global perturbation under a fixed forward-pass budget.

### Minimal success criteria

- lower estimator variance,
- better loss improvement per forward-pass budget,
- stable training on small transformer / nanoGPT-scale tasks,
- and evidence that the learned basis tracks useful geometry over time.

## Priority 2 — Prove practical fit on PEFT

Once LPS is real, show it helps in settings where the method has a reason to exist:
- LoRA fine-tuning,
- soft prompt tuning,
- router optimization,
- non-differentiable metrics.

## Priority 3 — Explore black-box and discrete objectives

This is where the project may get its clearest identity:
- tool-use success rate,
- pass@k / program correctness reward,
- retrieval / ranking reward,
- exact-match metrics,
- judge scores,
- or other objectives that are hard to backpropagate through cleanly.

## Priority 4 — Correlative attention as hybrid supervision

Only after Priority 1–3 show real progress.

## Priority 5 — Systems / kernel fusion

Only after an algorithmic win exists.

---

## 8. Updated Benchmark Ladder

The previous log was too broad. The new ladder is narrower.

### Stage A — Sanity / geometry tests

- XOR only as a sanity check, not a major scientific milestone
- tiny differentiable tasks where true gradients can be inspected
- compare cosine / alignment between learned subspace signal and true gradient signal

### Stage B — Small transformer proof

Use a small transformer or nanoGPT-scale setup to compare:
- global random perturbation,
- LPS perturbation,
- optional MeZO-style baseline,
- optional simple hybrid baseline.

### Stage C — PEFT benchmark

Run LoRA / prompt / router-scale experiments against:
- AdamW-LoRA,
- baseline ZO fine-tuner,
- and Alopex-LPS.

### Stage D — Non-differentiable objective benchmark

Test on one task where forward-only black-box optimization is actually justified.

### Stage E — Optional larger-scale promotion

Only after convincing results at Stage C and D.

---

## 9. Updated Experimental Metrics

The project should no longer judge itself only by final loss.

### Required metrics

1. **Loss decrease per forward-pass budget**  
2. **Estimator variance**  
3. **Wall-clock per step**  
4. **Peak memory usage**  
5. **Alignment with gradient on tiny sanity tasks**  
6. **Task metric under fixed compute budget**  
7. **Stability / run-to-run variance**

### Nice-to-have metrics

- subspace drift over time,
- effective rank discovered,
- basis reuse / transfer across nearby tasks,
- and perturbation efficiency per token / per trainable parameter.

---

## 10. Updated Kill Criteria

A tighter project needs explicit stop conditions.

### Kill Criterion A — LPS fails to beat random perturbation

If learned perturbation subspace does **not** materially improve variance or loss progress on small transformer tests, the main thesis is probably wrong.

### Kill Criterion B — PEFT still not competitive enough

If Alopex-LPS in LoRA / soft-prompt space is still far behind simple baselines under matched forward budgets, the project should narrow further to black-box / discrete settings only.

### Kill Criterion C — Correlative attention remains too expensive

If stale/amortized/gated correlative attention cannot beat or justify itself as an auxiliary mechanism, it should remain a speculative appendix rather than a main line.

### Kill Criterion D — Kernel work has no algorithm worth accelerating

Do not build FlashAlopex for a weak optimizer.

---

## 11. Updated View on TurboQuant / TurboBoA

These are useful, but **not part of the v1 scientific proof**.

### TurboQuant

Treat as an **inference/runtime compression layer** for a later serving stack.
It is helpful if and only if there is already a model/inference path worth compressing.

### TurboBoA

Treat as a **deployment-stage PTQ tool** for later low-bit preparation.
It is not evidence that the optimizer itself works.

### Updated decision

For now:

> **Pretend TurboQuant and TurboBoA do not exist.**

Bring them back only after the algorithmic core is proven.

---

## 12. Updated Correlative Attention Roadmap

### 12.1 First viable formulation

A stale or amortized causal map used to:
- regularize attention,
- gate attention edges,
- supervise a student sparsifier,
- or guide hard attention / routing.

### 12.2 First experiment

Take a small transformer and:
- compute a sparse correlative influence map every `N` steps,
- apply it as a regularizer or gate on normal attention,
- and measure whether it improves sparsity, interpretability, or robustness without unacceptable overhead.

### 12.3 Not the first milestone

Correlative attention should remain a **Track 2 / moonshot-adjacent** effort until the optimizer story lands.

---

## 13. Updated Implementation Plan

## Phase 1 — Signal proof

**Goal:** prove LPS gives a better perturbation signal than random/global perturbation.

### Tasks

1. Implement bare LPS with direct online basis updates.  
2. Use antithetic perturbation pairs.  
3. Start on a small transformer or nanoGPT-scale model.  
4. Compare against global random perturbation and one simple ZO baseline.  
5. Measure variance, loss progress, memory, and wall-clock.  
6. Do **not** add a student MLP controller in v1.  

### Why no student network yet

It adds a second unproven learner and muddies attribution.
The first test must isolate whether LPS itself works.

## Phase 2 — Practical PEFT proof

**Goal:** show LPS has a real use case.

### Tasks

1. Apply LPS to LoRA / prompt / router tuning.  
2. Run one ordinary differentiable task and one non-differentiable / black-box objective.  
3. Compare against AdamW-LoRA and a simple ZO fine-tuning baseline.  
4. Add optional hybrid FO refreshes only if they clearly help.  

## Phase 3 — Larger-scale validation

**Goal:** see whether the method still holds at more realistic scale.

### Tasks

1. Promote to a somewhat larger model only after Phase 2 success.  
2. Evaluate transfer of learned subspaces across nearby tasks.  
3. Study effective-rank discovery and basis reuse.  

## Phase 4 — Correlative attention hybridization

**Goal:** test causal supervision or gating, not full replacement.

## Phase 5 — Systems / FlashAlopex

**Goal:** fuse the winning update path after the algorithm is justified.

---

## 14. Updated “What Would Count as Success?”

### Good outcome

Alopex-LPS becomes a credible forward-only optimizer for:
- PEFT,
- black-box adaptation,
- non-differentiable objectives,
- or discrete routing/prompt spaces.

### Great outcome

Alopex-LPS beats a plain ZO baseline clearly enough to establish a publishable new class of correlative optimizers.

### Stretch outcome

The same machinery later enables:
- correlative attention supervision,
- hybrid FO/ZO systems,
- low-bit or on-device tuning stacks,
- or eventually more ambitious pretraining experiments.

---

## 15. Updated One-Sentence Summary

> **Do not try to revive classic ALOPEX as-is. Build a 2026 correlative fine-tuner around learned perturbation subspaces, PEFT-scale adaptation, and forward-only optimization where gradients are weak, unavailable, or unnecessary.**

---

## 16. Immediate Next Steps

1. Rewrite the original log header and goal statement.  
2. Elevate **LPS** to the main thesis.  
3. Demote full correlative attention to a secondary track.  
4. Remove TurboQuant/TurboBoA from v1.  
5. Build the smallest clean LPS benchmark first.  
6. Add explicit kill criteria before touching kernels.  
7. Only then decide whether the project deserves a larger systems push.

---

## 17. Replacement Header for the Original Log

Use this at the top of the main document:

> **Goal:** Develop an **Alopex-inspired correlative optimizer** for **PEFT / fine-tuning / black-box adaptation** under memory or differentiability constraints.  
> **Secondary Goal:** Explore **correlative attention as causal gating / regularization / distillation**, not as a full replacement for standard attention.  
> **Current Priority:** Prove **Learned Perturbation Subspace (LPS)** improves signal quality and efficiency versus global/random zeroth-order perturbation.

