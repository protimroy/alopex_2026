# Future work: agents, harnesses, post-training and continual learning

These are proposed extensions, not conclusions from the CIFAR experiment. Early HFD with modern C/S is a distinct historical ALOPEX branch; HFD-JP is the later hybrid. A measurement-only comparison should hold memory and actuator fixed, whereas FS-2T versus HFD-JP changes all three. Reinstating early HFD as an executable matched control requires locating its historical implementation or explicitly naming a new reconstruction. Keep HFD-JP v1.0 and FS-2T repair r1 unchanged as controls. A new measurement interface, output compression, simultaneous probe estimator or memory policy should receive its own version, calibration protocol and freeze.

## 1. Neural post-training with explicit derivative access

Start with a small pretrained Transformer and supervised adaptation before adding an opaque reward. Restrict trainable parameters to a specified head or adapter so the parameter budget is controlled; compare the same trainable set under AdamW, HFD and an appropriate forward-gradient baseline. Low-rank adapters provide an established parameter-efficient adaptation setting, but their existence does not show HFD transfers successfully. [LoRA](https://arxiv.org/abs/2106.09685) freezes base-model weights and trains low-rank additions; it is context for an experiment, not evidence for this algorithm.

Freeze initialization, tokenizer, examples, sequence lengths, precision, loss reduction, adapter rank, batch/accumulation and schedule. First audit attention/normalization/adapter JVPs and local reconstruction using reverse mode only in diagnostics. Genuine HFD runs retain a runtime guard. Report held-out loss and task quality at equal examples, equal measured compute and equal wall time, as well as peak memory, tokens/sec and time to a prespecified quality target.

The main algorithmic risk is output-space scaling. HFD's A has W×q entries per hidden site, and q=10 in CIFAR. Token vocabularies and sequence positions can make direct output-Jacobian transport and storage expensive. PEFT reduces trainable parameters but does not automatically solve this. Any reduction of output channels or change to credit targets is a new estimator that needs its own validation. Do not extrapolate2.51× or +3.339 ms to a language model.

Preference losses can be studied when their differentiable score computation is accessible. Sampling discrete text, executing a tool or evaluating a binary verifier is not automatically differentiable merely because the policy network is. State which paths supply derivatives and which supply only consequences.

## 2. Optimizing agents

Separate **weight optimization of an accessible neural policy** from **optimization of an opaque agent system**.

For a neural policy/controller with JVP access, HFD can be tested on a differentiable training objective for routing, tool selection scores or supervised trajectories. The difficult question is credit from delayed, discrete environment outcomes. Any surrogate, differentiable relaxation, likelihood-based estimator or probe bridge must be labeled as an added method; it is not already implemented by HFD-JP.

For an opaque policy or environment, investigate consequence-based optimization with FS-2T-inspired memory. The current FS-2T implementation requires addressable linear hidden sites and one objective value per example. It cannot simply be pointed at an API's aggregate reward. Define the perturbable object first: controller weights, continuous prompt embeddings, routing logits or a low-dimensional policy parameterization. Discrete text edits need a separate search/proposal mechanism and cannot inherit the finite-difference equations unchanged.

Evaluate paired task instances and, where possible, common environment randomness. Use task-family splits, unseen environments and held-out verifier instances. Count all model/tool/evaluator calls, failed attempts and adaptation episodes. Report task success, cost per successful task, latency, robustness and generalization beyond the optimizer's training evaluator. Include an unchanged agent and a budget-matched search/optimization baseline. A mean score gain without held-out verification can reflect evaluator overfitting.

## 3. Optimizing harnesses

A harness includes prompts, demonstrations, routing, retrieval, memory policy, tool configuration, retry rules and test-time compute allocation. This is often a mixed discrete/continuous program optimization problem, distinct from updating a deep MLP's weights. Work such as [DSPy](https://arxiv.org/abs/2310.03714) demonstrates metric-driven optimization of language-model pipelines and provides relevant comparison context; it does not validate using HFD or FS-2T for those pipelines.

Use a declared configuration space and a fixed base model. Compare a manually frozen harness, random/budget-matched search, an established pipeline optimizer, and the proposed memory-based method. Fix the evaluator, tool versions and evaluation budget; count compilation/selection cost as well as inference cost. Split by task family, not merely by random examples from one template. Preserve a final held-out set that neither prompt selection nor optimizer design sees.

HFD is applicable only to a differentiable part or a separately validated surrogate. A discrete harness objective does not provide exact JVP access. FS-2T's fast/slow correlation idea may transfer, but arbitrary harness mutations lack the current hidden-space geometry; define and test that estimator instead of presenting it as the frozen neural optimizer.

## 4. Continual learning

The persistent A or C/S state creates a concrete research question: when does past credit help new tasks, and when does stale credit hinder adaptation? Persistence alone is not a guarantee against catastrophic forgetting. Prior work on [overcoming catastrophic forgetting](https://arxiv.org/abs/1612.00796) motivates explicitly testing retention as well as new-task learning.

Use both task-boundary sequences and gradual distribution shifts. Compare keeping all optimizer/credit state, resetting it, and a prespecified decay policy. Match replay memory, data exposure, trainable parameters and compute. A reset at a known task boundary should not be compared against a method denied those boundaries without reporting the extra information.

Let R_(t,j) be accuracy on held-out task j after training through task t. Report average final accuracy, backward transfer mean_j<T(R_(T,j)−R_(j,j)), and a declared forgetting measure such as mean_j<T max(0,max_(j≤t<T) R_(t,j)−R_(T,j)). Also report prequential performance—score each incoming batch before its update—adaptation delay, loss spikes, prior-prediction error and total memory/compute. Include reverse-mode AdamW where available as well as frozen and reset-state backprop-free controls.

This directly tests the stability/plasticity tradeoff of the clocks: a slowly changing S may suppress or amplify adaptation differently from a quickly refreshed A or C. Track actual update norms and effective state age; do not infer retention from a smooth training curve.

## Cross-cutting experimental contract

For each extension, predeclare the question, access assumptions, training/evaluation split, primary metric, acceptable quality margin, compute budget, seed plan and stopping rule. Decide the statistical analysis before looking at final results. Pair seeds/tasks where appropriate and save per-example outcomes so uncertainty can be analyzed at the correct unit. Use multiple independent benchmark sessions for systems claims.

Keep calibration, method selection, final evaluation and continual online adaptation distinct. Archive source/config hashes, all evaluation calls, selected and rejected candidates, checkpoint/prediction hashes, exact command arguments and environment identity. A single version should connect the final quality run to its systems benchmark. These practices turn future demonstrations into reproducible evidence without changing what the current freeze claims.
