# Consequence-driven correlative learning: Phase I mechanistic synthesis

**Status:** Phase I complete as a bounded characterization of the recovered Bia-inspired keep/flip mechanism. This is an internal scientific synthesis, not a claim of publication-ready novelty or a faithful historical reproduction. No new training in this synthesis.

## Mission and scope

Develop a mechanistic understanding of how consequence-driven correlative learning influences the formation, organization and evolution of neural computation. ALOPEX is the experimental system; backpropagation is a scientific reference, not a performance target. The Hebbian associative-memory lens motivates interpretation but does not replace the mechanism under study. Keep NMA, independent plasticity, and other research programs separate. Superiority, scaling, credit-estimator development and algorithm design are deferred.

## Historical provenance

Unnikrishnan and Venugopal (1994), Alopex: A Correlation-Based Learning Algorithm for Feedforward and Recurrent Neural Networks, Neural Computation 6:469–490 (https://dblp.uni-trier.de/rec/journals/neco/UnnikrishnanV94.html). Bia (2001), Alopex-B, IJNS 11:497–507, DOI 10.1142/S0129065701000928 (https://pubmed.ncbi.nlm.nih.gov/11852435/), describes stochastic derivative-free learning without annealing. Haykin, Chen and Becker (2004), Stochastic Correlative Learning Algorithms, IEEE TSP 52:2200–2209, DOI 10.1109/TSP.2004.831067 (https://www.academia.edu/66628303/Stochastic_Correlative_Learning_Algorithms), describes deterministic B and a stochastic modification. The full Bia equations remain unverified: DOI access unsuccessful in the present audit. Recovered reference notebook at c76e64026d22565538d7930144b77e394d675ee6/reference/alopex_bia_2001.ipynb has lambda−1 denominator and reset; positive lagged EMA used in VRA differs. Recovered V8 lineage documents global probability, independent coordinate draws and same-batch consequences. Do not attribute the following exact results indiscriminately to all historical variants.

## 1. Mechanism — exact results

For prior sign vector x in {−1,+1}^d, current positive scale D, realized previous loss change e, p=sigmoid(−e/D), m=2p−1=−tanh(e/(2D)). Each next sign y_i independently keeps x_i with probability p and flips otherwise. Actual update v=delta*y, with fixed delta>0. Conditional on full history:

- Transition probability p^(d−h)(1−p)^h, h=Hamming(x,y).
- E[v]=delta*m*x; Cov(v)=delta²(1−m²)I; E[vv^T]=delta²[(1−m²)I+m²xx^T].
- E||v||²=d*delta² exactly. Squared mean and trace covariance sum to that same energy. Strong improvement causes persistence; strong deterioration reversal; neutral feedback maximizes innovation.
- Conditional coordinate innovations are independent: the common scalar regulates global coherence, not separately identified synaptic credit. Uncentered second moments exhibit a rank-one directional component. Shared feedback/history can induce marginal dependencies over time; neither those nor higher-order dynamics follow from one-step covariance alone.
- The exact binary transition law is equivalent to a history-conditioned mutation process on direction bits, not unique to ALOPEX as a mathematical class. Matching Gaussian drift/covariance does not reproduce the full law.
- Positive rescaling of objective differences and normalization state preserves probabilities if floor is also scaled and initialization consistent. An exactly flat objective gives p=.5 and IID signs; expected squared displacement T*d*delta² for T such steps. This is not directed consolidation.
- For smooth loss, finite consequence equals the path integral of the gradient. For a quadratic, E[delta L]=delta*m*g^T*x + delta²/2*[tr(H)+m²(x^T H x−tr(H))]. Previous scalar consequence does not generally identify the best m. Endpoint trapezoidal gradients are exact on quadratics, not arbitrary objectives. Global credit coverage remains limited.

Key distinction: the same scalar consequence simultaneously controls direction persistence/reversal and innovation variance at fixed total movement energy. This is a defining characteristic of the recovered mechanism, not evidence of exclusive novelty. Strongly adverse feedback may also reduce innovation; do not describe every adverse event as increasing exploration.

## 2. Evidence and negative results (VRA-01–07)

| Study | Result and inference boundary |
| --- | --- |
| VRA-01 | Simplified global sign reversal leaves unsigned one-step geometry unchanged. 1728 diagnostic directions, no actual/trapezoid orientation disagreement. Not the recovered coordinatewise kernel. |
| VRA-02A | Historical finite consequence rankings selected lower-drift variation than random; only .715% gain over current JVP at primary radius .05, 0/5 joint adaptation utility passes. Old associations incompletely learned; not capacity evidence or Bia training. |
| VRA-03A | Recovered keep/flip hybrid: 40 runs, 5 paired seeds, Digits. Primary incremental benefit gate failed. Actual vs trapezoid probability differences ~1.1e−5 at same states, not trajectory equivalence. Pure learner weak on this regime. |
| VRA-04 | Exact kernel, moments, flat-objective and quadratic results above. Conditional direction mutation equivalence; no universal equivalence to gradient optimizers. |
| VRA-05 | 10 paired seeds, Digits hybrid. Intact and block-yoked score marginals identical, mean absolute m .444765 and lag-one cosines .012603/.012452. Isolated work −2.32616e−5 vs +3.04758e−5, intact lower 10/10. Coarse CKA/participation/ablation measures fail primary representation gate. Small CE secondary effect, not compute matched. |
| VRA-06A | Retrospective VRA-05 accounting: actual−yoke work difference −5.37373e−5; 75.433% predictable drift, 24.437% realized first-order innovation, .1298% nonlinear residual. Different realized states; not causal mediation. Primary same-state gate failed 5/10 sign consistency. Post-hoc 4000-state first-order analysis 10/10 negative, not independent replication. |
| VRA-07A | 320 synthetic runs, 16 paired seeds. Sparse direct null energy .022772 intact vs .066321 IID, .038762 replay. 65.7% lower vs IID, 41.3% vs replay. No beneficial truth recovery; corrected sparse diagonal MSE .562723 intact vs .548971 BP. Actual/gradient recorded endpoint metrics identical, not verified full trajectory parity. |

These studies establish properties of feedback-directed motion and constrain interpretations. They do not demonstrate superior representation, optimizer performance, implicit bias, memory organization, or general plasticity. Do not turn a failed superiority gate into evidence that no phenomenon exists.

## 3. Formation and organization — pure XOR (VRA-08A, VRA-10A)

A 2–4–1 tanh MLP (17 parameters), complete XOR table, BCE, fixed delta .02, positive lagged EMA .5. Pilot selected smallest tested amplitude achieving competence; fresh cohorts used thereafter. No backpropagation in pure correlative arms.

VRA-08A: 24 fresh paired seeds; 24/24 pure actual and SGD reached BCE<=.1, zero of 24 offline replay and IID did. Blockwise normalized-score marginals preserved under replay, temporal relationship disrupted; not matched full temporal law. Walsh decomposition separates constant, x1, x2 and parity. At matched BCE .1 median nonconstant hidden parity energy .210667 actual vs .222589 BP; at .01 .269487/.270707. Both form single-corner or complement motifs (92/96 units each at terminal checkpoint). Fully saturated 3:1 sign pattern has equal squared nonconstant Walsh coefficients, so parity fraction approaches 1/3; not evidence of an exclusive feature type.

VRA-10A: 24 fresh paired seeds; 96 acquisition trajectories and 120 same-state forks. Output parity c=a·k, where a is readout and k hidden parity coefficients. Exact midpoint identity delta c=mean(a)·delta k+mean(k)·delta a (verified residual <=7.58e−15). At BCE .1 medians net hidden/readout contributions 2.036794/2.703187 actual vs 1.936196/2.698301 BP. Same net task-relevant computation emerges through different trajectories: cumulative activation sign transitions 58.5 vs 3.5 across 16 entries; absolute path/net ratios 3.954131/2.812263 actual vs 1/1 BP. Actual median 550 updates vs 330.5 BP; different step laws, elapsed updates and path length confound causal attribution of these differences. Counts are not distinct neurons. The parity decomposition is descriptive accounting, not causal mediation.

Fork at first BCE<=.5, 24 states: after 300 steps median BCE actual .126163, head-only .247164, hidden-only .332086, replay .618196, frozen .498571. Both hidden/readout blocks can support progress from these states; joint evolution contributes strongly. Ten starts already classify perfectly; neither block shown universally necessary; active-coordinate counts and paths differ. Replay is offline and does not preserve full stochastic law. No off-table inference.

## 4. Evolution after mastery (VRA-08A, VRA-09A)

VRA-08A exploratory continuation at step1500: all 24 correct; 1500 further updates. Intact displacement14.05, replay3.68, IID3.03. Final min margin21.61/2.12/4.44 respectively (frozen8.19); intact maintained correct classification throughout24/24. No demonstrated redundancy gain over frozen. VRA-09A independent cohort of 24 seeds reproduced the broad phenomenon and isolated normalization/readout effects.

| VRA-09A median | Fork | Intact | Fixed denominator | IID | Sign-gradient | Head only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Min signed margin | 9.0815 | 23.5377 | 11.6295 | 4.0245 | 69.7295 | 22.9404 |
| Parameter norm | 14.1311 | 27.4047 | 17.2317 | 14.3136 | 97.4659 | 27.4838 |
| Net displacement | 0 | 14.1627 | 4.1736 | 3.1090 | 84.4530 | 14.8152 |
| Hidden saturation | .75 | 1 | .8125 | .6875 | 1 | .75 |

Intact median absolute m .443617 vs fixed denominator .123621; all24 intact margins exceed fixed-denominator margins. Floor active median 2.57% of steps. Fixing scale causally changes continuation behavior in this intervention, not a universal theorem. Head-only sufficient for comparable magnitude of margin growth without hidden changes; not equivalence test. Intact hidden/head displacements3.818669/13.799797, hidden activation RMS drift .049311, output-logit cosine .999241 on observed inputs. Five of 24 endpoint hidden sign patterns changed. Saturation reduces tanh sensitivity, not necessarily total network sensitivity (readout can grow). Cross-entropy rewards margin growth after zero classification error; classification mastery is not zero loss or flat objective. Sign-gradient reproduces qualitative growth/saturation; persistence of motion is not evidence of continued functional plasticity, nor exclusive correlative effect.

## 5. Unified mechanistic account and evidence grades

**Exact**: fixed coordinate movement, adaptive probability law, mean/innovation energy coupling, scale invariance within assumptions, flat-objective diffusion, quadratic expected work and XOR parity decomposition.
**Intervention-supported within tested settings**: correct temporal coupling enables learning relative to replay/IID; adaptive denominator sustains late motion and margins; partial freezing separates feature/readout roles; post-mastery margin growth does not require hidden reorganization.
**Descriptive**: more nonmonotonic feature formation than ordinary SGD, similar task-relevant hidden motifs at comparable competence, substantial late synaptic motion with stable observed feature patterns, reduced null-space energy vs IID in underdetermined regression. Cannot infer exclusivity or equal functionality off training points.
**Unestablished**: unique learned computation, superior learning, useful associative-memory reorganization, increased acquisition capacity, sustained functional plasticity, generality beyond tested networks, biological plausibility as a whole.

Working model: variation -> measured consequence -> probability of continuing/reversing -> formation of task-relevant features and readout -> reinforcement/stabilization; near mastery, adaptive normalization + nonvanishing coordinate steps can continue directed movement, while saturation reduces hidden activation sensitivity and the head amplifies existing features. Feedback is not directly synapse-specific; geometry and task structure shape emergent computation. This model is a bounded account, not a complete theory of long-term learning.

## 6. Associative-memory lens and scope discipline

VRA-SYN-01 established fixed-key linear write interference D*K=r*q^T*K and minimum-norm protected write D=r*(Pq)^T/||Pq||². Key overlap predicts output change, not harm vs help; counterexample with same overlap and margin showed opposite margin changes. Projection, covariance, memory editing and drift compensation have extensive prior art. This is useful background, not an ALOPEX-specific discovery. Do not initiate generic memory optimization from this observation. Return to associative memories only when a concrete question ties read/write formation or evolution to the consequence-controlled transition kernel.

## 7. Phase decision and proposed Phase II boundary

Phase I complete in the explicitly bounded sense: characterize and explain recovered mechanism on tested systems; historical primary-source discrepancy remains open and must be disclosed. No new training or optimizer promotion in synthesis. Do not declare general theory or publication-ready proof of novelty. No changes to independent NMA, plasticity or other programs.

Phase II is proposed, not automatically launched: establish mechanism specificity before broad architecture sweeps. Ask whether excess feature turnover and its stabilization are attributable to temporal feedback versus the fixed step law and stochastic movement. Begin with one predeclared XOR extension only if approved: same initial states, competence and movement budgets where feasible; compare intact with fixed-step stochastic gradient sign controls, history-disrupted feedback, and state-independent persistence processes preserving score marginals and selected temporal statistics. The exact kernel clone is an implementation/parity control, not a scientific comparator. Report both equal-step/path-length and first-passage competence analyses, censoring/coverage, full distributions across independent seeds and repeatable interventions; no performance superiority threshold. A replay schedule that preserves all state-dependent transitions is the same mechanism, so do not demand impossible perfect matching while removing feedback. Identify which observable is still unexplained after controls. Advance to one tractable associative-memory or non-saturating network only if specificity analysis provides a testable mechanism-level question; otherwise record that observed dynamics can be explained by known components and stop this phase. No indefinite automatic sequence.

## Research lineage and sources

VRA-01–10A and VRA-SYN-01 reports are under research/consequence_driven_variation/ on research/manifold-credit-synthesis-2026-12-11; Linear B-264–274; Evidence & Lineage Atlas https://app.notion.com/3e384f8c395381409a67e1ddfc920110. Specific latest records VRA-08A B-272 commit c22eb1c517fea9b6bebb8149a212744fb2c0da76, VRA-09A B-273 commit 61c3bd93ca600b9fc0a35c338c9c37ce24876684, VRA-10A B-274 commit 52a68b0181ab7ec858a02fc1249ae7e4d4846054. This synthesis relies on recorded results, not fresh raw-data reruns. Historical primary-source access incomplete. Existing literature includes reward/weight perturbation (https://www.tandfonline.com/doi/full/10.1080/09540090500386551), OUA (https://pmc.ncbi.nlm.nih.gov/articles/PMC11675197/), and separable margin dynamics (https://jmlr.org/papers/v19/18-188.html); these constrain uniqueness claims. Associative-memory background https://arxiv.org/abs/2607.10034 and https://arxiv.org/abs/2202.05262. Not a systematic novelty review.
