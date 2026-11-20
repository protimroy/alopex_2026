# Corrected lineage: HFD is a family, not a synonym for HFD-JP

Early HFD belongs in the direct modern ALOPEX lineage. HFD-JP v1.0 is a later ALOPEX-inspired hybrid. Replacing finite consequence measurements with exact forward derivatives did not, by itself, remove the original C/S dynamics. The later change in persistent state and actuator is a separate transition.

This correction is about algorithm identity and research history. It does not change the verified accuracies, statistics, numerical gates or timing claims in REVIEW.md. The inner frozen release is retained byte-for-byte; this revision supplies the missing historical context rather than rewriting old experimental evidence.

## Classification

| Method | Measurement | Persistent credit / scale | Parameter actuator | Lineage and evidence status |
|---|---|---|---|---|
| v43 function-space family | Activation–consequence evidence | Persistent correlative credit | ALOPEX-family update | Strong descendant in the author's account; identify the exact notebook when reporting an experiment |
| Early HFD / HFD v0.1 | Forward derivatives replace finite consequence probes | Modern C/S; S observes updated C² | Modernized ALOPEX 2T dynamics | Strong descendant; formulation supplied by the author, separate v0.1 executable not located in this audit |
| v43-FS-2T repair r1 | Antithetic per-example probes | Low-rank C/S plus current transient | Custom additive descent update | Direct derivative-free modern ALOPEX branch; CPU implementation audit passed, matched GPU quality pending |
| Recorded Coordinate-HFD CIFAR control | Sparse coordinate JVPs | Parameter m/v | Adam-style update | Important intermediate control; it already uses Adam dynamics |
| HFD-JP v1.0 | Sparse hidden-space JVPs | Learned output-to-hidden prior A, plus parameter m/v | AdamW | ALOPEX-inspired hybrid; completed CIFAR residual-MLP quality evidence |
| Latest HFD-JP systems snapshot | Sampled JVP measurements | Same prior rule plus parameter moments | Optimized Adam update | Separate GPU audit/timing evidence; not a new early-HFD C/S variant |

Historical v48 and v70 remain separate probe comparators. v48's S tracks raw evidence squared; it should not be substituted for the updated-C-squared recurrence merely because both states are named C/S. The v70 CNN result remains a negative extension result.

## What changed in early HFD

In the author's early-HFD formulation, measurement changes while correlative learning dynamics remain:

\[
C_t=\rho C_{t-1}+(1-\rho)M_t,\qquad
S_t=\nu S_{t-1}+(1-\nu)C_t^2,\qquad
P_t=\frac{C_t}{\sqrt{S_t}+\epsilon}.
\]

M_t is the measured evidence, C_t its fast persistent correlation, and S_t a slower scale of the **new C_t squared**. Forward derivatives supply evidence in place of finite probes. These equations describe the supplied historical formulation; without its executable, this review does not invent ranks, clipping, normalization, signs, or learning-rate defaults for v0.1.

Calling that method only “preliminary HFD-JP” would erase the important experimental question it addressed: can exact derivative measurements improve an ALOPEX-style correlative learning mechanism?

## What changed in HFD-JP

The frozen predictor uses old A for current hidden credit:

\[
\widehat g_{i,b}=s_b A_{i,t}e_b,
\qquad
A_{i,t+1}=A_{i,t}+U_i\left[\operatorname{mean}_b(M_{i,b}/s_b)-U_i^\top A_{i,t}\right].
\]

Here M is a directional **logit-Jacobian measurement**, not the same object as the early-HFD correlation evidence M. The local parameter evidence G then enters AdamW:

\[
m_t=.9m_{t-1}+.1G_t,\qquad v_t=.999v_{t-1}+.001G_t^2.
\]

A is a learned predictor, not renamed C/S. Adam's v observes raw G², not updated m². The winning predictor-only `correction=False` version is biased and does not inherit a residual-correction unbiasedness guarantee.

HFD-JP has several clocks, but “several clocks” is not an identity test for modern 2T ALOPEX. Early HFD and FS-2T retain the C/S mechanics described above; HFD-JP retains the broader function-space, persistent-credit agenda with a different memory and actuator.

## Causal and provenance boundary

The history and early-v0.1 recurrence are attributed to the author. A targeted search of the current repository's HFD filenames, notebook sources and research logs did not locate a separately identified executable v0.1 implementation. This is an artifact-provenance gap, not a rejection of the author's lineage account. Linking the original notebook/commit and its run records would turn that part of the history into code-audited evidence.

The currently available Coordinate-HFD CIFAR implementation explicitly defines `CoordinateHFDAdam` with m, v, bias correction and decoupled matrix decay. Its copy is included under `lineage_sources/` for inspection, without running it or changing the historical release. Therefore the recorded coordinate-versus-JP CIFAR comparison does **not** isolate C/S versus AdamW.

Use this transition wording:

> Early HFD tested exact forward evidence within modernized ALOPEX correlative dynamics. Later forward-credit work explored different estimators and actuators; the recorded CIFAR coordinate controls already used Adam-style updates. HFD-JP emerged as a persistent learned-credit hybrid. Its positive CIFAR result validates that later hybrid, not every earlier HFD variant and not a controlled rejection of C/S.

Avoid the stronger causal statement “C/S was shown insufficient on real CIFAR, so it was replaced” unless the specific matched C/S experiment is supplied. This qualification preserves the lineage while keeping the experimental interpretation accurate.

## Blog and demo structure

1. Start with the author's Mini-Batch ALOPEX-BIA history and the function-space credit problem.
2. Present v43-style consequence measurements and persistent correlation.
3. Introduce early HFD as the derivative-measurement branch **with C/S still present**.
4. Present FS-2T as the branch preserving derivative-free modern ALOPEX mechanics.
5. Show the later memory/actuator changes explicitly before introducing HFD-JP's CIFAR results.
6. Explain GPU optimizations as a separate HFD-JP implementation story.
7. Retain failed controls, depth32's failed quality gate and the negative CNN result.
8. Label agents, harnesses, post-training and continual learning as future extensions.

An interactive should have three independent selectors: **measurement, memory, actuator**. Show named historical combinations; label untested cross-combinations as illustrative. In particular, toggling a probe to a JVP while keeping C/S illustrates the early-HFD question. Toggling C/S to A and the actuator to AdamW explains HFD-JP's additional changes. Do not animate those as one mathematically equivalent substitution.

The empirical plot labels should say **HFD-JP v1.0**, not “HFD v0.1” or generic “2T ALOPEX.” The 57.79% quality and 5.553 ms systems numbers remain separate measurements at different configurations. No positive CNN, agent, harness or continual-learning result is added by this classification correction.
