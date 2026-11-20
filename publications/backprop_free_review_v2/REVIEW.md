# Experimental verification and publication assessment — revision 2

**Lineage correction:** “HFD” is a family. Early HFD / v0.1 retains ALOPEX C/S dynamics in the author’s formulation; HFD-JP v1.0 is the later learned-prior + AdamW hybrid. The numerical results reviewed below belong to the named JP/system variants. See [LINEAGE.md](LINEAGE.md) for the corrected history, code witnesses and the boundary on causal claims.

The saved results are internally consistent and support a **bounded research contribution on sparse forward credit for residual MLPs**. In my assessment, this is publishable as a transparent technical report, preprint, or research blog with an executable artifact. It does not yet support AdamW equivalence, a validated HFD-versus-FS-2T competition, or demonstrated usefulness for agent/LLM/continual-learning workloads. Acceptance at a particular venue depends on novelty, baselines and scope; integrity of an artifact alone does not establish novelty.

This review recomputes archived output; it is not an independent rerun of GPU experiments. The frozen archive is included unchanged in `frozen/backprop_free_v1.zip`. The original workspace's 224 selected HFD source/result and FS-2T audit files agree with that freeze after accounting for the recorded path redactions. No newer repaired FS-2T CUDA or matched-training output was found in the reviewed result directories.

## What was verified

The executable `review_statistics.py` passed 778 checks: all 261 release file hashes; canonical and latest-systems source identities; final versus per-epoch accuracy; independent per-run files versus embedded summaries; epoch sequences; training-time sums; 10,000-image accuracy granularity; paired initialization and first-augmented-batch hashes; recorded forward guards; aggregate means and sample SDs; quality gates; timing medians, throughput, deltas and ratios; local GEMM exactness and audit identities; and the historical CNN aggregate recomputed from its five-seed CSV.

All recorded main pairs have matching initialization and first-minibatch hashes. Those records do **not** include hashes of every historical minibatch, so they do not independently prove complete minibatch identity. The shared seed/loader code supports the intended matching; the repaired pilot runner adds all-minibatch hashes for future runs. Hashes establish internal provenance/integrity, not independent authentication of experimental execution.

The original publication bundle included the historical CNN aggregate but omitted its per-seed summary. This review adds the unchanged workspace CSV as `frozen/v70_summary.csv`, with its hash recorded in `statistics/statistics.json`. It does not silently replace the frozen archive.

## Recomputed quality

Accuracy is reported in percent; gaps and uncertainty bounds are in **percentage points**. Each HFD row has three paired seeds1523/1524/1525 and uses final epoch50, not the best test epoch. SD is the sample SD across seeds, not a confidence interval. The last column applies the original mean-gap gate; the intervals are additional, exploratory analyses.

| Case | HFD % ± SD | AdamW % ± SD | Gap pp | Exploratory paired 95% t CI | Mean ≤5 pp gate |
|---|---:|---:|---:|---:|---|
| canonical | 57.79 ± 0.50 | 60.93 ± 0.34 | 3.133 | [2.711, 3.556] | Pass |
| width1024 | 58.53 ± 0.07 | 61.54 ± 0.35 | 3.010 | [1.977, 4.043] | Pass |
| width2048 | 57.96 ± 0.34 | 62.09 ± 0.31 | 4.123 | [4.061, 4.186] | Pass |
| depth16 | 58.33 ± 0.30 | 62.70 ± 0.04 | 4.373 | [3.552, 5.195] | Pass |
| depth32 | 58.00 ± 0.63 | 63.16 ± 0.19 | 5.163 | [3.813, 6.514] | Fail |
| batched_depth32 | 57.86 ± 0.39 | 62.99 ± 0.21 | 5.127 | [4.119, 6.134] | Fail |

The canonical mean gap is 3.133 pp, and all three seed gaps are positive (3.30, 2.96, 3.14 pp). HFD passes the minimum ≤5 pp criterion and fails the strong ≤2 pp criterion. This is a meaningful result under the chosen architecture and budget; it is not backprop parity.

Fixed rank16 remains 3.125% of width512, 1.5625% of width1024 and 0.78125% of width2048. Width1024/2048 and depth16 pass the original mean gate. Depth32 FP32 misses by 0.163 pp. The earlier batched systems training also misses, by 0.127 pp. The numerical closeness to the boundary does not change either predeclared outcome; depth64 remained closed.

The historical v70 CNN result is 42.264% versus 58.056%, a 15.792 pp gap across five seeds (exploratory paired 95% t interval13.629–17.955 pp). This is a useful negative extension result. It is a different probe method, model/protocol and validation split, not a repaired FS-2T result or an HFD head-to-head.

## Statistical conclusions and their limits

For seed s, define d_s=100(a_AdamW,s−a_HFD,s). The paired mean is d̄ and the interval is d̄ ± t_(.975,n−1) SD(d)/√n. This uses the pairing; comparing whether two separate accuracy error bars overlap would be the wrong analysis. The full values, calculations, p-values and per-seed CSV are included.

1. **Canonical performance is consistently below AdamW in these runs.** The exploratory t interval is [2.711,3.556] pp. A conventional paired t test against zero gives p≈.000981, conditional on its assumptions. That supports a nonzero deficit, not equality. With only three differences, approximate normality and outlier sensitivity cannot be assessed adequately.
2. **The nonparametric sensitivity check is much weaker.** All three differences have the same sign, but an exact two-sided sign-flip test has only eight sign assignments and p=.25 (the corresponding one-sided probability is .125). This illustrates how much the small-sample parametric conclusion relies on assumptions. It does not erase the observed accuracy deficit or prove parity.
3. **A threshold pass is not a statistical-equivalence result.** The registered rule was a mean gap≤5 pp, not an inferential non-inferiority/equivalence protocol. At depth16 the two-sided 95% interval crosses5; at depth32 it spans3.813–6.514. Thus the depth32 observed mean fails, while the seed-population mean is not precisely localized relative to5. Neither changing the gate nor declaring inevitable failure is justified.
4. **One-sided and two-sided intervals answer different questions.** For completeness, the exploratory one-sided95% upper bounds are3.420 pp at the canonical shape,4.931 at depth16, and6.080 at depth32. These were not predeclared inferential decision rules and should not be promoted into retrospective “formal non-inferiority.”
5. **Depth has a descriptive optimization gap.** H7→H32 changes HFD by +0.207 pp (95% interval−1.013 to1.426) and AdamW by +2.237 pp (1.138 to3.335). The paired gap widens by2.030 pp (1.061 to2.999). This is consistent with AdamW gaining more from the deeper configuration. HFD also changes tangent precision between those experiments, so this is not a clean causal isolation of depth, prior expressivity or representation learning.
6. **The uncertainty is conditional on this test set and protocol.** The same 10,000 CIFAR test images are reused, and seed IDs recur across configurations. Do not count this as30,000 independent test images or18 independent datasets. Width2048's unusually narrow paired interval reflects strongly correlated performance in just three pairs; it is not evidence of equally tiny uncertainty on new datasets. No multiplicity correction has been applied to the exploratory comparisons.

Per-example predictions are absent from the published artifact. Consequently a paired image-level disagreement/McNemar analysis, calibration analysis, classwise error comparison or seed-and-image hierarchical bootstrap cannot be reconstructed from aggregate accuracies. More independent seeds and a prespecified precision/power target would strengthen inference. Do not choose the seed count by repeatedly checking whether a desired p-value is reached. Additional seeds alone do not establish architectural or dataset generality.

## Does the mechanism make sense?

Yes. Exact forward JVPs can be correct while the decoded parameter update remains biased and suboptimal. HFD-JP learns a shared output-to-hidden credit operator from sparse measurements; its current predictor does not represent every example-specific Jacobian. A good predictor can improve substantially over zero-filled coordinates without matching exact hidden gradients. Adam's actuator correctness does not remove this prediction bias.

The bandwidth controls weaken the simple “just increase coordinate count” explanation. Prior smoothing reduced some measurement error without passing its calibration quality gate. Neither result proves a unique causal explanation of the remaining gap. The best supported interpretation is that persistent, output-conditioned credit is useful, while missing example-dependent structure and its interaction with the optimizer remain plausible limitations. Avoid saying the precise failure mechanism is completely solved.

FP32 transport resolving the deep JVP numerical gate is coherent with accumulated low-precision error. Successful depth32 training is evidence against collapse in that run family. It does not show backprop-equivalent use of depth. The frozen winning `correction=False` implementation remains a **biased learned forward-credit predictor**, without a residual unbiasedness guarantee.

FS-2T's repaired common rank, synchronous measurement and Procrustes alignment address concrete correctness issues. Its slow scale tracks updated C², unlike Adam/v48 raw evidence². Its elementwise scale transport under a rotated basis remains heuristic. CPU correctness is a legitimate implementation result; competitiveness and benefits of its two timescales remain experimental questions.

## GPU time: arithmetic checks out; scope matters

The latest same-session median results are:

| Method | Median ms/step | Range across four repeat windows |
|---|---:|---:|
| Prior HFD implementation | 5.908 | 5.503–5.968 |
| Latest HFD GEMM-cache implementation | 5.553 | 5.242–5.791 |
| Fastest AdamW path (CUDA graph) | 2.213 | 2.186–2.248 |
| Other AdamW path (fused-primal graph) | 2.410 | 2.312–2.774 |

The reported ratio2.508585, overhead3.339143 ms and6.0174% reduction versus the prior HFD median all recompute exactly. Both optimized AdamW paths are included; choosing the faster control is conservative for HFD. Warmup/capture is separately reported and excluded, with synchronization surrounding complete resident-input step windows. This is synchronized wall-clock step timing, not a pure kernel-only CUDA-event metric. It includes step orchestration but excludes the ordinary data pipeline.

There are four rotating-order windows in one benchmark process, not four independent hardware sessions or training seeds. Per-repeat HFD/AdamW ratios range2.382–2.576. The corresponding per-repeat improvements over previous HFD are9.46%,4.74%,2.76%,2.72%; their median is3.75%. The registered ratio-of-medians5% gate passes, but a “reliably at least5% faster” claim needs fresh-session replication. Many sequential kernel candidates were tested, so a confirmation run of the frozen winner is especially useful.

The latest benchmark JSON omits the actual `--steps` value and batch hashes. The source default is512 and the code uses four resident batches; the recorded JSON alone cannot prove that the default was used. Improve future logging without retroactively editing the frozen record.

Recorded allocated-memory peaks climb across repeats—for example, latest HFD215.6→378.1 MiB and AdamW204.6→367.1 MiB. These process-level peaks do not isolate each optimizer's incremental or steady-state memory. This could reflect retained allocations/graph pools; it is not, by itself, proof of a leak. Use fresh-process measurements with baseline/peak allocated and reserved memory, graph capture and warmup clearly scoped before claiming memory superiority.

The earlier batched implementation has full-training results; the latest kernel chain has short initial/trained-state trajectory audits. Do not attach its5.553 ms timing to the canonical57.79% accuracy as one experiment. Likewise, end-to-end training-loop ratios and resident-input timing ratios answer different questions. The small absolute overhead at this shape does not imply it remains small for long sequences, large vocabularies or deep agents.

## What is publishable now?

A defensible central claim is:

> Sparse rank16 forward-mode measurements can maintain a persistent credit operator that trains a residual MLP on real CIFAR-10 without reverse-mode hidden credit. At width512 and seven hidden stages, HFD-JP v1.0 finishes3.13 percentage points below matched AdamW over three paired seeds, meeting the predeclared five-point criterion. Separate systems work demonstrates audited GPU acceleration; deeper and probe-based extensions retain stated limitations.

Publish the full comparison and negative results, specify exact precision/sampling/rank, and keep the two branch statuses separate. “Forward-only” does not mean derivative-free. “Backprop-free” does not imply optimizer-state-free: HFD still stores parameter-sized Adam moments. “No probes” applies to HFD, not FS-2T. Its per-example hidden-site probes do not yet implement an arbitrary opaque aggregate-verifier interface.

A stronger optimizer paper still needs a careful novelty/baseline study. Forward-derivative training itself predates this work; for example, [Gradients without Backpropagation](https://arxiv.org/abs/2202.08587) studies forward directional-gradient estimation. The publishable distinction here must be the particular persistent hidden/output-credit model, its validation and tradeoffs, rather than a first-ever claim about training without backprop. This review checked a few relevant primary sources, not a complete priority search.

## Missing evidence, in priority order

| Missing item | Why it matters | Needed before claiming |
|---|---|---|
| Repaired FS-2T CUDA audit and matched calibration/holdout training | The modern conceptual pair has no completed empirical contest | FS-2T real-data competitiveness or superiority over HFD |
| Full training of the exact latest systems snapshot | Short trajectory gates cannot establish long-run quality | A combined latest-kernel quality/latency result |
| Fixed-compute quality curves and time-to-target | Equal-step gaps do not price the extra work | Practical optimization advantage |
| More paired seeds under a prespecified inferential plan; saved per-example predictions | Separate seed, image and class uncertainty | Tight confidence/equivalence claims |
| Another real dataset/architecture and large-output/sequence tests | All positive core results are one MLP/CIFAR family | General deep-network or post-training applicability |
| Matched forward-gradient, fixed-feedback/predictive-credit and zeroth-order controls as appropriate | AdamW alone does not establish novelty over other backprop-free methods | A strong comparative methods claim |
| Independent benchmark sessions and isolated memory measurement | Current timing is one-session, memory is confounded | Robust hardware/system efficiency claims |
| Reusable checkpoint/prediction release, tested environment recipe, licensing/citation metadata | Hashes and recipes help, but do not guarantee a clean-machine reproduction | A polished external research release |

Some saved protocols intentionally use test results to gate later depth expansion. They are transparent gates, not hidden candidate tuning, but the wider research sequence should not be described as one globally untouched holdout. Future agent/task domains need a fresh split hierarchy separating optimizer design, harness selection and final evaluation.

Agents, harnesses, post-training and continual learning are appropriate **future work**, with explicit access assumptions and compute budgets. The accompanying FUTURE_WORK.md defines concrete evaluation contracts while preserving the current freeze. None is represented as a measured capability here.
