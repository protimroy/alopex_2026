# Evidence-to-decision record

This is a reconstruction of the documented experimental rationale, not a claim to recover undocumented private reasoning. Source results are bundled and indexed in `evidence.json`. Distinguish observations from explanations that still require testing.

| Observation | Decision and intuition | What it does not establish |
|---|---|---|
| Analytic JVP and local reconstruction audits agree with reverse diagnostics; oracle actuator matches AdamW under matched inputs | Keep forward transport and the Adam actuator as controlled building blocks | Sparse reconstructed credit is not automatically exact |
| Coordinate-HFD real CIFAR underfits; middle coordinate count 4→32 and reshuffling do not materially close the gap | Stop treating bandwidth alone as the answer; test structured persistent credit | Does not prove any sparse basis must fail |
| Validation selected rank16 prior-only Jacobian predictor; final three-seed HFD gap3.13 pp | Freeze HFD-JP v1.0; predict output-conditioned hidden credit with persistent A | Biased predictor; no AdamW parity or universal optimality |
| Prior smoothing .25 vs1: calibration mean56.54% vs56.56%, below the predeclared improvement gate | Retain prior rate1; less measurement noise alone did not help quality | Does not isolate all staleness/distribution effects |
| W1024/W2048 and depth16 pass ≤5 pp with fixed rank16 | Report bounded scaling evidence at those shapes | Not validated on large-vocabulary outputs or Transformers |
| Deep BF16 audit failed relative-error cutoff; FP32 depth32 passed | Use FP32 tangent transport for the isolated depth experiment | High cosine alone was insufficient to waive the error threshold |
| Depth32 FP32 HFD58.00% vs Adam63.16%, gap5.163 pp | Report stable training but a failed quality gate; leave depth64 closed | Stable accuracy does not mean effective use of added capacity |
| GPU sampling, graphs, fusion and GEMM cache ordering reduce measured runtime; latest5.553ms vs2.213ms | Freeze a separately named systems snapshot; compare to optimized AdamW too | Latest full training and fixed-compute quality are unmeasured |
| Some fused primal/normalization variants violated exactness; exact grouped normalization was slower | Keep numerical gates; retain the safe audited path | A tiny local error need not be harmless after Adam normalization |
| Original FS-2T head has unequal latent dimensions and fails basis refresh | Use common min(rank,in,out) for both bases | CPU correctness is not CIFAR competitiveness |
| Sequential FS-2T updates invalidate the initial downstream cache | Measure every site at θ_t, then commit all parameter updates | Changes historical optimizer ordering; repaired run must be validated anew |
| QR can choose arbitrary signs/rotations | Align candidate and final bases before blending | S transport remains heuristic |
| v70 CNN validation42.264% vs Adam58.056% | Preserve the negative extension result | Availability of a CNN notebook is not successful transfer |

## Narrative for a technical article

Begin with the credit-assignment problem: a layer needs to know how its outputs affect the final objective. Separate the three choices—what can be measured, what is remembered, and how credit moves parameters. Explain consequence probes and exact forward derivatives side by side before describing either optimizer.

Then show why the persistent state matters. HFD learns a reusable output-to-hidden operator; FS-2T accumulates projected descent correlations plus a current transient. Explain their clocks with an impulse/noise example and show the equations in execution order. Only after that introduce measured accuracy and runtime, with the configuration attached to each plot.

The experimental story is strongest with its unsuccessful controls visible: bandwidth alone, smoothing, precision gates, rejected kernel changes, depth32's missed competitiveness threshold, and CNN transfer. The interpretation is bounded progress on backprop-free credit in MLPs, not a replacement claim for ordinary pretraining.

Classical ALOPEX/thesis history and external priority claims require a separately sourced literature section. This release provides code-grounded lineage, not a verified bibliography. Do not convert proposed remote-verifier, adapter, or language-model applications into demonstrated capabilities.
