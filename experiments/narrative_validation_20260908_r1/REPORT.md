# Narrative validation: new execution report

This report distinguishes mathematical correctness, short real-data calibration, final quality and systems timing. Historical early HFD is not reconstructed by attribution alone.

| Experiment | Status |
|---|---|
| check.json | Pass |
| math_cpu.json | Pass |
| math_cuda.json | Pass |
| audit.json | Pass |
| calibration_pairs.json | complete |
| final_pairs.json | complete |
| benchmark.json | Failed/incomplete: see JSON |

## Mathematical findings
- Existing HFD CPU anchors and repaired FS-2T implementation checks were rerun separately; see logs and math records.
- Full-basis exact JVP versus diagnostic oracle relative error: 1.48e-16.
- Finite-probe error falls to 2.36e-09 at radius1e-4 in the FP64 diagnostic.
- Sparse directional exactness does not make a sparse full-credit reconstruction exact.
- C/S observes updated C squared; raw-evidence-square dynamics are different.
- The S rotation rule has a concrete relative-error 1 counterexample. It remains a heuristic, not exact covariance transport.
- The actual Procrustes-aligned refresh (alpha=.25) also yields scale relative error 0.042 in a constructed reachable refresh case.
- An exact shared mean Jacobian can miss sample-dependent credit completely. This demonstrates a limitation, not its prevalence on CIFAR.
- Forward-CS reconstruction is a new sensor-only mechanism control. It is not historical HFD v0.1.

## Calibration outcomes

| Seed | Method | Accuracy % | AdamW gap pp |
|---|---|---:|---:|
| 1519 | hfd_jp_gpu | 44.20 | -2.100 |
| 1519 | fs2t_probe | 28.56 | 13.540 |
| 1519 | forward_cs_reconstruction | 28.60 | 13.500 |
| 1519 | adamw | 42.10 | 0.000 |
| 1520 | hfd_jp_gpu | 44.08 | -0.960 |
| 1520 | fs2t_probe | 30.84 | 12.280 |
| 1520 | forward_cs_reconstruction | 28.90 | 14.220 |
| 1520 | adamw | 43.12 | 0.000 |

390-step calibration is a short matched mechanism pilot, not a final five-point competitiveness test. Gains and actuators differ across JP/C-S/AdamW; only FS-2T versus the new forward-CS control isolates the sensor.

## Final outcomes

| Seed | Method | Accuracy % | AdamW gap pp |
|---|---|---:|---:|
| 1523 | hfd_jp_gpu | 58.10 | 4.710 |
| 1523 | adamw | 62.81 | 0.000 |
| 1524 | hfd_jp_gpu | 57.41 | 5.520 |
| 1524 | adamw | 62.93 | 0.000 |
| 1525 | hfd_jp_gpu | 58.07 | 5.150 |
| 1525 | adamw | 63.22 | 0.000 |

Mean gap 5.127 pp; sample SD 0.406; exploratory paired 95% t interval [4.119, 6.134].
Predeclared mean-gap criterion <=5 pp: FAIL; <=2 pp: FAIL.
Three seeds on the same test images do not establish statistical equivalence or broad architecture generality.

## Fresh timing
HFD 5.203 ms; AdamW 2.104 ms; ratio 2.473. One session; process memory peaks are not isolated optimizer memory.

## Retained harness failures
- math_cpu_attempt001_failure.json
- The initial new JVP control triggered lazy TorchDynamo registration inside the reverse-API guard. Preloading the registry before entering the unchanged guard fixed initialization; the failure record is retained.

## Narrative boundaries
- Historical v0.1 source and run records remain missing; the author-provided history is not independently reproduced here.
- Probes + C/S, JVP + C/S, and JVP + A + AdamW are different named methods.
- Neither the mathematics nor this CIFAR protocol validates agents, arbitrary scalar verifiers, Transformers or continual learning.
- No old result file or success threshold is overwritten to force a preferred story.
