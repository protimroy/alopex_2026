# Coordinate-HFD v1 on real CIFAR-10: PARTIAL PASS



Forward-credit audit passes and HFD learns on all three seeds; its mean final test accuracy is 10.05 percentage points behind tuned AdamW after 50 matched epochs.

The competitive-training claim (within 5 pp) is not supported at this fixed budget. HFD/AdamW total wall-clock ratio: 1.57×.



## Correctness and smoke test

| Layer | K | BF16 cosine | BF16 relative error (%) |
| --- | --- | --- | --- |
| 0 | 64 | 0.99997675 | 0.6848 |
| 1 | 4 | 0.99998325 | 0.5913 |
| 2 | 4 | 0.99998474 | 0.5534 |
| 3 | 4 | 0.99998516 | 0.5468 |
| 4 | 4 | 0.99998683 | 0.5195 |
| 5 | 16 | 0.99998820 | 0.4858 |
| 6 | 40 | 0.99999076 | 0.4315 |

Minimum cosine 0.99997675; maximum relative error 0.6848%. FP32 maximum relative error 4.13e-07. Local gradient and exact-head checks pass. One batch used reverse mode, only in the correctness audit.

Every HFD training run disabled parameter gradients and guarded backward, autograd.grad, retained-gradient and backward-hook APIs. Core source matches notebook definition cells verbatim. The actuator matches matrix-decay-only PyTorch AdamW under supplied gradients (maximum absolute parameter error below 3e-8). Cyclic coverage and unique coordinates within a step pass.

100-step smoke: train accuracy 26.61%, test accuracy 32.89%, 22.79 ms/step, peak allocated 255.9 MiB; finite losses, parameters and moments.



## AdamW calibration and 10-epoch mechanism test

One seed (1519), four fixed LRs, stratified 45k/5k training/validation split. Selection uses final validation accuracy. Official test data does not select LR. Calibration records retain notebook-style test_* names but identify their validation split.

| AdamW LR | Final validation accuracy (%) | Final validation CE |
| --- | --- | --- |
| 0.0001 | 52.14 | 1.3632 |
| 0.0003 | 53.96 | 1.3027 |
| 0.001 | 55.18 | 1.2954 |
| 0.003 | 54.30 | 1.3106 |

Selected LR: 0.001. Full-data seed-1523 10-epoch test accuracies: HFD 47.04%, AdamW 54.40%.



## Fifty epochs, three paired seeds

| Seed | Optimizer | Train CE* | Train acc* (%) | Test CE | Final test (%) | Best test (%) | Best epoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1523 | hfd | 1.5291 | 49.64 | 1.4463 | 50.82 | 50.83 | 44 |
| 1523 | adamw | 1.0657 | 68.66 | 1.1405 | 60.55 | 60.71 | 45 |
| 1524 | hfd | 1.5223 | 49.81 | 1.4343 | 51.10 | 51.28 | 46 |
| 1524 | adamw | 1.0521 | 69.16 | 1.1299 | 61.20 | 61.23 | 46 |
| 1525 | hfd | 1.5249 | 49.80 | 1.4448 | 50.72 | 50.81 | 46 |
| 1525 | adamw | 1.0629 | 68.80 | 1.1242 | 61.03 | 61.12 | 45 |

*Train metrics are online, augmented and pre-update; train CE uses 0.05 smoothing. Test CE is unsmoothed. The clean final-checkpoint comparison below avoids these mismatches.

| Optimizer | Final train acc* mean ± SD (%) | Final test acc mean ± SD (%) | Best test acc mean ± SD (%) |
| --- | --- | --- | --- |
| hfd | 49.75 ± 0.10 | 50.88 ± 0.20 | 50.97 ± 0.27 |
| adamw | 68.88 ± 0.26 | 60.93 ± 0.34 | 61.02 ± 0.27 |

Paired AdamW−HFD test gap: 10.05 ± 0.29 pp (sample SD, n=3). Both initialization and first augmented-batch SHA256 hashes match within every pair. Seeds, loaders, augmentation, architecture, label smoothing, matrix-only weight decay, epochs, batch size and cosine schedule type match.



## Learning dynamics and generalization

![Learning curves](learning_curves.png)

| Optimizer | Test gain epochs 40→50 (pp) | Online train gain 40→50 (pp) | Final clean train (%) | Final clean train−test gap (pp) |
| --- | --- | --- | --- | --- |
| hfd | 0.81 | 1.14 | 51.60 | 0.72 |
| adamw | 0.57 | 1.42 | 67.36 | 6.43 |

The full curves distinguish the attained 50-epoch score from an asymptotic ceiling. Improvement in the final ten epochs occurs while cosine LR approaches zero; a small late slope alone cannot establish an intrinsic plateau. The standalone 10-epoch experiment has a different cosine horizon from the first ten epochs of the long run. No NaNs or divergence occurred in any completed run.



## Systems comparison

| Seed | Optimizer | Total seconds† | Train sec/epoch | Total sec/epoch† | Train examples/s | Total examples/s† | Peak allocated MiB | Peak reserved MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1523 | hfd | 454.2 | 8.47 | 9.08 | 5893 | 5496 | 247.2 | 534.0 |
| 1523 | adamw | 380.9 | 6.84 | 7.62 | 7303 | 6552 | 78.4 | 94.0 |
| 1524 | hfd | 561.1 | 10.47 | 11.22 | 4766 | 4449 | 255.9 | 554.0 |
| 1524 | adamw | 363.8 | 6.51 | 7.28 | 7664 | 6862 | 78.4 | 94.0 |
| 1525 | hfd | 593.2 | 11.06 | 11.86 | 4513 | 4207 | 255.9 | 554.0 |
| 1525 | adamw | 280.6 | 5.02 | 5.61 | 9950 | 8897 | 77.9 | 94.0 |

†Total includes epoch evaluation and monitoring inside the run; dataset/model setup and final checkpoint writes are excluded. Mean total wall-clock ratio HFD/AdamW 1.57×; training-only ratio 1.63×. Memory is process-local PyTorch allocation, not all desktop GPU memory. Hardware: NVIDIA GeForce RTX 3080.

GPU conditions changed during execution: total device memory rose from about 2.6 GiB beforehand to over 9 GiB, with another Python process present. The observed run-time ratios therefore describe this shared-machine execution and do not isolate optimizer cost. `gpu_samples.csv` records load from partway through the experiment onward.

Supplemental interleaved timing was not measured: interleaved_timing.json is absent. Per-run wall-clock, throughput and memory measurements are reported below. Optionally run current_experimentation/hfd_timing_check.py and regenerate this report.

| HFD region (10 profiled steps) | Total CUDA time (ms) |
| --- | --- |
| hfd_forward_jvp | 82.16 |
| hfd_primal | 73.47 |
| hfd_adam_actuator | 52.42 |
| hfd_local_gradients | 22.74 |
| hfd_primal | 3.71 |
| hfd_forward_jvp | 47.86 |
| hfd_local_gradients | 2.11 |
| hfd_adam_actuator | 5.18 |

| Operation | Self CUDA time (ms), 10 profiled steps |
| --- | --- |
| hfd_forward_jvp | 82.16 |
| hfd_primal | 73.47 |
| hfd_adam_actuator | 52.42 |
| hfd_local_gradients | 22.74 |
| aten::mul | 14.17 |
| void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float> > >(at::TensorIteratorBase&, at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float> > const&)::{lambda(int)#1}>(int, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float> > >(at::TensorIteratorBase&, at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float> > const&)::{lambda(int)#1}) | 11.22 |
| aten::sub | 10.82 |
| aten::copy_ | 7.61 |
| void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, std::array<char*, 3ul> >(int, at::native::CUDAFunctor_add<float>, std::array<char*, 3ul>) | 7.42 |
| aten::mm | 6.76 |

Forward JVP propagates growing B×K×W tangent banks through downstream residual blocks. Large BF16 GEMMs coexist with FP32 LayerNorm tangent reductions, dtype conversions, concatenations and dense local-gradient/Adam updates. The unmodified code allocates temporaries repeatedly. Profile timings identify costs in this implementation; they do not establish the best possible forward-only implementation. GPU contention and loader variation can affect absolute runtime.



## Scientific interpretation

- **Forward-credit correctness:** selected directional derivatives and local reconstruction pass the one-batch audit. Runtime guards establish no reverse-mode credit in these HFD training runs. BF16 accuracy later in training was not independently audited.

- **Estimator quality:** correct selected coordinates do not make the sparse full-gradient estimator low variance. Middle layers observe only 4/512 coordinates per update, scaled by 128. This is a plausible contributor to an optimization gap, not a separately identified causal effect. The frozen schedule shuffles once then cycles; conditional unbiasedness at evolving parameters is not proved.

- **Optimization dynamics:** Forward-credit audit passes and HFD learns on all three seeds; its mean final test accuracy is 10.05 percentage points behind tuned AdamW after 50 matched epochs. The comparison measures an equal-epoch budget, with separate runtime costs; longer HFD training or a longer cosine horizon has not been tested.

- **Generalization:** compare the clean train/test gaps above. Lower training fit together with lower test fit is consistent with an optimization limitation; a smaller generalization gap is not evidence of better useful generalization when absolute test accuracy is lower. No causal claim about implicit regularization is established.

- **Representation:** both methods share the same flattened residual MLP, so its inductive bias cannot explain the optimizer gap by itself. These results do not compare to CNNs/ViTs or establish the maximum accuracy of this architecture.

- **Computational efficiency:** at the measured implementation and budget, HFD costs 1.57× the total wall time of AdamW. Numerical credit correctness does not imply computational competitiveness.



## Artifacts and reproduction

Run `current_experimentation/.venv/bin/python -u current_experimentation/validate_coordinate_hfd.py --phase initial`, then `--phase full`, then `--phase profile`. Run `current_experimentation/hfd_final_evaluation.py` with the same Python, then `current_experimentation/summarize_hfd_validation.py`. CUDA access is required for execution; full runs refuse to overwrite completed seed results.

The complete `paste_back_results.json` preserves notebook bundle keys and adds all audits, all seed curves, calibration curves, clean evaluation, provenance, sample-SD aggregates, and profile results. Per-run JSON, per-epoch progress, final checkpoints, and PNG/PDF curves are adjacent. `PROTOCOL.md` documents all fairness corrections, instrumentation and limitations. Existing notebook outputs were preserved.
