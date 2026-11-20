# HFD-JP with sampled prior measurements (experimental)

Training batch remains 128, width512, depth32, rank16 at every hidden stage.
The FP16 tangent kernel and FP32 persistent state are unchanged. Each step:

1. Compute the full primal cache for all 128 examples.
2. Draw 16 indices uniformly without replacement using an independent RNG.
3. Transport the original rank16 directions on those cached examples only.
4. Decode credit for all 128 examples from the old priors.
5. Update each prior with the sample mean of its normalized measurements.
6. Reconstruct full-batch local parameter updates and apply the existing actuator.

The mathematical operations are:

    credit_b = scale_b * (lossgrad_b @ A.T), for every b in the training batch
    observed = mean_{b in S}(JVP_b / scale_b)
    A += U @ (observed - U.T @ A)

Credit is materialized before modifying A. No residual correction is used.
The sample mean is unbiased for the current full-minibatch measurement mean,
conditional on the current model and directions. This does not make the learned
credit predictor unbiased or guarantee the same optimizer trajectory. FP16
rounding remains. The old 128-example measurement formulation is the control.

Direction RNG is unchanged; sample RNG seed is training seed + 314159. Sampling
occurs outside CUDA graph replay; gathering and all training operations are
captured. Capture warmup consumes neither RNG and restores parameters, moments
and priors. The full-sample audit uses canonical ordered indices 0..127.

Run manually from the repository root:

```bash
python current_experimentation/hfd_sample.py check
python current_experimentation/hfd_sample.py audit
python current_experimentation/hfd_sample.py benchmark
python current_experimentation/hfd_sample.py calibrate
```

The CPU check exhaustively averages all size2 subsets of a size4 minibatch to
verify the measurement-mean identity; checks full-sample equivalence and that
all examples receive old-prior credit. CUDA audits check gathered versus full
transport, full-sample optimizer equivalence, sampled graph/eager trajectories,
exact fresh-index sequences, warmup state restoration and finite states. They
cover initialization and the trained depth32 checkpoint. Numerical relative
error gates are 1e-4 for these implementation equivalences. They do not demand
that subsampled learning match the full-measurement trajectory.

Benchmark: four rotated rounds, 50 full steps each; current full-batch FP16 HFD
graph replay, sampled HFD graph replay, fused AdamW and fused graph AdamW.
Identical resident batches and initialization; shared FP32 primal policy, TF32
off. Sampling and graph copies are included; warmup/capture is separate.

Calibration: seeds1519/1520, 20 epochs each, using the existing 45k/5k training
split and a matched 20-epoch cosine schedule. Three methods: full-measurement
FP16 HFD graph, sampled HFD graph, and AdamW graph. No official test data.
Final-epoch results, no best-epoch selection. The fixed gate is mean degradation
of at most 1 percentage point versus full-measurement HFD and faster median
steps. This gate is only for proceeding to final validation; it is not a changed
AdamW competitiveness criterion. Completed compatible calibration runs are reused;
interrupted runs restart from initialization. All controls and negatives remain.

If calibration passes, run:

```bash
python current_experimentation/hfd_sample.py train
```

This trains sampled HFD and the faster audited AdamW implementation for 50 epochs
on seeds1523/1524/1525, retaining the original 5 pp and 2 pp mean-gap criteria.
It checks that the benchmark associated with calibration is unchanged and the
sampled implementation won timing. Results are written to `hfd_fair_results.json`
in this folder. No claim of success follows from timing or numerical audits alone.

Send `audit.json`, `benchmark.json`, and `calibration.json` from this folder.
No existing hashed implementation or result file is modified.
