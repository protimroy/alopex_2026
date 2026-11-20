# Coordinate-HFD v1 external validation

This is a fresh execution of `current_experimentation/coordinate_hfd_v1_cifar10_rtx3080.ipynb`. Earlier notebook outputs and the existing results under `current_experimentation/hfd_cifar10_results` are not included in the new experiment.

## Frozen experiment

3072 → GELU(512) → six residual blocks → LayerNorm → linear(10), 3,154,442 parameters. LayerNorm has no learned affine parameters, matching the supplied notebook. Residual scale 0.5; K=[64,4,4,4,4,16,40]; HFD LR 0.006; FP32 parameters and moments; BF16 tangents; Adam betas 0.9/0.999 and epsilon 1e-8. The extracted core retains the notebook's exact mathematical operations and fixed, initially shuffled cyclic coordinate schedule. No HFD hyperparameter tuning or systems rewrite is performed.

Real locally cached torchvision CIFAR-10 is checked by its dataset loader. Training uses crop with padding 4, horizontal flip, and normalization mean=(0.4914,0.4822,0.4465), std=(0.2470,0.2435,0.2616); evaluation uses normalization only. Batch size 128, four loader workers, drop_last=True (49,920 training examples per full epoch). No gradient accumulation. TF32 disabled for both methods. CPU thread count is six.

## Fairness corrections and instrumentation

1. **Original behavior:** HFD decays matrices only; notebook AdamW decays matrices and biases. **Root cause:** differing parameter-group policies. **Change:** AdamW uses 0.01 decay for matrices and zero for biases, matching frozen HFD. **Why HFD is unchanged:** only the baseline parameter grouping changes.
2. **Original behavior:** AdamW LR chosen by best official-test accuracy during calibration. **Root cause:** test-set reuse for hyperparameter selection. **Change:** calibration seed 1519, stratified 45,000/5,000 split of the official training set (500 validation images per class); select highest final epoch-10 validation accuracy, with lower validation loss breaking ties. Each candidate starts identically. Retrain on all 50,000 training images after selection. **Why HFD is unchanged:** affects only baseline selection, not HFD training or credit. JSON retains notebook-style `test_*` keys for calibration records but explicitly labels their split as `held_out_training_validation`.
3. **Original behavior:** final train metrics are online, augmented, label-smoothed; test loss is unsmoothed. **Change:** retain those definitions and label them, also record smoothed evaluation loss. Final checkpoint evaluation on normalized, unaugmented training data is added separately for comparable generalization gaps. This does not update parameters.
4. **Original behavior:** HFD relies on no_grad and source inspection; finite checks are based only on epoch loss. **Change:** HFD parameters have requires_grad=False; reverse-mode and gradient-retention/hook entrypoints raise during every HFD run; finite batch loss and epoch parameter/moment checks; assert no parameter .grad; assert FP32 parameters/moments. These checks do not change the estimator or updates.
5. **Original behavior:** timing mixes training and evaluation in summary statistics. **Change:** CUDA synchronization at timing boundaries; report training-only and training-plus-evaluation measurements separately; preserve notebook-style metrics. Add first-batch and initialization hashes, full curves, atomic per-epoch progress files and final checkpoints.

## Sequence and decision rules

1. One real batch, seed 1523, size 32. One reverse-mode computation shared by BF16 and FP32 JVP audits and local/head gradient checks. BF16 minimum cosine must exceed 0.999; relative error under 1% is preferred.
2. Fresh seed 1523, 100 HFD updates; cosine horizon 100 updates, matching notebook. No tuning.
3. Fresh HFD seed 1523 for 10 epochs; four AdamW candidates (1e-4,3e-4,1e-3,3e-3), calibration seed 1519 for 10 epochs on the held-out split; then selected AdamW seed 1523 for 10 epochs on the full training set.
4. If finite HFD test accuracy exceeds 20%, run both optimizers for 50 epochs each, paired seeds 1523,1524,1525. Interleave HFD/AdamW by seed to reduce drift in machine conditions. Each run starts anew and uses its own 50-epoch cosine horizon. Final official-test accuracy is the comparison endpoint; best test accuracy is descriptive, not model selection.
5. Profile a separate warmed-up HFD execution; exclude this from training timings. Evaluate final checkpoints without augmentation for train/test generalization gaps. Do not run W=1024.

## Reporting conventions and limits

Accuracy is a fraction in JSON and percent in the report; differences are percentage points. Aggregate standard deviations use sample SD (ddof=1), across three seeds. Peak VRAM is PyTorch allocated memory in MiB, with reserved memory reported separately; it excludes other processes and driver allocations. Throughput based on total run time includes evaluation; training-only throughput is separate.

Correct JVPs establish forward-credit implementation correctness, not estimator quality or convergence. The notebook shuffles each layer once and repeats that permutation cyclically; it does not reshuffle every pass. W/K gives unbiased sparse coordinate estimates for uniform sampling at a fixed gradient; adaptive cyclic training does not establish conditional unbiasedness. Preserve this schedule and disclose the limitation.

The 10-epoch and 50-epoch cosine schedules have different horizons: epoch 10 of a 50-epoch run is not directly comparable to the end of a 10-epoch run. Three seeds and a fixed 50-epoch budget cannot establish an asymptotic ceiling or an architecture-wide impossibility result.
