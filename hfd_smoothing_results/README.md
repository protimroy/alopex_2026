# Prior smoothing calibration experiment

Run from the repository root on the local CUDA GPU:

```bash
python current_experimentation/hfd_smoothing.py check
python current_experimentation/hfd_smoothing.py audit
python current_experimentation/hfd_smoothing.py frozen
python current_experimentation/hfd_smoothing.py calibrate
```

The experiment depends on the existing validated batched backend, selected tile
configuration, and prior-diagnostic checkpoints for seeds 1519/1520 at epochs
5/20. Source hashes are checked before use. Existing experiment files are not
modified. Completed compatible cases are reused; interrupted cases restart.

## Single change

Compare prior update rates eta=1 (current control) and eta=0.25:

```
current_hidden_credit = scale * (loss_credit @ A.T)
observed = mean_sample(JVP / scale)
A += eta * U @ (observed - U.T @ A)
```

Credit is decoded before the prior update. Width 512, depth 32, rank 16,
16 sampled tangent examples, batch 128, and all other optimizer settings remain
fixed. Smoothing adds no channels or JVP evaluations. This is a biased predictor;
there is no residual correction or unbiased-credit guarantee. The hypothesis is
that smoothing reduces measurement noise enough to offset slower adaptation.

## Checks and frozen-weight diagnostic

`check` verifies on CPU that the rate changes the prior increment but not the
current-step gradients. It does not validate CUDA kernels.

`audit` verifies CUDA graph versus eager eta=0.25 trajectories over 25 steps,
including queue refills and varying learning rates. Parameters, priors, and each
Adam moment group are checked separately. Capture must restore state and RNG.

`frozen` starts both rates from identical saved priors at each checkpoint and
holds all model parameters fixed for 512 prior updates. Both receive the same
directions, sample indices, and measured JVPs. It reports steps 0/32/128/512 on
separate clean and augmented input streams. Frozen parameter hashes are checked.
This removes weight drift from the comparison; it does not remove distribution
differences between clean and augmented examples.

Reverse-mode instrumentation is imported only inside `frozen`, to obtain held-out
reference credit and a clean fresh-mean reference. Prior updates use only JVPs.
Reference fits use 1024 clean calibration-training examples; scoring uses 512
disjoint validation examples, shuffled explicitly. Five layers (0,7,15,23,31)
report hidden, parameter-gradient, and Adam-update fidelity. Shadow updates use
the saved HFD moments and LR=0.001: these are local diagnostic comparisons, not
AdamW training trajectories. No reference information enters either prior.

## Moving-weight calibration

`calibrate` trains eta=1, eta=0.25, and matched graph/fused AdamW for 20 epochs on
each of seeds 1519 and 1520, using the existing 45k/5k training/validation split.
Initialization and first augmented minibatch hashes must agree. HFD retains the
runtime forward-only guard; AdamW is explicitly the reverse-mode control.
The official test set is not used.

The fixed advancement criterion is at least **0.5 percentage points mean
validation improvement over eta=1**, with neither calibration seed worsening.
This is a calibration gate, not the final competitiveness criterion. Final
three-seed validation and the existing <=5 pp AdamW gap criterion remain required
before claiming success. Timing here includes data loading and logging and is
not a replacement for the resident-input benchmark.

Inspect `audit.json`, `frozen_results.json`, and `smoothing_results.json`.
Per-checkpoint diagnostics and per-method training curves are also saved.
