# Manual Coordinate-HFD bandwidth sweep

No GPU experiment was launched while preparing this sweep. The schedule checks run on CPU; each new budget must pass the manual GPU audit before training.

From the repository root, run each command only after the preceding command succeeds:

```bash
source current_experimentation/.venv/bin/activate
python current_experimentation/hfd_bandwidth_sweep.py check-schedule
python -u current_experimentation/hfd_bandwidth_sweep.py audit
python -u current_experimentation/hfd_bandwidth_sweep.py run
python current_experimentation/hfd_bandwidth_sweep.py summarize
```

The default run executes six arms, all seed 1523, all 20 epochs from initialization with a 20-epoch cosine horizon:

| Arm | K | Probes | Schedule |
| --- | --- | --- | --- |
| k4 | [64,4,4,4,4,16,40] | 136 | Original fixed cyclic |
| k8 | [64,8,8,8,8,16,40] | 152 | Original fixed cyclic |
| k16 | [64,16,16,16,16,16,40] | 184 | Original fixed cyclic |
| k32 | [64,32,32,32,32,16,40] | 248 | Original fixed cyclic |
| k16_reshuffle | [64,16,16,16,16,16,40] | 184 | Only layers 1–4 reshuffle each complete 32-step cycle |
| adamw | — | — | Backprop reference, prior held-out-selected LR |

HFD LR remains 0.006. Width, architecture, residual scale, batch size 128, augmentation, label smoothing, decay policy, Adam moments, dtypes, and forward-credit implementation stay unchanged. The existing strict reverse-mode guard remains active in every HFD training run. The reshuffle arm has exactly the same first coordinate cycle as its fixed counterpart, uses independent per-layer RNGs, and does not change the input/late/final-layer schedules.

The proposed [64,32,32,32,32,32,40] high arm changes layer 5 as well as the four middle layers. Keep it as a separate optional intervention, compared against the controlled 248-probe arm:

```bash
python -u current_experimentation/hfd_bandwidth_sweep.py run --arms high264
python current_experimentation/hfd_bandwidth_sweep.py summarize
```

Completed arms are checked against their configuration, source hashes, length, LR and checkpoint, then skipped automatically. An interrupted arm restarts from initialization and its partial curve is archived. No existing W=512 validation results are overwritten. Source changes after the sweep audit require a new audit; source changes after completed arms require a separate experiment directory rather than mixing implementations.

The one-batch audit shares one reverse-mode reference among all HFD budgets. It reports BF16 cosine/error by layer for every arm and blocks training if any minimum cosine fails to exceed 0.999. The previous local-gradient reconstruction and actuator mathematics are reused without modification. The new reshuffle schedule has separate CPU tests for cycle coverage, uniqueness, reproducibility, unchanged non-middle layers and preservation of global RNG state.

Primary exploratory endpoint: final online augmented smoothed training CE. Inspect training accuracy, descriptive official-test curves, and time/memory costs as well. Do not select a winner by a lucky best-test epoch. The summary retains full curves, checks matched initialization/first augmented batch, and marks missing default arms as partial. Accuracy uncertainty cannot be estimated from one seed. Confirm a preselected follow-up configuration across seeds before making a robust claim.

Interpretation limits:

- The prior clean final-checkpoint training accuracies were HFD 51.60% versus AdamW 67.36%, supporting an optimization shortfall even with matched evaluation transforms.
- Initial-batch derivative agreement does not prove correct numerical credit at every later training state.
- Increasing K changes refresh frequency, sparsity, estimator variance, and the inputs to Adam's moments together. Monotonic improvement supports sensitivity to coordinate budget, not unique causal identification of refresh rate or representation rank.
- Reshuffling is not automatically conditionally unbiased at adaptive parameters. This arm tests schedule sensitivity.
- Little improvement would not prove the coordinate basis is the culprit; horizon, fixed LR and sparse-update moment dynamics remain alternatives.
- The fixed-order run sequence on a shared GPU limits causal runtime comparisons. Use accuracy-versus-epoch and measured time separately.

Outputs: `paste_back_results.json`, `REPORT.md`, `learning_curves.png`, per-arm JSON/progress/checkpoints, audit and schedule checks. The supplemental interleaved-timing file from the previous experiment is not required.
