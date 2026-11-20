# Narrative validation r1 — manual GPU execution

The CPU audits have been executed. GPU experiments have not been run by the assistant. The user elected to run them manually after the other GPU job finishes. The fixed protocol is in `protocol.json`; the current, partial findings are in `REPORT.md`.

## Commands in order, from the repository root

Use the existing environment with Torch/CUDA, torchvision and Triton. The known working interpreter is `current_experimentation/.venv/bin/python`; substitute it for `python` if your active environment differs.

```bash
HFD_NARRATIVE_RUNNER=experiments/narrative_validation_20260908_r1/run_experiments.py

python "$HFD_NARRATIVE_RUNNER" check &&
python "$HFD_NARRATIVE_RUNNER" audit &&
python "$HFD_NARRATIVE_RUNNER" calibrate &&
python "$HFD_NARRATIVE_RUNNER" validate &&
python "$HFD_NARRATIVE_RUNNER" benchmark

python "$HFD_NARRATIVE_RUNNER" report
```

Run `report` even if a previous command fails: it reports missing stages and retains failure records. It writes `REPORT.md` and `narrative_results.zip` in this experiment directory. Return that ZIP for analysis; it includes JSON evidence and per-example predictions, without datasets or large model checkpoints.

Wait until the other GPU job has finished. The benchmark is intended to measure uncontended resident-step time; sharing the GPU invalidates that interpretation. No script kills another process or relaxes a failed numerical gate.

## What runs

| Stage | Experiment | Interpretation |
|---|---|---|
| check | Canonical HFD CPU anchors, repaired FS-2T audit, new JVP/C-S math controls | Implementation/math evidence |
| audit | CUDA math controls and latest HFD local/initial/trained-state audit | Required before training |
| calibrate | W512/H7/B128, 390 steps, seeds1519/1520: HFD-JP GPU, FS-2T probes, new forward-CS control, AdamW | Short real-data mechanism pilot, not final quality certification |
| validate | W512/H32/B128, 50 epochs, seeds1523/1524/1525: exact latest HFD-JP backend versus graph AdamW | New full-training test of the fastest kernel chain; unchanged ≤5 pp and ≤2 pp mean-gap gates |
| benchmark | Latest HFD and both optimized AdamW paths; four rotated-order windows, explicitly512 timed steps each | Fresh single-session systems measurement |
| report | Math findings, paired accuracies, full-run mean gap/95% t interval, timing and remaining gaps | No invented result for an unrun stage |

The calibration methods share model initialization, data split, augmentation stream and update horizon; all trained-batch hashes are compared. Only FS-2T versus forward-CS holds the memory and actuator fixed while changing the sensor. JP versus C/S uses different actuators/gains and is not an isolated test of those memories. The forward-CS control uses K4 JVP directions/site and the repaired FS-2T rank64/refresh8/.05 gain; it is **new code, not historical HFD v0.1**.

The complete H32 validation is six full training runs. Its wall time depends on the GPU/environment. Do not judge the whole study from the390-step pilot or retune on official-test outcomes. The current user-approved protocol does not include a full repaired FS-2T holdout campaign, a new Transformer, agent or continual-learning experiment; those claims remain unvalidated.

Final predictions include labels, predicted classes and class probabilities in fixed evaluation order. These enable paired image-level analysis later. Reusing three seeds does not make30,000 test images independent. Report training-loop times separately from resident benchmark times and process memory peaks separately from isolated optimizer state.

## Failure and restart behavior

Completed new runs can be reused only when their exact identity matches and their predictions exist. An interrupted/failed run is preserved and blocks silent reuse. Before deliberately restarting a failed seed, move its result/progress files into a separately named archival folder, or prepare a new experiment directory; do not edit a failed result into a pass. Sources changed after an audit require a new audit.

The original frozen files and results in the repository are untouched. This experiment uses its own extracted working copy. Its copied diagnostic outputs may change as they are rerun; that does not alter the inner archived freeze.

## Using the downloadable bundle elsewhere

The repository workspace is already prepared. If you unzip the manual bundle on another machine, prepare it first:

```bash
python prepare.py --data /path/to/cifar-data --checkpoint /path/to/depth32_hfd_1523_final.pt
python run_experiments.py check
python run_experiments.py audit
```

Continue with `calibrate`, `validate`, `benchmark`, then `report`. The data and trusted trained checkpoint are intentionally not bundled. The original audit chain is RTX3080/source-specific; another device can fail provenance and requires a separate port/audit rather than an identity bypass.

## CPU findings already obtained

- Full-basis JVP versus reverse-mode diagnostic oracle: relative error1.48e-16.
- Finite probe at radius1e-4 versus JVP: relative error2.36e-9, with approximately quadratic radius dependence in the FP64 fixture.
- Same C/S actuator with probe versus JVP evidence: eight-step FP32 parameter difference2.26e-5 at probe radius1e-3 with basis refresh disabled; this is a tiny sensor control, not full-training equivalence.
- Updated-C-squared scale differs sharply from raw-evidence-squared scale.
- Absolute-overlap S transport has a concrete100% relative-error formula counterexample. Testing the actual Procrustes-aligned refresh with alpha=.25 also gives4.20% relative error in a constructed case; alignment does not make it exact.
- A perfect shared mean Jacobian can miss example-specific credit; this counterexample does not establish how often it occurs on CIFAR.

The first new JVP harness attempt failed because TorchDynamo initialized its function registry inside the already-patched reverse-mode guard. Registry initialization was moved before the unchanged guard, and both CPU suites then passed. The failure JSON is retained.
