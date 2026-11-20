# Manual final-HFD research pass

**Completed result: HFD-JP v1.0 passes the predeclared minimum criterion on this CIFAR-10 residual MLP; strong parity is not reached.** The user's manual runs selected `jacobian_prior16` (`correction=false`). Three-seed test accuracy is 57.79 ± 0.50% versus AdamW 60.93 ± 0.34%, a 3.13-pp gap. This is a biased learned forward-credit predictor, not an unbiased control-variate estimator. See [the frozen specification and scope](HFD_JP_V1_0.md) and [the complete report](REPORT.md). Existing run records and source hashes retain their original identifiers.

## Run in order

```bash
cd /home/protim/Documents/alopex_2026
source current_experimentation/.venv/bin/activate

python current_experimentation/hfd_final_cifar10.py check
python -u current_experimentation/hfd_final_cifar10.py diagnose
python -u current_experimentation/hfd_final_cifar10.py calibrate
python current_experimentation/hfd_final_cifar10.py freeze
python -u current_experimentation/hfd_final_cifar10.py validate
python -u current_experimentation/hfd_final_cifar10.py benchmark
python current_experimentation/hfd_final_cifar10.py report
```

After `check` passes, one command can execute the remaining stages:

```bash
python -u current_experimentation/hfd_final_cifar10.py all
```

Run on the RTX 3080. Avoid competing GPU jobs for interpretable timing. Stop on an implementation/audit error; do not disable a gate. Numerical divergence or OOM of an individual calibration candidate is recorded and the predeclared candidate loop continues. Failure of the reference or correctness gate stops comparisons. Completed compatible runs are preserved. An interrupted run restarts from its seed, archiving its partial curve; optimizer state is not resumed mid-epoch.

## Stage 1: decisive controls and geometry

`hfd_final_oracle_diagnostics.py` is explicitly **not genuine HFD**. It uses reverse mode to:

- Compare the exact-gradient HFD actuator with matched AdamW over eight real CIFAR batches, including update cosine/relative error and parameter trajectories.
- Make the coordinate estimator full rank in FP32, strictly for the sanity check, and compare the resulting optimizer trajectory.
- Audit every transported logit-JVP channel for the new shared/per-example directions, in FP32 and BF16.
- Along one calibration-only AdamW trajectory, compare coordinate masks, a rank-matched coordinate control, rotated orthogonal frames, independently signed frames per example, sampling-corrected moments, and a learned-Jacobian control variate.
- Compare hidden credit, local parameter gradients and post-Adam updates, including layerwise measures. Measure hidden/parameter spectra, participation ranks, anisotropy, and cross-minibatch persistence.
- Include oracle current/previous linear decoders and previous singular subspaces as representational diagnostics. They are never eligible final algorithms.

Shadow moment comparisons share an exact reference trajectory; they are not independent training curves. Eight-step numerical anchors are not a proof of arbitrarily long bitwise equality. The FP32 update-subtraction tolerance is looser than the parameter-trajectory tolerance because tiny FP32 deltas magnify cancellation errors; all actual errors are reported.

## Stage 2: bounded, mechanistic calibration

All candidates use seed 1519, a stratified 45,000/5,000 training/validation split of the official training set, batch 128, and 20-epoch cosine schedules. The official test set is not loaded for selection. The earlier official-test results are historical context, not candidate-ranking inputs.

The first stage runs:

| Candidate | Question | Forward budget |
| --- | --- | --- |
| AdamW, LR .001 | Matched reference | Reverse-mode control |
| Original coordinate, LR .006 | Reproduce original formulation | [64,4,4,4,4,16,40] |
| Same coordinates, LR .001 | Sixfold LR confound | Same |
| Same coordinates, sampling-corrected second moment | Adam squared-observation inflation | Same |
| Uniform coordinate16, LR .001 | Allocation/rank-matched basis control | 16 per layer |
| Shared orthogonal16 | Axis geometry | 16 per layer |
| Independently signed orthogonal16 per example | Cross-example sketch-noise correlation | 16 per layer |
| Jacobian control variate16 | Predictable credit plus measured residual | 16 per layer |

The second stage always tests the predictor-only ablation. If CV16 is more than 2 validation percentage points behind AdamW (or fails), it tests CV32. This rank refinement concerns a new residual representation, not another coordinate middle-K sweep. No arbitrary LR grid or output-test tuning is performed. All candidate configurations and selection thresholds are saved before these runs.

The alternative estimators are hypotheses until calibrated. This finite, predeclared family cannot guarantee discovery of the best possible sparse-forward algorithm. Its negative conclusion is correspondingly bounded.

## Learned Jacobian control variate

For each hidden state h_i, maintain A_i ∈ R^(W×C), initially zero. The available primal feature s_b is inverse standard deviation at the final head LayerNorm. Predict hidden credit p_b = s_b A_i e_b, where e_b is the local cross-entropy output derivative.

Generate a fresh signed-Hadamard orthonormal frame U_i ∈ R^(W×r). Transport it downstream by analytic JVP to measure M_b = U_iᵀ (∂z_b/∂h_i) and d_b=M_b e_b. Decode:

```
ghat_b = p_b + (W/r) U_i (d_b - U_iᵀ p_b)
```

**After** decoding, fit the predictor using only those forward measurements:

```
A_i <- A_i + U_i [mean_b(M_b/s_b) - U_iᵀ A_i]
```

With exact JVPs and the old predictor fixed, conditional isotropy of the fresh frame makes the residual correction unbiased. It need not be low variance; that is the empirical question. The state is an estimated common downstream Jacobian, not the exact per-example Jacobian. It has O(LWC) storage (C=10 here), in addition to Adam state and the tangent bank. A large output dimension remains an unvalidated limitation.

Hidden-state credit is converted locally via GELU derivatives and the fixed residual scale; parameter gradients are batch outer products. No reverse-mode transport is used. The exact classifier gradient is computed locally from the output derivative, as in Coordinate-HFD v1.

The coordinate second-moment ablation instead multiplies squared hidden-gradient estimates by p=K/W before the Adam second-moment EMA. This corrects the idealized 1/p inflation under uniform sampling of a fixed gradient; adaptive cyclic unbiasedness is not asserted. It preserves ordinary Adam at full rank.

## Freeze and final validation

Choose highest final epoch-20 validation accuracy, breaking ties by lower validation CE. Save the exact candidate/configuration/source hashes to `frozen_algorithm.json`. Even a candidate that misses the calibration threshold is frozen as the strongest tested candidate, for a bounded negative holdout comparison. Do not revise it after seeing official-test results.

Then run HFD and matched AdamW for 50 epochs, seeds 1523,1524,1525. Reuse neither old 50-epoch runs nor the first 20 epochs of a different cosine horizon as matched controls. Match initialization/first augmented-batch hashes. Report online augmented train metrics and separate clean final-checkpoint train metrics. No missing scores are imputed for a failed run.

Predeclared success: mean final official-test accuracy within 5 pp of AdamW; strong: within 2 pp. Three-seed sample SD does not establish statistical equivalence. If the finalist fails, the report closes only the tested family/architecture/budget; it does not prove no sparse-forward method can exist.

## Efficiency and implementation scope

Benchmark W=256/512/1024 and 3/7/15 hidden transformations with sparse rank held fixed where possible. These are compute/memory measurements, **not** quality claims at other scales. Report JVP GEMM FLOPs separately from total wall time, throughput and memory. Direction banks propagate through all downstream layers, so fixed per-layer rank does not eliminate quadratic depth growth in derivative work. The implementation stores a dense Hadamard basis O(W²), which is disclosed rather than hidden as a scaling-free operation.

`hfd_final_core.py` contains the forward-only estimators and actuators, with runtime guards against backward/VJP/retained-gradient APIs and frozen parameter autograd flags. It imports no oracle code. The data/driver and oracle modules are separate. This is a reference for the residual MLP, not yet a framework-wide drop-in optimizer or an opaque black-box optimizer.

## Outputs to return

- `hfd_final_results/hfd_final_results.json`
- `hfd_final_results/REPORT.md`
- Optionally `geometry_diagnostics.json` for inspecting layerwise detail.

The report command tolerates missing stages and marks them incomplete instead of inventing a verdict. It does not require the previous experiment's supplemental timing file. A completed report begins with `FINAL HFD FOUND` or `NO COMPETITIVE SPARSE-FORWARD HFD FOUND`, according to the fixed holdout criterion.
