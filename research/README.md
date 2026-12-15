# Correlative learning report audit · 15 December 2026

[Read the nine chapters](https://www.protimroy.com/pro-log/alopex-thread/) · [Evidence registry](https://www.protimroy.com/pro-log/alopex-evidence/)

These chapters synthesize experiments on different tasks and cohorts. The reports below separate exact statements from measured outcomes. Same-seed replays check reproducibility. They do not add independent observations.

## Replay selected tables

From this repository revision, run the following in the repository root. The optional last argument must name a new directory. Omit it to run in temporary storage.

```sh
uv venv --python 3.12
uv pip install -r research/neural_manifold/nma_v1/requirements.txt pandas==2.2.3
uv run --no-project python research/replay_reports.py report-check
```

The [runner](replay_reports.py) checks the RC1 SHA-256, all 24 Digits weight hashes and the original three unit tests. It regenerates GCL-05/06, AND-04 (including the separate GCL-04 design calculation), VRA-13A/16A/17A and the tanh rotation study. The runner checks the SHA-256 of selected tables against the archived files. VRA inputs are regenerated with a new reconstruction helper from the archived VRA-12A code. The three first-passage weight arrays matched exactly. The feature study includes its [protocol](feature_rotation/protocol.md) and [paired summary](feature_rotation/paired.csv). The older [GCL-07](general_correlative_learning/GCL07) and [AND-06](associative_neural_dynamics/AND06) packages have separate verification instructions.

The audit used Linux, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 and pandas 2.2.3. Floating point libraries and CSV formatting can affect byte comparisons. Timing runs are machine dependent. Read [the NMA instructions](neural_manifold/nma_v1/README.md) before running a new benchmark. The 180 original endpoints, validation curves and pilots are provided for reanalysis. The full timing matrix was not rerun. Host paths were removed from environment metadata. Original workspaces, checkpoints and unrelated archives remain private.

## Findings by chapter

| Chapter | Correction and evidence |
|---|---|
| I | [Lagged scale](consequence_driven_variation/VRA04_report.md) starts at 0.001 with zero stored difference. The OU reward is R(θ). The historical Bia recurrence remains unverified. |
| II | [GCL-03](general_correlative_learning/GCL03_theory.md) and [GCL-04](general_correlative_learning/GCL04_theory.md) supplement the historical reader. Equal histories can hide transverse curvature. Equal rank can hide unequal information. |
| III | v43 used all 1,024 unnormalized scrambled Hadamard rows with per-example sign flips. The [public evidence](https://www.protimroy.com/pro-log/alopex-partial-negative-result/) gives convolutional gaps of 51.948 − 39.144 = 12.804 and 58.056 − 42.264 = 15.792 percentage points. [GCL-07](general_correlative_learning/GCL07_theory.md) uses η/Q. |
| IV | [RC1](neural_manifold/nma_v1/README.md) samples new signs. Passive regression can differ from the projected weight map. [BENCH-03B-S1](neural_manifold/nma_v1/BENCH03B_S1_report.md) shows reference deterioration under the inherited schedules. The cause remains unidentified. |
| V | Diagonal curvature is independent of persistence at fixed step amplitude. [GCL-05](general_correlative_learning/GCL05_theory.md) uses identity marginal covariance. [GCL-06](general_correlative_learning/GCL06_theory.md) uses unit variance and R(x) = sin(0.4 + 0.6x) + 0.1x². |
| VI | [AND-06](associative_neural_dynamics/AND06) compares an unrestricted lift with a shared product dictionary. A fixed-span argument cannot establish strict containment for all learned dictionaries. |
| VII | [VRA-13A](consequence_driven_variation/VRA13A_report.md) distinguishes the previous finite change from the derivative at the endpoint. Curvature can separate their signs. |
| VIII | [AND-04](associative_neural_dynamics/AND04_report.md) uses d = 32 and an uncentered second moment. [VRA-16A](consequence_driven_variation/VRA16A_report.md) includes all four arms. [VRA-17A](consequence_driven_variation/VRA17A_report.md) zeroes weights and biases. |
| IX | The two design studies are explicitly cross-referenced. The [feature rotation diagnostic](feature_rotation/protocol.md) is complete. Future reuse remains a proposal. |

The site also removes repeated numerical text in the meter fallback. The current Chapter I punctuation and the starts of the IV and VI conclusions were already corrected before this audit. The reports retain all earlier negative decisions.
