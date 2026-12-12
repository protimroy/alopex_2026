# Neural Manifold ALOPEX v1.0rc1
Research CPU reference of the frozen nominal MECH37 learner. Not a production optimizer, not an original Bia reproduction, not Noise compliant (recursive approximate feedback). No hidden-layer exact BP or autodiff in `nma/learner.py`; benchmark baselines are isolated in `nma/baselines.py`.

## Run (Python 3.13 tested)
```sh
uv venv --python 3.13
uv pip install -r requirements.txt
uv run --no-project python -m unittest discover -s tests -v
uv run --no-project python benchmark.py --output new_results
```
Or install requirements into any compatible virtual environment and invoke Python directly. The parity test checks 24 frozen weight hashes from MECH37, exact in the recorded numerical environment; alternative BLAS/library builds may not be bitwise identical. The three unit tests include a static credit-path check and numerical smoke test, not a formal proof of gradient independence.

`benchmark.py --datasets digits synthetic breast_cancer --depths 4 8 --seeds 380000 380001 380002 --steps 400 --output new_results` runs the initial matrix. For MNIST/Fashion-MNIST supply an existing NPZ with `x_train,y_train,x_test,y_test` as image arrays (0–1 or 0–255) via `--datasets npz --npz PATH`; no download is performed. Model is tanh MLP only. The adapter is not yet validated on MNIST/Fashion-MNIST. Do not overwrite retained results. All compared arms use shared train/validation/test and batch streams, fixed historical rates, independent CPU timing pilots. Budget mode is nondeterministic in update count.

`results/all_runs.csv`, `all_curves.csv`, `all_pilots.csv`, `summary.csv` are the merged 180-run benchmark. `results/metadata.json` and `results/tabular/metadata.json` document the actual two execution segments. See `PROTOCOL.md` and `BENCH01_report.md` for scope, interruption and findings.