# FS-2T repair release r1

Use `06_probe_fs2t_repaired.ipynb` for the repaired modern probe reference and
`05_hfd_jp_v1_reference.ipynb` / `01_hfd_latest.ipynb` for frozen/reference HFD
and its systems snapshot. The original FS-2T notebook is retained as a known-bug
historical reference; do not freeze or benchmark it as the repaired implementation.

The common workflow now supports `fs2t`, `hfd`, `adamw`, and historical `probe` (v48).
Matched FS-2T uses HFD's CIFAR/GELU/LayerNorm network and smoothing; this architecture
adapter and cosine schedule are new and unvalidated for FS-2T quality. Native gains
differ and are not claimed equally tuned. Independent 1+2KL probing remains canonical.

Commands from repository root:

```bash
python current_experimentation/backprop_free_pair/run_fs2t_release.py check &&
python current_experimentation/backprop_free_pair/run_fs2t_release.py audit &&
python current_experimentation/backprop_free_pair/run_fs2t_release.py compare --steps 390 --seeds 1519 1520
```

CPU audit results are in `fs2t_release_results/audit_cpu.json`. GPU audit and matched
training must be run manually. See the new notebook for math, caveats and gates.
The older README entries below are preserved as packaging history and may describe
the superseded v48-only wrapper; the new entry points above take precedence.

---

# Primary entry points

- `05_hfd_jp_v1_reference.ipynb`: standalone canonical HFD-JP v1.0 algorithm, full-minibatch measurements; best frozen selected estimator.
- `01_hfd_latest.ipynb`: latest audited GPU systems backend, sample16 measurements, CUDA graphs and cache-ordered GEMM.
- `04_probe_v43_fs_2t.ipynb`: modern derivative-free FS-2T probe reference.

The HFD reference notebook embeds its core. The GPU notebook uses the companion
source/audit files in the ZIP. These have different measurement sampling and
quoted benchmark depths; the table in the reference notebook explains the scope.

---

# Correction: intended modern probe pair

Start with `01_hfd_latest.ipynb` and **`04_probe_v43_fs_2t.ipynb`**.
The previous identification of v48 as the requested latest probe counterpart
was incomplete. `02_probe_mlp_latest.ipynb` is retained as the historical v48
MLP baseline; `03_probe_latest_cnn_extension.ipynb` is an independent extension.
The common training wrapper currently supports HFD/v48, not FS-2T. The FS-2T
notebook preserves its native reference model/optimizer with opt-in smoke run.

FS-2T S tracks C squared; v48 S tracks raw evidence squared. This difference
must not be hidden by shared naming. FS-2T also has a stateless full transient
update and periodic low-rank basis refresh; HFD's current decoder has neither.

---

# Backprop-free neural-network branches

Open:

1. `01_hfd_latest.ipynb`: HFD-JP v1.0 estimator, latest audited cache-ordered GPU backend.
2. `02_probe_mlp_latest.ipynb`: native ALOPEX-BIA v48 deep-MLP FastStart probe baseline.
3. `03_probe_latest_cnn_extension.ipynb`: latest numbered CNN probe extension, v70.

These are the latest relevant versions found in the repository, not a claim of
one universal version sequence. v49/v50 are CNNs, not deep MLPs. v59/v60 are
recurrent experiments, outside this package's MLP/CNN focus. v70 remains much
weaker than its AdamW control: the saved 1170-step validation means are 42.264%
vs 58.056%. Do not present extension availability as a successful transfer.

The first two notebooks share configuration, training API, validation/report
schema, GPU requirement, runtime reverse-mode guard, and section structure.
They expose native settings and an optional matched-data/dimension preset. The
latter is new and unvalidated for the probe branch. Its networks still differ
in activation, initialization, loss smoothing, site schedule, and actuator;
it is not an estimator-only comparison. No new probe-JP estimator is silently
introduced. The historical probe algorithm is preserved.

## The clocks are related but not identical

HFD updates its Jacobian prior and parameter moments every batch. At W512/r16,
an ideal isotropic prior refresh scale is roughly 32 batches for eta1; this
heuristic assumes a frozen target and does not remove minibatch noise. Adam's
beta1=.9 and beta2=.999 have approximate EMA windows 10 and 1000 steps.

MLP probe v48 updates correlation C and raw-evidence scale S when a site is
visited. FastStart rho=.90/beta=.98 correspond to about 10/50 visits; settling
rho=.95/beta=.99 correspond to 20/100 visits. A depth-L rotating-site policy
multiplies those hidden-layer clocks by roughly L minibatches. Its response
normalizer is another EMA, updated per direction chunk. FastStart then settle
is a two-phase schedule, distinct from those simultaneous memory windows.
The head uses settle parameters throughout. These are not two implementations
of a proven common two-timescale stochastic-approximation algorithm.

## Running

Open the notebooks in this repository, or extract `backprop_free_pair.zip` and
open them under `current_experimentation/backprop_free_pair/` there. Use the
existing Python environment with PyTorch/CUDA, Triton, torchvision, NumPy,
pandas and matplotlib. No packages are installed automatically. All training
and full GPU audit launchers default to disabled. Enable the explicit notebook
flags to run locally. Set `allow_download=True` in RunConfig if data are absent.

The ZIP contains notebooks, reference helpers, HFD source dependencies, and
saved provenance/audit evidence. It excludes datasets, virtual environments,
profiler traces and large trained checkpoints. Consequently the optional full
GPU trajectory audit needs the existing trained depth32 checkpoint and local
CIFAR data; notebook training does not require that checkpoint. Saved GPU
provenance is RTX3080-specific. Another GPU needs its own validation rather
than bypassing the identity gate.

The common short calibration runner saves unique run folders under
`backprop_free_pair_results/`, with source/config/split/batch hashes, model
weights, and history. It does not reproduce an entire historical registered
protocol or perform automatic model selection. Validation uses training-set
holdout data only. Its loading/logging-inclusive ms are not resident-step GPU
benchmark ms. Native historical results remain in their original artifacts.

## Implementation and tests

`probe_v48_core.py` extracts constants, model and trainer definitions from the
original v48 notebook without its loaders/launchers; the original source hash
is recorded in notebook metadata. `paired_workflow.py` wraps native HFD and
probe code in the same API. Both use the existing forward-only runtime guard;
AdamW remains an explicitly separate baseline in GPU benchmarks and v70.

CPU checks covered a guarded finite probe update, accounting of logical probe
calls, source provenance, notebook code syntax and default-cell execution.
No GPU training or new accuracy validation was performed during packaging.
