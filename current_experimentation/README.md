# Archival Supervised, HFD, CNN, and Char-RNN Experiments (`current_experimentation`)

> **Program status (November 2026): Closed / Archival.**  
> From-scratch supervised and sequence-modeling experiments in this repository are complete and frozen for publication provenance. **Do not edit existing `hfd_*.py` modules, `backprop_free_pair/*`, or `results_alopex_bia_cnn_bridge_v70/` CSVs**—their SHA-256 digests are enforced by `../hfd_prior_diagnostic_results/prior_diagnosis.json` and `../publications/backprop_free_review_v2/verify_review.py` (224 workspace consistency checks).

## Artifact families in this directory

| Family | Key files | Final outcome / boundary |
|---|---|---|
| Canonical & scaled learned credit (`HFD-JP`) | `hfd_final_*.py`, `hfd_jp_scaling*.py`, `backprop_free_pair/05_hfd_jp_v1_reference.ipynb` | Passes `<= 5 pp` practical gate on CIFAR-10 `W512/D7` (`3.13 pp`), `W1024/D7` (`3.01 pp`), `W2048/D7` (`4.12 pp`), and `W512/D16` (`4.37 pp`); fails at `W512/D32` (`5.16 pp` gap) |
| Layerwise oracle Jacobian diagnosis | `hfd_prior_diagnostic.py`, `hfd_prior_oracle.py` (`../hfd_prior_diagnostic_results/`) | Proves `W512/D32` deficit comes from input-conditioned Jacobian variation (`0.998` cos at stage 31 → `0.675` at stage 0; oracle `fresh_mean` `0.721`) |
| GPU systems & Triton kernel chain | `hfd_gpu*.py`, `hfd_triton_core.py`, `hfd_graph*.py`, `hfd_gemmcache*.py`, `backprop_free_pair/01_hfd_latest.ipynb` | Resident-step latency `5.203 ms` vs `2.104 ms` (`2.473×`); kernel work closed |
| Repaired derivative-free `FS-2T` | `backprop_free_pair/fs2t_core.py`, `fs2t_audit.py`, `06_probe_fs2t_repaired.ipynb` | CPU/CUDA math checks pass; paired 390-step JVP substitution (`Forward-CS`) changed validation accuracy by `+0.04` / `-1.94` pp (`28.75%` vs `29.70%`) |
| CIFAR-10 CNN & AirBench probes | `alopex_v43_airbench_*`–`v52_*`, `alopex_bia_cnn_bridge_v61`–`v70` | `v70` length ladder (390 → 1,170 steps) widened first-order gap from `12.80` to `15.79` pp; closed |
| Char-RNN temporal activity credit | `alopex_v53_*`–`alopex_v60_char_rnn_temporal_codes_standalone.py` | Clean-room `v60` DCT × Hadamard + `BlockRTRL` archived below; no further from-scratch RNN runs planned |

---

## Correlative and forward-credit char-RNN notes (`v56`–`v60`)

The current clean-room implementation is
`alopex_v60_char_rnn_temporal_codes_standalone.ipynb`, generated from the
self-contained percent source
`alopex_v60_char_rnn_temporal_codes_standalone.py`. It imports no earlier
experiment module. Regenerate it with:

```bash
uv run python build_v60_standalone_notebook.py
uv run python -m unittest test_v60_math.py -v
```

v60 compares one exact local-only activity-credit arm with a DCT x Hadamard
temporal decoder at K=64,128,256,512. The decoder samples complete hidden
Hadamard bases in randomized orthonormal temporal modes, so the scale is
`TH/K=T/C`; a fixed low-frequency subset is explicitly labeled as biased.
Contextual baselines and tangent state factorization have been removed.

The same notebook contains vectorized exact block-local RTRL using
`scatter_add_`, batched spectral projection, leak timescales no longer than 32
tokens, per-arm/per-epoch atomic checkpoints, family-wise successive halving,
tuned vanilla and parameter-matched block AdamW controls, and the registered
three-seed 50x200 launcher. The fp64 audit gives cosine/gain 1.0 for both the
full-rank temporal decoder and BlockRTRL against BPTT.

No v60 victory is claimed before the registered optimized multi-seed gate. A
failed gate remains labeled a forward-mode baseline, and forward-only credit
does not imply that causal sensitivity decay has disappeared.

## v59 predecessor

The previous implementation is `alopex_v59_char_rnn_forward_credit.py`. It
preserves v57 and exposes three explicitly different forward-only methods:

- `ALOPEX-Node-CV`, using antithetic preactivation interventions;
- `ForwardTangent-CV`, using exact manual directional JVPs;
- `BlockRTRL-Hybrid`, using exact block-local forward eligibility.

It also includes vanilla and architecture-matched AdamW controls. Run:

```bash
uv run python alopex_v59_char_rnn_forward_credit.py --mode smoke
uv run python alopex_v59_char_rnn_forward_credit.py --mode benchmark
uv run python alopex_v59_char_rnn_forward_credit.py --mode screen --screen-limit 1
uv run python test_v59_math.py
```

The standalone reporting workflow is
`alopex_v59_char_rnn_standalone.ipynb`; its percent-format source is
`alopex_v59_char_rnn_standalone_notebook.py`. The generated notebook embeds the
v53 helpers and complete v59 core, so it can be copied and run without adjacent
experiment files. Regenerate it with `build_v59_standalone_notebook.py`. The
default preset is a small five-arm demo; the 50-epoch, three-seed preset is
intentionally expensive.

The fp64 oracle verifies exact tangent and BlockRTRL signals against BPTT,
contextual control-variate scaling, trace reset, no-grad behavior, and recurrent
spectral/Jacobian bounds. The replicated Node-CV smoke diagnostic improves mean
activity-credit cosine from 0.680 at K=8 to 0.880 at K=32.

No long-run v59 win is claimed yet. The acceptance gate remains a mean 0.01 BPC
advantage over both tuned AdamW controls in at least two of three seeds, reported
at equal epoch and equal wall time. Forward-only execution also does not imply
that causal sensitivity cannot decay.

## v57 baseline

The previous runnable iteration is `alopex_v57_char_rnn_temporal_activity.py`.
It trains the recurrent/input path with forward-only temporal activity probes
and uses an analytic local cross-entropy signal for the output head. Autograd is
used only in the smoke-test estimator diagnostic.

Run from this directory:

```bash
uv run python alopex_v57_char_rnn_temporal_activity.py --mode smoke
uv run python alopex_v57_char_rnn_temporal_activity.py --mode benchmark
uv run python alopex_v57_char_rnn_temporal_activity.py --mode adam
```

For the fully standalone visualization workflow, open
`alopex_v57_char_rnn_standalone.ipynb`. It embeds data loading, both optimizers,
matched training, text generation, probability plots, hidden-activation grids,
and the BPTT-versus-forward-credit diagnostic. The companion percent-format
source is `alopex_v57_char_rnn_standalone_notebook.py`.

The benchmark defaults to Tiny Shakespeare, hidden size 64, K=64 antithetic
activity pairs, six epochs of 80 steps, and a 24-to-48-token curriculum. Results
are written to `results/` with the complete run/model/optimizer configuration.

## Current result

Across paired seeds 1523-1525, v57 wins final validation quality in two seeds.
Mean BPC is 3.28364 for v57 versus 3.29081 for matched AdamW, a 0.00716 BPC
advantage. Both use identical initialization, training-window generator,
curriculum, label smoothing, fixed validation windows, and epoch/step budget.

This is preliminary matched-step evidence, not a statistically resolved general
win: three seeds are insufficient and the paired confidence interval includes
zero. v57 is also 39% slower on mean (25.24s versus 18.15s) and uses 128
activity candidates per step. The comparison is data/objective/step matched,
not equal-compute: v57 uses 129 logical forward equivalents per optimizer step,
whereas AdamW uses one forward and one backward.

The full method is forward-only/no-backward, but it is a hybrid: the recurrent
and input signals are correlative estimates, while the output head uses a
manually derived exact softmax-cross-entropy signal.

## What v57 changes

- independent temporal signs instead of reusing one activity probe at every
  timestep;
- causal suffix-loss credit for lower-variance delayed recurrent credit;
- correct `/B` eligibility reconstruction (the sequence loss already includes
  its `1/T` normalization);
- exact local analytic head signal with feature-space preconditioning;
- simultaneous updates of all tensors from one base and one fused candidate
  rollout per step;
- tangent recurrent updates with emergency spectral projection;
- matched AdamW harness and fixed evaluation windows.

## What v56 fixed

- raw, chunk-invariant central-difference coefficients;
- independent matrix and bias probes, with function-space-matched bias scale;
- fixed K instead of the invalid `mean(abs(coeff))/std(coeff)` controller;
- fixed validation windows and explicit best/final models;
- logical forward/token accounting;
- recurrent projection with recurrent-only clip/scale diagnostics;
- estimator tests for direction, gain, gradient-free buffers, and synthetic
  loss improvement.

v56 remains the corrected parameter-space SPSA baseline. Its best saved result
is 3.619 BPC in about 19 seconds on the RTX 3080.
Exact values and configs are in the timestamped JSON artifacts; CUDA results
have small run-to-run nondeterminism.

## Archival maintenance items

- [x] Freeze `HFD-JP`, `FS-2T`, `v70` CNN, and `W512/D32` prior-diagnostic evidence into publication bundles.
- [x] Document the zero-residual bug for naive in-span Oja updates (`P_b y_b y_b^T - P_b(y_b y_b^T) == 0`) in `../docs/alopex_master_log.md`.
- [ ] Keep all frozen `.py` modules and result folders read-only so `python ../publications/backprop_free_review_v2/verify_review.py` continues to pass.
- [ ] Route any future hybrid black-box overlay experiments to `../alopex-u/` rather than adding `v71+` notebooks here.
