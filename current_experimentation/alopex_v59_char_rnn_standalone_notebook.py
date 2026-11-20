# %% [markdown]
# # Radical Char-RNN Credit Learning: v59 Forward Credit and Block Eligibility
#
# This notebook is the standalone experiment and reporting surface for v59. Its generated
# `.ipynb` embeds the complete data/model helpers and all v59 training algorithms, so the
# notebook can be copied and run without adjacent repository Python files. The companion
# percent source remains the readable development surface.
#
# Five matched arms are compared:
#
# - **ALOPEX-Node-CV**: antithetic hidden-preactivation perturbations with analytic local
#   and contextual control variates.
# - **ForwardTangent-CV**: manual forward JVP sketches, with the tangent scale retained.
# - **BlockRTRL-Hybrid**: exact block-local forward eligibility, a memoryless cross-block
#   mixer, and persistent Alopex/Adam-style parameter moments.
# - **AdamW-BPTT**: optimized vanilla recurrent baseline.
# - **BlockRNN-AdamW**: architecture-matched reverse-mode baseline.
#
# Earlier v57 experiments established three important facts. v57 already perturbs node
# preactivations rather than dense parameter matrices; its notebook accidentally limited
# `K` to the hidden width; and complete Hadamard cycles at `K=512` improved Alopex from
# 3.0989 to 2.9038 BPC at epoch 20 and to 2.8755 after 50 epochs. Equal-horizon AdamW still
# reached 2.7655 BPC. The remaining problem is temporal cross-talk in an activity space of
# size `sequence_length × hidden_dim`, not merely a shortage of perturbation directions.
#
# **Scientific caveat:** avoiding BPTT removes the backward gradient chain; it does not
# guarantee non-vanishing causal influence. Contractive recurrent dynamics can erase an
# early event in either a backward or forward-credit method. The temporal intervention
# plot below measures that sensitivity and makes no immunity claim.

# %%
from __future__ import annotations

import copy
import dataclasses
import importlib
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from IPython.display import display

plt.style.use("seaborn-v0_8-whitegrid")


def find_experiment_dir() -> Path:
    candidates = [Path.cwd(), Path.cwd() / "current_experimentation"]
    for candidate in candidates:
        if (candidate / "alopex_v59_char_rnn_forward_credit.py").exists():
            return candidate.resolve()
    raise FileNotFoundError(
        "Run this notebook from the repository root or current_experimentation directory"
    )


EXPERIMENT_DIR = find_experiment_dir()
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

import alopex_v59_char_rnn_forward_credit as v59

# Reload while iterating on the adjacent script.
v59 = importlib.reload(v59)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("v59 core:", Path(v59.__file__).resolve())
print("PyTorch:", torch.__version__, "| device:", DEVICE)

# %% [markdown]
# ## Reproducible configuration
#
# `demo` verifies every path quickly. `screen` is the planned 6×80-step comparison.
# `long` is the 50×200-step, three-seed experiment and is intentionally expensive.
# The long curriculum uses length 24 for epochs 1–10 and length 48 thereafter.

# %%
EXPERIMENT_MODE = "demo"  # "demo", "screen", or "long"
RUN_ALIGNMENT_TESTS = True
METHODS = ("node_fd", "tangent_cv", "block_rtrl", "adamw", "block_adamw")

PRESETS = {
    "demo": dict(
        epochs=2, steps_per_epoch=12, eval_batches=4, batch_size=8,
        seq_len=24, pairs=64, pair_chunk=64, sample_len=100,
    ),
    "screen": dict(
        epochs=6, steps_per_epoch=80, eval_batches=16, batch_size=32,
        seq_len=48, pairs=256, pair_chunk=128, sample_len=180,
    ),
    "long": dict(
        epochs=50, steps_per_epoch=200, eval_batches=32, batch_size=32,
        seq_len=48, pairs=512, pair_chunk=128, sample_len=240,
    ),
}
if EXPERIMENT_MODE not in PRESETS:
    raise ValueError(f"Unknown EXPERIMENT_MODE={EXPERIMENT_MODE!r}")
PRESET = PRESETS[EXPERIMENT_MODE]


def configured(cls, /, **updates):
    """Instantiate a dataclass using only fields supported by the installed v59 core."""

    fields = {field.name for field in dataclasses.fields(cls)}
    unknown = sorted(set(updates) - fields)
    if unknown:
        print(f"Ignoring unsupported {cls.__name__} fields: {unknown}")
    return cls(**{key: value for key, value in updates.items() if key in fields})


RUN = configured(
    v59.RunConfig,
    seed=1523,
    device=str(DEVICE),
    data_dir="./data/tinyshakespeare",
    results_dir="./results",
    batch_size=PRESET["batch_size"],
    seq_len=PRESET["seq_len"],
    epochs=PRESET["epochs"],
    steps_per_epoch=PRESET["steps_per_epoch"],
    eval_batches=PRESET["eval_batches"],
    eval_every=1,
    sample_len=PRESET["sample_len"],
)

SPEC = configured(
    v59.V59Spec,
    credit_engine="node_fd",
    pairs=PRESET["pairs"],
    pair_chunk=PRESET["pair_chunk"],
    baseline_beta=0.99,
    tangent_factorization=True,
    lr_hidden=2e-3,
    lr_head=4e-3,
    beta1=0.80,
    beta2=0.995,
    weight_decay=1e-3,
    damping_initial=0.05,
    damping_final=0.50,
    curriculum_seq_lens=(24, 48),
    curriculum_switch_epoch=10,
)

DATA = v59.load_tiny_shakespeare(RUN, EXPERIMENT_DIR)
MODEL_CFG = v59.CharRNNConfig(vocab_size=DATA.vocab_size, hidden_dim=64)
BLOCK_CFG = v59.BlockRNNConfig(
    vocab_size=DATA.vocab_size, hidden_dim=64, block_size=8, mixer_dim=60
)

display(pd.DataFrame([dataclasses.asdict(RUN)]))
display(pd.DataFrame([dataclasses.asdict(SPEC)]))
print("Vocabulary:", DATA.vocab_size, "characters")

# %% [markdown]
# ## Search space
#
# The selected benchmark above is one matched comparison, not the full hyperparameter
# claim. The promotion grid is shown explicitly so every reported winner can be traced to
# its candidate set. `EXPERIMENT_MODE="screen"` runs the configured screening candidate;
# iterate `SEARCH_SPACE` for the exhaustive sweep. Do not select on test BPC.

# %%
SEARCH_SPACE = {
    "node_fd_pairs": [256, 512],
    "tangent_cv_pairs": [256, 512, 1024],
    "forward_lr_hidden_head": [
        (0.001, 0.002), (0.002, 0.004), (0.004, 0.008), (0.008, 0.012)
    ],
    "weight_decay": [1e-4, 1e-3, 1e-2],
    "adamw_lr": [1e-3, 2e-3, 3e-3],
    "schedule": ["constant", "cosine_to_10_percent"],
    "head_damping_initial_final": [(0.05, 0.5), (0.1, 1.0)],
    "block_moments": [(0.80, 0.995), (0.90, 0.999)],
}
display(pd.DataFrame({key: pd.Series(value) for key, value in SEARCH_SPACE.items()}))

# %% [markdown]
# ## Float64 mathematical audit
#
# The core diagnostics rebuild the tiny reference and target calculations entirely in
# `torch.float64`. Exact tangent and block-eligibility signals must reach cosine ≥ 0.99
# and gain in `[0.98, 1.02]`. Node-CV is stochastic: compare replicated mean alignment and
# confidence intervals as `K` grows. A single random realization need not improve
# monotonically even when estimator variance decreases in expectation.

# %%
ALIGNMENT = None
SMOKE = None
if RUN_ALIGNMENT_TESTS:
    ALIGNMENT = v59.gradient_alignment_report(DEVICE)
    SMOKE = v59.run_smoke_tests()
    alignment_frame = pd.DataFrame(ALIGNMENT if isinstance(ALIGNMENT, list) else [ALIGNMENT])
    display(alignment_frame)
    print("Smoke tests:", SMOKE)
else:
    print("Alignment tests disabled; enable them before interpreting a long-run result.")

# %% [markdown]
# ## Train the matched methods
#
# `run_benchmark` creates matched initialization and batch-index streams. Forward-only
# arms keep `requires_grad=False` and route pseudo-gradients through persistent moment
# slots. Eligibility tensors are reset to zero at every independent batch; moment and
# contextual-baseline state persist across batches and checkpoints.

# %%
SEEDS = (1523, 1524, 1525) if EXPERIMENT_MODE == "long" else (RUN.seed,)
benchmark_t0 = time.perf_counter()
RESULTS_BY_SEED = {}
for seed in SEEDS:
    seed_run = dataclasses.replace(RUN, seed=seed)
    RESULTS_BY_SEED[seed] = v59.run_benchmark(seed_run, DATA, SPEC, methods=METHODS)
benchmark_elapsed = time.perf_counter() - benchmark_t0

# Detailed visualizations use the first seed; aggregate tables below use every requested seed.
RESULTS = RESULTS_BY_SEED[SEEDS[0]]
print(f"{len(SEEDS)} seed(s), five arms elapsed: {benchmark_elapsed:.2f}s")


def normalized_history(results: Mapping[str, Mapping[str, Any]]) -> pd.DataFrame:
    frames = []
    for key, result in results.items():
        frame = pd.DataFrame(result["history"]).copy()
        frame["method"] = result.get("method", key)
        if "val_bpc" not in frame and "val_loss" in frame:
            frame["val_bpc"] = frame["val_loss"] / math.log(2.0)
        if "val_ppl" not in frame and "val_loss" in frame:
            frame["val_ppl"] = np.exp(frame["val_loss"].clip(upper=20.0))
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


HISTORY = normalized_history(RESULTS)
SUMMARY = pd.DataFrame([v59.summarize(result) for result in RESULTS.values()])
display(SUMMARY.sort_values("best_val_bpc"))


def bpc_at_time(result: Mapping[str, Any], elapsed_sec: float) -> float:
    frame = pd.DataFrame(result["history"]).sort_values("elapsed_sec")
    bpc = frame["val_bpc"] if "val_bpc" in frame else frame["val_loss"] / math.log(2.0)
    return float(np.interp(elapsed_sec, frame.elapsed_sec, bpc))


multiseed_rows = []
for seed, seed_results in RESULTS_BY_SEED.items():
    matched_time = min(float(result["elapsed_sec"]) for result in seed_results.values())
    for key, result in seed_results.items():
        summary = v59.summarize(result)
        multiseed_rows.append({
            "seed": seed,
            "key": key,
            "method": result.get("method", key),
            "best_val_bpc": summary["best_val_bpc"],
            "matched_time_sec": matched_time,
            "matched_time_bpc": bpc_at_time(result, matched_time),
        })
MULTISEED = pd.DataFrame(multiseed_rows)
display(MULTISEED.groupby(["key", "method"], as_index=False).agg(
    mean_best_val_bpc=("best_val_bpc", "mean"),
    mean_matched_time_bpc=("matched_time_bpc", "mean"),
    seeds=("seed", "nunique"),
).sort_values("mean_best_val_bpc"))

# %% [markdown]
# ## Cross-entropy, perplexity, BPC, wall time, and memory
#
# BPC is `cross_entropy / ln(2)`, not `log2(cross_entropy)`. Equal-epoch and equal-time
# panels are both required because forward probes/JVPs and reverse-mode updates have very
# different costs. Peak memory is measured by the core runner where supported.

# %%
method_order = [result.get("method", key) for key, result in RESULTS.items()]
palette = dict(zip(method_order, plt.cm.tab10(np.linspace(0.0, 0.9, len(method_order)))))
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
for method, frame in HISTORY.groupby("method", sort=False):
    frame = frame.sort_values("epoch")
    color = palette.get(method)
    if "train_loss" in frame:
        axes[0, 0].plot(frame.epoch, frame.train_loss, "--", alpha=0.55, color=color)
    axes[0, 0].plot(frame.epoch, frame.val_loss, "-o", ms=3, label=method, color=color)
    axes[0, 1].plot(frame.epoch, frame.val_ppl, "-o", ms=3, label=method, color=color)
    axes[1, 0].plot(frame.epoch, frame.val_bpc, "-o", ms=3, label=method, color=color)
    axes[1, 1].plot(frame.elapsed_sec, frame.val_bpc, "-o", ms=3, label=method, color=color)

axes[0, 0].set(title="Cross-Entropy Loss Curve", xlabel="Epoch", ylabel="Next-character CE (nats)")
axes[0, 1].set(title="Perplexity Trend", xlabel="Epoch", ylabel="Perplexity")
axes[1, 0].set(title="Bits Per Character", xlabel="Epoch", ylabel="CE / ln(2)")
axes[1, 1].set(title="BPC versus Wall Time", xlabel="Elapsed seconds", ylabel="BPC")
for axis in axes.flat:
    axis.legend(fontsize=7)
plt.tight_layout()
plt.show()

resource_rows = []
for key, result in RESULTS.items():
    summary = v59.summarize(result)
    resource_rows.append({
        "method": result.get("method", key),
        "runtime_sec": result.get("elapsed_sec", summary.get("elapsed_sec", np.nan)),
        "peak_memory_mb": result.get("peak_memory_mb", summary.get("peak_memory_mb", np.nan)),
    })
RESOURCE = pd.DataFrame(resource_rows)
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
axes[0].barh(RESOURCE.method, RESOURCE.runtime_sec, color=[palette.get(x) for x in RESOURCE.method])
axes[0].set(title="Training Runtime", xlabel="Seconds")
if RESOURCE.peak_memory_mb.notna().any():
    axes[1].barh(RESOURCE.method, RESOURCE.peak_memory_mb, color=[palette.get(x) for x in RESOURCE.method])
    axes[1].set(title="Peak Accelerator Memory", xlabel="MiB")
else:
    axes[1].text(0.5, 0.5, "Peak-memory metric unavailable on this device", ha="center", va="center")
    axes[1].set_axis_off()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Forward eligibility and execution counters
#
# Eligibility norms diagnose trace collapse or instability. Execution counters distinguish
# finite-difference probes, tangent JVPs, analytic-local derivatives, and backward calls;
# they are more informative than calling every method a single “step.”

# %%
eligibility_columns = [
    column for column in ("eligibility_rms", "eligibility_norm", "eligibility_max")
    if column in HISTORY.columns
]
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
block_rows = HISTORY[HISTORY.method.str.contains("BlockRTRL", case=False, regex=False)]
if eligibility_columns and not block_rows.empty:
    for column in eligibility_columns:
        axes[0].plot(block_rows.epoch, block_rows[column], "-o", ms=3, label=column)
    axes[0].set_yscale("log")
    axes[0].legend()
else:
    axes[0].text(0.5, 0.5, "No eligibility aggregate was emitted", ha="center", va="center")
axes[0].set(title="BlockRTRL Eligibility Trace Norms", xlabel="Epoch", ylabel="Norm (log scale)")

counter_columns = [
    column for column in (
        "finite_difference_probes", "tangent_evaluations", "jvp_evaluations",
        "analytic_local_derivatives", "backward_calls"
    ) if column in HISTORY.columns
]
counter_rows = []
for method, frame in HISTORY.groupby("method", sort=False):
    latest = frame.sort_values("epoch").iloc[-1]
    for column in counter_columns:
        counter_rows.append({"method": method, "counter": column, "value": latest[column]})
if counter_rows:
    counter_frame = pd.DataFrame(counter_rows)
    pivot = counter_frame.pivot(index="method", columns="counter", values="value").fillna(0.0)
    pivot.plot(kind="bar", ax=axes[1], logy=True)
    axes[1].legend(fontsize=7)
else:
    axes[1].text(0.5, 0.5, "No execution counters were emitted", ha="center", va="center")
axes[1].set(title="Logical Training Work Counters", xlabel="Method", ylabel="Count (log scale)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Character sampling heatmaps and prediction probabilities
#
# Generation repeatedly evaluates the complete prefix, so this adapter works for both the
# vanilla recurrent model and BlockRNN without reaching into optimizer internals. Heatmaps
# show the full vocabulary; the top-character plot makes local competition readable.

# %%
def model_logits(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    output = model(x)
    if isinstance(output, tuple):
        output = output[0]
    return output


@torch.no_grad()
def sample_with_trace(
    model: torch.nn.Module,
    prompt: str = "ROMEO:",
    length: int = 100,
    temperature: float = 0.8,
    seed: int = 321,
) -> Tuple[str, np.ndarray]:
    model.eval()
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    generated = [DATA.stoi.get(char, 0) for char in prompt] or [0]
    trace = []
    for _ in range(length):
        x = torch.tensor([generated], dtype=torch.long, device=DEVICE)
        probabilities = F.softmax(model_logits(model, x)[0, -1].float() / temperature, dim=-1)
        trace.append(probabilities.cpu().numpy())
        generated.append(int(torch.multinomial(probabilities, 1, generator=generator).item()))
    return "".join(DATA.itos[index] for index in generated), np.stack(trace)


TRACE_LENGTH = min(100, PRESET["sample_len"])
SAMPLES, TRACES = {}, {}
for key, result in RESULTS.items():
    method = result.get("method", key)
    text, trace = sample_with_trace(result["model"], length=TRACE_LENGTH)
    SAMPLES[method], TRACES[method] = text, trace
    print("\n", "=" * 18, method, "=" * 18, "\n", text)

vocab_labels = [repr(char)[1:-1] for char in DATA.chars]
steps_to_show = min(40, TRACE_LENGTH)
fig, axes = plt.subplots(len(TRACES), 1, figsize=(18, 3 * len(TRACES)), squeeze=False)
for axis, (method, trace) in zip(axes[:, 0], TRACES.items()):
    image = axis.imshow(trace[:steps_to_show].T, aspect="auto", origin="lower", cmap="magma", vmin=0.0)
    axis.set(title=f"Character Sampling Heatmap — {method}", ylabel="Vocabulary character")
    axis.set_yticks(range(DATA.vocab_size))
    axis.set_yticklabels(vocab_labels, fontsize=6)
    fig.colorbar(image, ax=axis, label="Softmax probability")
axes[-1, 0].set_xlabel("Generated position")
plt.tight_layout()
plt.show()

selected_step = min(10, TRACE_LENGTH - 1)
fig, axes = plt.subplots(len(TRACES), 1, figsize=(18, 3 * len(TRACES)), squeeze=False, sharex=True)
for axis, (method, trace) in zip(axes[:, 0], TRACES.items()):
    probabilities = trace[selected_step]
    axis.bar(np.arange(DATA.vocab_size), probabilities, color=palette.get(method), alpha=0.85)
    axis.set(
        title=f"Prediction Probability Bar Chart — {method}, step {selected_step}",
        ylabel="Softmax probability",
    )
axes[-1, 0].set_xticks(range(DATA.vocab_size))
axes[-1, 0].set_xticklabels(vocab_labels, rotation=90, fontsize=7)
axes[-1, 0].set_xlabel("Characters in vocabulary")
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(math.ceil(len(TRACES) / 2), 2, figsize=(16, 3.8 * math.ceil(len(TRACES) / 2)))
axes = np.asarray(axes).reshape(-1)
for axis, (method, trace) in zip(axes, TRACES.items()):
    probabilities = trace[selected_step]
    top = np.argsort(probabilities)[-15:]
    axis.barh([vocab_labels[index] for index in top], probabilities[top], color=palette.get(method))
    axis.set(title=f"Next-Character Probability — {method}", xlabel="Softmax probability")
for axis in axes[len(TRACES):]:
    axis.set_axis_off()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Hidden activation grids
#
# The recurrent state is shown for every input position. For BlockRNN the additional
# memoryless mixer activity is available as `z_seq`; it is deliberately not recurrent.
# Bands and sign changes are descriptive hypotheses, not proof that a neuron implements a
# linguistic rule.

# %%
ACTIVATION_TEXT = "ROMEO:\nBut, soft! what light through yonder window breaks?\n"
valid_text = "".join(char for char in ACTIVATION_TEXT if char in DATA.stoi)
x_activation = torch.tensor([[DATA.stoi[char] for char in valid_text]], device=DEVICE)


@torch.no_grad()
def rollout_cache(model: torch.nn.Module, x: torch.Tensor) -> Mapping[str, torch.Tensor]:
    if isinstance(model, v59.BlockRNN):
        _, cache = v59.block_rollout_cache(model, x)
    elif hasattr(v59, "base_rollout_cache"):
        _, cache = v59.base_rollout_cache(model, x)
    else:
        output = model(x, return_cache=True)
        _, cache = output
    return cache


fig, axes = plt.subplots(len(RESULTS), 1, figsize=(18, 3 * len(RESULTS)), squeeze=False, sharex=True)
for axis, (key, result) in zip(axes[:, 0], RESULTS.items()):
    method = result.get("method", key)
    cache = rollout_cache(result["model"], x_activation)
    activations = cache["h_seq"][0].T.float().cpu().numpy()
    image = axis.imshow(activations, aspect="auto", cmap="coolwarm", vmin=-1.0, vmax=1.0)
    axis.set(title=f"Hidden Layer Activation Grid — {method}", ylabel="Hidden neuron")
    fig.colorbar(image, ax=axis, label="Activation")
axes[-1, 0].set_xticks(range(len(valid_text)))
axes[-1, 0].set_xticklabels([repr(char)[1:-1] for char in valid_text], rotation=90, fontsize=7)
axes[-1, 0].set_xlabel("Input text sequence position")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Temporal causal-sensitivity intervention
#
# At each lag, replace one input character and measure the change in the final next-token
# distribution. This is an architecture-neutral forward intervention: no gradient is
# required, and it applies identically to the vanilla and block cells. A small early-lag
# response means the trained state has forgotten that intervention. Forward-only learning
# cannot recover information that the recurrent dynamics no longer carry.

# %%
@torch.no_grad()
def final_distribution_intervention_profile(
    model: torch.nn.Module, x: torch.Tensor, vocab_size: int
) -> np.ndarray:
    model.eval()
    base = F.softmax(model_logits(model, x)[0, -1].float(), dim=-1)
    responses = []
    for position in range(x.shape[1]):
        changed = x.clone()
        changed[:, position] = (changed[:, position] + 1) % vocab_size
        altered = F.softmax(model_logits(model, changed)[0, -1].float(), dim=-1)
        responses.append(float(torch.linalg.vector_norm(altered - base).item()))
    return np.asarray(responses)


diagnostic_text = valid_text[-min(32, len(valid_text)):]
x_diagnostic = torch.tensor([[DATA.stoi[char] for char in diagnostic_text]], device=DEVICE)
distance_to_final = np.arange(x_diagnostic.shape[1] - 1, -1, -1)
SENSITIVITY = {}
fig, ax = plt.subplots(figsize=(12, 6))
for key, result in RESULTS.items():
    method = result.get("method", key)
    profile = final_distribution_intervention_profile(result["model"], x_diagnostic, DATA.vocab_size)
    SENSITIVITY[method] = profile
    ax.semilogy(distance_to_final, profile + 1e-14, "-o", ms=3, label=method)
ax.invert_xaxis()
ax.set(
    title="Final-Prediction Sensitivity to Single-Character Interventions",
    xlabel="Distance from final prediction",
    ylabel="Change in final softmax distribution (L2, log scale)",
)
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Acceptance audit and interpretation
#
# The result is called an Alopex victory only if BlockRTRL beats **both** tuned AdamW
# baselines by at least 0.01 mean BPC and wins at least two of seeds 1523, 1524, and 1525
# under equal-epoch and equal-wall-clock reporting. A single demo or seed cannot satisfy
# that criterion.

# %%
AUDIT_ROWS = []
for key, result in RESULTS.items():
    method = result.get("method", key)
    model = result["model"]
    AUDIT_ROWS.append({
        "method": method,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "requires_grad_parameters": sum(parameter.requires_grad for parameter in model.parameters()),
        "gradient_buffers": sum(parameter.grad is not None for parameter in model.parameters()),
        "best_val_bpc": min(row["val_bpc"] for row in result["history"]),
        "backward_calls": result["history"][-1].get("backward_calls", np.nan),
    })
AUDIT = pd.DataFrame(AUDIT_ROWS).sort_values("best_val_bpc")
display(AUDIT)

print("Interpretation rules:")
print("- Lower CE, perplexity, and BPC are better.")
print("- Compare validation-selected configurations at equal epoch and equal wall time.")
print("- Probability and activation plots are descriptive, not causal proofs.")
print("- Eligibility must reset per batch; optimizer moments and contextual baselines persist.")
print("- A decaying intervention profile is causal-memory decay, even without BPTT.")
if EXPERIMENT_MODE != "long":
    print("- This preset is not evidence for the three-seed long-run success claim.")
elif {"block_rtrl", "adamw", "block_adamw"}.issubset(set(MULTISEED.key)):
    pivot_epoch = MULTISEED.pivot(index="seed", columns="key", values="best_val_bpc")
    pivot_time = MULTISEED.pivot(index="seed", columns="key", values="matched_time_bpc")
    epoch_wins = int(((pivot_epoch.block_rtrl < pivot_epoch.adamw) &
                      (pivot_epoch.block_rtrl < pivot_epoch.block_adamw)).sum())
    time_wins = int(((pivot_time.block_rtrl < pivot_time.adamw) &
                     (pivot_time.block_rtrl < pivot_time.block_adamw)).sum())
    epoch_margin = min(
        pivot_epoch.adamw.mean() - pivot_epoch.block_rtrl.mean(),
        pivot_epoch.block_adamw.mean() - pivot_epoch.block_rtrl.mean(),
    )
    time_margin = min(
        pivot_time.adamw.mean() - pivot_time.block_rtrl.mean(),
        pivot_time.block_adamw.mean() - pivot_time.block_rtrl.mean(),
    )
    accepted = epoch_margin >= 0.01 and time_margin >= 0.01 and epoch_wins >= 2 and time_wins >= 2
    print({
        "block_rtrl_epoch_margin_bpc": float(epoch_margin),
        "block_rtrl_matched_time_margin_bpc": float(time_margin),
        "equal_epoch_seed_wins": epoch_wins,
        "equal_time_seed_wins": time_wins,
        "accepted_alopex_victory": bool(accepted),
    })
    if not accepted:
        print("Acceptance failed: report BlockRTRL-Hybrid as a forward-mode baseline, not an Alopex victory.")
else:
    print("Acceptance could not be computed because one or more required method keys are absent.")
