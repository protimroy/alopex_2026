# %% [markdown]
# # Standalone Char-RNN: Temporal-Activity Alopex vs AdamW
#
# This notebook trains a character-level recurrent neural network on Tiny Shakespeare
# with two matched methods:
#
# - **AdamW + BPTT**: conventional reverse-mode gradients.
# - **Temporal-Activity Alopex**: forward-only antithetic activity perturbations for
#   recurrent/input credit, plus a manually derived local cross-entropy signal for the
#   output head.
#
# Both arms use the same initialization, minibatch stream, curriculum, label smoothing,
# validation windows, epoch count, and optimizer-step count.
#
# The notebook produces:
#
# 1. next-character cross-entropy curves;
# 2. perplexity and bits-per-character (BPC) trends;
# 3. character-probability heatmaps and vocabulary bar charts;
# 4. next-character probability charts;
# 5. hidden-neuron activation grids;
# 6. a BPTT gradient-decay versus direct forward-credit diagnostic.
#
# **Scientific caveat:** Alopex uses no backward gradient chain, so its parameters never
# receive `.grad` buffers. That does not guarantee that early events always have strong
# causal influence. Contractive recurrent dynamics can make both exact gradients and
# direct perturbation responses small. The final diagnostic measures this instead of
# assuming immunity to vanishing credit.

# %%
from __future__ import annotations

import math
import random
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import display

plt.style.use("seaborn-v0_8-whitegrid")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch:", torch.__version__, "| device:", DEVICE)

# `demo`: fast smoke run; `reproduce`: matched v57 experiment; `long`: extended training.
EXPERIMENT_MODE = "reproduce"  # change to "demo" or "long"
PRESETS = {
    "demo": dict(epochs=3, steps_per_epoch=30, n_pairs=16, eval_batches=8),
    "reproduce": dict(epochs=6, steps_per_epoch=80, n_pairs=64, eval_batches=16),
    "long": dict(epochs=20, steps_per_epoch=200, n_pairs=64, eval_batches=32),
}
if EXPERIMENT_MODE not in PRESETS:
    raise ValueError(f"Unknown EXPERIMENT_MODE={EXPERIMENT_MODE!r}")
PRESET = PRESETS[EXPERIMENT_MODE]


@dataclass(frozen=True)
class RunConfig:
    seed: int = 1523
    batch_size: int = 32
    seq_len: int = 48
    epochs: int = PRESET["epochs"]
    steps_per_epoch: int = PRESET["steps_per_epoch"]
    eval_batches: int = PRESET["eval_batches"]
    train_frac: float = 0.90
    sample_len: int = 240


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    hidden_dim: int = 64
    recurrent_scale: float = 0.90


@dataclass(frozen=True)
class AlopexConfig:
    name: str = "v57-temporal-activity-analytic-head"
    n_pairs: int = PRESET["n_pairs"]
    sigma_rel: float = 0.03
    sigma_min: float = 1e-4
    rms_beta: float = 0.98
    lr_hidden: float = 4e-3
    lr_head: float = 8e-3
    lr_final_frac: float = 0.50
    schedule_horizon_epochs: int = 6
    beta1: float = 0.80
    beta2: float = 0.995
    adam_eps: float = 1e-8
    label_smoothing: float = 0.02
    head_precond_damping: float = 0.50
    spectral_target: float = 1.05
    recurrent_rms_max: float = 0.25
    spectral_power_iters: int = 3
    curriculum: Tuple[int, ...] = (24, 48)
    use_bfloat16: bool = True


@dataclass(frozen=True)
class AdamConfig:
    name: str = "AdamW-BPTT-matched"
    lr: float = 2e-3
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    grad_clip: float = 1.0


RUN = RunConfig()
ALOPEX = AlopexConfig()
ADAM = AdamConfig()
display(pd.DataFrame([asdict(RUN)]))
display(pd.DataFrame([asdict(ALOPEX), asdict(ADAM)]).fillna(""))

# %% [markdown]
# ## Data and model
#
# The target at each timestep is exactly the next character. Evaluation always uses
# hard next-character cross-entropy. Training uses the same small amount of label
# smoothing for both methods.

# %%
DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_PATH = Path("data/tinyshakespeare/input.txt")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_text() -> str:
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading Tiny Shakespeare...")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    return DATA_PATH.read_text(encoding="utf-8")


@dataclass
class TextData:
    chars: List[str]
    stoi: Dict[str, int]
    itos: Dict[int, str]
    train: torch.Tensor
    val: torch.Tensor

    @property
    def vocab_size(self) -> int:
        return len(self.chars)


def build_text_data(text: str, train_frac: float) -> TextData:
    chars = sorted(set(text))
    stoi = {char: index for index, char in enumerate(chars)}
    itos = {index: char for char, index in stoi.items()}
    encoded = torch.tensor([stoi[char] for char in text], dtype=torch.long)
    split = int(len(encoded) * train_frac)
    return TextData(chars, stoi, itos, encoded[:split], encoded[split:])


def make_batch(
    data: torch.Tensor,
    batch_size: int,
    seq_len: int,
    generator: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start_exclusive = int(data.numel()) - seq_len
    if max_start_exclusive <= 0:
        raise ValueError("Text split is shorter than seq_len")
    starts = torch.randint(0, max_start_exclusive, (batch_size,), generator=generator)
    x = torch.stack([data[int(i): int(i) + seq_len] for i in starts])
    y = torch.stack([data[int(i) + 1: int(i) + seq_len + 1] for i in starts])
    return x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)


class CharRNN(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        vocab, hidden = cfg.vocab_size, cfg.hidden_dim
        self.W_ih = nn.Parameter(torch.empty(hidden, vocab))
        self.W_hh = nn.Parameter(torch.empty(hidden, hidden))
        self.b_h = nn.Parameter(torch.zeros(hidden))
        self.W_out = nn.Parameter(torch.empty(vocab, hidden))
        self.b_out = nn.Parameter(torch.zeros(vocab))
        nn.init.normal_(self.W_ih, std=1.0 / math.sqrt(vocab))
        q, _ = torch.linalg.qr(torch.randn(hidden, hidden))
        self.W_hh.data.copy_(cfg.recurrent_scale * q)
        nn.init.normal_(self.W_out, std=1.0 / math.sqrt(hidden))

    def set_requires_grad(self, enabled: bool) -> None:
        for parameter in self.parameters():
            parameter.requires_grad_(enabled)

    def forward(
        self,
        x: torch.Tensor,
        h0: Optional[torch.Tensor] = None,
        return_cache: bool = False,
    ) -> Any:
        batch, steps = x.shape
        h = torch.zeros(batch, self.cfg.hidden_dim, device=x.device) if h0 is None else h0
        h_prev_values, a_values, h_values, logits_values = [], [], [], []
        for t in range(steps):
            h_prev_values.append(h)
            a = self.W_ih[:, x[:, t]].T + h @ self.W_hh.T + self.b_h
            h = torch.tanh(a)
            logits = h @ self.W_out.T + self.b_out
            a_values.append(a)
            h_values.append(h)
            logits_values.append(logits)
        logits_seq = torch.stack(logits_values, dim=1)
        if not return_cache:
            return logits_seq
        return logits_seq, {
            "x_idx": x,
            "h_prev": torch.stack(h_prev_values, dim=1),
            "a_seq": torch.stack(a_values, dim=1),
            "h_seq": torch.stack(h_values, dim=1),
            "logits": logits_seq,
        }


def make_model(
    cfg: ModelConfig,
    seed: int,
    requires_grad: bool,
    state: Optional[Dict[str, torch.Tensor]] = None,
) -> CharRNN:
    set_seed(seed)
    model = CharRNN(cfg).to(DEVICE)
    if state is not None:
        model.load_state_dict({name: value.to(DEVICE) for name, value in state.items()})
    model.set_requires_grad(requires_grad)
    return model


def clone_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def sequence_loss_per_sample(
    logits: torch.Tensor,
    targets: torch.Tensor,
    smoothing: float = 0.0,
) -> torch.Tensor:
    logp = F.log_softmax(logits.float(), dim=-1)
    nll = -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    if smoothing > 0.0:
        nll = (1.0 - smoothing) * nll + smoothing * (-logp.mean(dim=-1))
    return nll.mean(dim=1)


@torch.no_grad()
def evaluate(
    model: CharRNN,
    data: torch.Tensor,
    seed: int,
    batches: Optional[int] = None,
) -> Dict[str, float]:
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    total, count = 0.0, 0
    for _ in range(batches or RUN.eval_batches):
        x, y = make_batch(data, RUN.batch_size, RUN.seq_len, generator)
        loss = sequence_loss_per_sample(model(x), y, 0.0)
        total += float(loss.sum().item())
        count += int(loss.numel())
    ce = total / max(1, count)
    return {"loss": ce, "bpc": ce / math.log(2.0), "ppl": math.exp(min(20.0, ce))}


TEXT_DATA = build_text_data(load_text(), RUN.train_frac)
MODEL_CFG = ModelConfig(vocab_size=TEXT_DATA.vocab_size)
INITIAL_MODEL = make_model(MODEL_CFG, RUN.seed, requires_grad=False)
INITIAL_STATE = clone_state(INITIAL_MODEL)
print(f"Characters: {len(TEXT_DATA.train) + len(TEXT_DATA.val):,} | vocabulary: {TEXT_DATA.vocab_size}")
print("Vocabulary:", repr("".join(TEXT_DATA.chars)))

# %% [markdown]
# ## Temporal-Activity Alopex
#
# For each sequence, hidden preactivations receive temporally independent structured
# perturbations. Suffix loss differences estimate delayed credit without a backward pass:
#
# \[
# c_{kbt}=\frac{1}{2\sigma T}\sum_{s=t}^{T-1}
# (\ell^-_{kbs}-\ell^+_{kbs}),\qquad
# \hat g^a_{bth}=\frac1K\sum_k c_{kbt}\xi_{kbth}.
# \]
#
# Local eligibility products map activity credit to tied recurrent parameters. Because
# per-sequence loss already averages over time, reconstruction divides by batch size only.
# The output head uses the exact local `target - softmax(logits)` signal; it is forward-only
# but should not be described as a purely zeroth-order head.

# %%
def hadamard(n: int, device: torch.device) -> torch.Tensor:
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError("hidden_dim must be a power of two")
    matrix = torch.ones(1, 1, device=device)
    while matrix.shape[0] < n:
        matrix = torch.cat(
            [torch.cat([matrix, matrix], 1), torch.cat([matrix, -matrix], 1)], 0
        )
    return matrix


def rademacher(shape: Tuple[int, ...], generator: torch.Generator) -> torch.Tensor:
    values = torch.rand(shape, device=DEVICE, generator=generator)
    return torch.where(values < 0.5, -torch.ones_like(values), torch.ones_like(values))


class MomentSlot:
    def __init__(self, like: torch.Tensor):
        self.m = torch.zeros_like(like)
        self.v = torch.zeros_like(like)
        self.t = 0

    @torch.no_grad()
    def delta(self, signal: torch.Tensor, lr: float) -> torch.Tensor:
        self.t += 1
        self.m.mul_(ALOPEX.beta1).add_(signal, alpha=1.0 - ALOPEX.beta1)
        self.v.mul_(ALOPEX.beta2).addcmul_(signal, signal, value=1.0 - ALOPEX.beta2)
        mhat = self.m / (1.0 - ALOPEX.beta1 ** self.t)
        vhat = self.v / (1.0 - ALOPEX.beta2 ** self.t)
        return lr * mhat / (vhat.sqrt() + ALOPEX.adam_eps)


class AlopexState:
    def __init__(self, model: CharRNN, seed: int):
        self.generator = torch.Generator(device=DEVICE).manual_seed(seed)
        self.hadamard = hadamard(model.cfg.hidden_dim, DEVICE)
        self.slots = {name: MomentSlot(getattr(model, name)) for name in (
            "W_ih", "W_hh", "b_h", "W_out", "b_out"
        )}
        self.rms_a: Optional[float] = None
        self.spectral_u = F.normalize(torch.randn(model.cfg.hidden_dim, device=DEVICE), dim=0)
        self.progress = 0.0

    def lr_scale(self) -> float:
        progress = min(max(self.progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return ALOPEX.lr_final_frac + (1.0 - ALOPEX.lr_final_frac) * cosine

    def update_rms(self, a: torch.Tensor) -> float:
        current = float(a.float().square().mean().sqrt().item())
        self.rms_a = current if self.rms_a is None else (
            ALOPEX.rms_beta * self.rms_a + (1.0 - ALOPEX.rms_beta) * current
        )
        return self.rms_a


@torch.no_grad()
def make_directions(
    model: CharRNN,
    state: AlopexState,
    batch: int,
    steps: int,
) -> torch.Tensor:
    hidden = model.cfg.hidden_dim
    k = min(ALOPEX.n_pairs, hidden)
    rows = torch.randperm(hidden, device=DEVICE, generator=state.generator)[:k]
    base = state.hadamard[rows]
    permutation = torch.randperm(hidden, device=DEVICE, generator=state.generator)
    base = base[:, permutation]
    signs = rademacher((k, batch, steps, 1), state.generator)
    return base[:, None, None, :] * signs


def amp_context():
    if DEVICE.type == "cuda" and ALOPEX.use_bfloat16:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    from contextlib import nullcontext
    return nullcontext()


@torch.no_grad()
def perturbed_token_losses(
    model: CharRNN,
    x: torch.Tensor,
    y: torch.Tensor,
    directions: torch.Tensor,
    sigma: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    k, batch, steps, hidden = directions.shape
    candidates = 2 * k
    noise = torch.cat([directions, -directions], dim=0)
    losses = []
    with amp_context():
        h = torch.zeros(candidates, batch, hidden, device=DEVICE)
        for t in range(steps):
            a = model.W_ih[:, x[:, t]].T[None] + h @ model.W_hh.T + model.b_h
            h = torch.tanh(a + sigma * noise[:, :, t])
            logits = h @ model.W_out.T + model.b_out
            logp = F.log_softmax(logits.float(), dim=-1)
            target = y[:, t][None].expand(candidates, -1)
            token_loss = -logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
            if ALOPEX.label_smoothing > 0:
                token_loss = (
                    (1.0 - ALOPEX.label_smoothing) * token_loss
                    + ALOPEX.label_smoothing * (-logp.mean(dim=-1))
                )
            losses.append(token_loss)
    losses = torch.stack(losses, dim=2)
    return losses[:k], losses[k:]


@torch.no_grad()
def estimate_activity_credit(
    model: CharRNN,
    state: AlopexState,
    x: torch.Tensor,
    y: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    directions = make_directions(model, state, x.shape[0], x.shape[1])
    plus, minus = perturbed_token_losses(model, x, y, directions, sigma)
    difference = minus - plus
    suffix = torch.flip(torch.cumsum(torch.flip(difference, (2,)), 2), (2,))
    coefficients = suffix / (2.0 * sigma * x.shape[1])
    return torch.einsum("kbt,kbth->bth", coefficients, directions) / directions.shape[0]


@torch.no_grad()
def hidden_parameter_signals(
    model: CharRNN,
    g_a: torch.Tensor,
    cache: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    batch = g_a.shape[0]
    input_signal = torch.zeros_like(model.W_ih)
    input_signal.index_add_(1, cache["x_idx"].reshape(-1), g_a.reshape(-1, g_a.shape[-1]).T)
    return {
        "W_ih": input_signal / batch,
        "W_hh": torch.einsum("bth,btj->hj", g_a, cache["h_prev"]) / batch,
        "b_h": g_a.sum(dim=1).mean(dim=0),
    }


@torch.no_grad()
def head_signals(
    model: CharRNN,
    cache: Dict[str, torch.Tensor],
    y: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    hidden, logits = cache["h_seq"], cache["logits"]
    batch, steps, _ = hidden.shape
    one_hot = F.one_hot(y, model.cfg.vocab_size).float()
    target = one_hot * (1.0 - ALOPEX.label_smoothing) + ALOPEX.label_smoothing / model.cfg.vocab_size
    error = target - F.softmax(logits.float(), dim=-1)
    raw = torch.einsum("btv,bth->vh", error, hidden) / (batch * steps)
    h_flat = hidden.reshape(batch * steps, -1).float()
    covariance = h_flat.T @ h_flat / (batch * steps)
    covariance.add_(torch.eye(covariance.shape[0], device=DEVICE), alpha=ALOPEX.head_precond_damping)
    preconditioned = torch.linalg.solve(covariance, raw.float().T).T.to(raw.dtype)
    preconditioned.mul_(raw.square().mean().sqrt() / (preconditioned.square().mean().sqrt() + 1e-12))
    return {"W_out": preconditioned, "b_out": error.mean(dim=(0, 1))}


@torch.no_grad()
def tangent_recurrent_delta(
    model: CharRNN,
    state: AlopexState,
    delta: torch.Tensor,
) -> torch.Tensor:
    u = state.spectral_u
    for _ in range(ALOPEX.spectral_power_iters):
        v = F.normalize(model.W_hh.T @ u, dim=0)
        u = F.normalize(model.W_hh @ v, dim=0)
    spectral = torch.dot(u, model.W_hh @ v).abs()
    radial = torch.dot(u, delta @ v)
    excess = torch.clamp(spectral + radial - ALOPEX.spectral_target, min=0.0)
    state.spectral_u = u.detach()
    return delta - excess * u[:, None] * v[None, :]


@torch.no_grad()
def constrain_recurrent(model: CharRNN, state: AlopexState) -> None:
    rms = model.W_hh.square().mean().sqrt()
    model.W_hh.mul_(torch.clamp(ALOPEX.recurrent_rms_max / (rms + 1e-12), max=1.0))
    u = state.spectral_u
    for _ in range(ALOPEX.spectral_power_iters):
        v = F.normalize(model.W_hh.T @ u, dim=0)
        u = F.normalize(model.W_hh @ v, dim=0)
    spectral = torch.dot(u, model.W_hh @ v).abs()
    model.W_hh.mul_(torch.clamp(ALOPEX.spectral_target / (spectral + 1e-12), max=1.0))
    state.spectral_u = u.detach()


def curriculum_length(epoch: int) -> int:
    values = [min(RUN.seq_len, value) for value in ALOPEX.curriculum]
    return values[min(len(values) - 1, int((epoch - 1) * len(values) / RUN.epochs))]


@torch.no_grad()
def alopex_step(
    model: CharRNN,
    state: AlopexState,
    x: torch.Tensor,
    y: torch.Tensor,
) -> float:
    logits, cache = model(x, return_cache=True)
    sigma = max(ALOPEX.sigma_min, ALOPEX.sigma_rel * state.update_rms(cache["a_seq"]))
    g_a = estimate_activity_credit(model, state, x, y, sigma)
    signals = {**hidden_parameter_signals(model, g_a, cache), **head_signals(model, cache, y)}
    lr_scale = state.lr_scale()
    deltas = {
        name: state.slots[name].delta(
            signal,
            (ALOPEX.lr_head if name in {"W_out", "b_out"} else ALOPEX.lr_hidden) * lr_scale,
        )
        for name, signal in signals.items()
    }
    deltas["W_hh"] = tangent_recurrent_delta(model, state, deltas["W_hh"])
    for name, delta in deltas.items():
        getattr(model, name).add_(delta)
    constrain_recurrent(model, state)
    if any(parameter.requires_grad or parameter.grad is not None for parameter in model.parameters()):
        raise RuntimeError("Alopex invariant violated: parameter gradients must remain absent")
    return float(sequence_loss_per_sample(logits, y, ALOPEX.label_smoothing).mean().item())

# %% [markdown]
# ## Matched training harness
#
# Training histories store hard next-character cross-entropy, perplexity, and BPC on
# fixed train/validation windows after every epoch. AdamW and Alopex consume exactly
# the same sampled training windows because their minibatch generators use the same seed.

# %%
def history_row(method: str, epoch: int, model: CharRNN, elapsed: float) -> Dict[str, float]:
    train = evaluate(model, TEXT_DATA.train, RUN.seed + 1200)
    val = evaluate(model, TEXT_DATA.val, RUN.seed + 2200)
    return {
        "method": method,
        "epoch": epoch,
        "train_loss": train["loss"],
        "train_bpc": train["bpc"],
        "train_ppl": train["ppl"],
        "val_loss": val["loss"],
        "val_bpc": val["bpc"],
        "val_ppl": val["ppl"],
        "elapsed_sec": elapsed,
    }


def train_alopex() -> Dict[str, Any]:
    model = make_model(MODEL_CFG, RUN.seed, requires_grad=False, state=INITIAL_STATE)
    state = AlopexState(model, RUN.seed)
    generator = torch.Generator().manual_seed(RUN.seed + 6100)
    history = [history_row(ALOPEX.name, 0, model, 0.0)]
    best_state, best_loss = clone_state(model), history[0]["val_loss"]
    started = time.time()
    for epoch in range(1, RUN.epochs + 1):
        state.progress = min(1.0, (epoch - 1) / max(1, ALOPEX.schedule_horizon_epochs - 1))
        seq_len = curriculum_length(epoch)
        for _ in range(RUN.steps_per_epoch):
            x, y = make_batch(TEXT_DATA.train, RUN.batch_size, seq_len, generator)
            alopex_step(model, state, x, y)
        row = history_row(ALOPEX.name, epoch, model, time.time() - started)
        history.append(row)
        if row["val_loss"] < best_loss:
            best_loss, best_state = row["val_loss"], clone_state(model)
        print(f"[{ALOPEX.name}] epoch={epoch:02d} seq={seq_len} val_bpc={row['val_bpc']:.4f}")
    best_model = make_model(MODEL_CFG, RUN.seed, requires_grad=False, state=best_state)
    return {"model": best_model, "final_model": model, "history": history, "elapsed": time.time() - started}


def train_adamw() -> Dict[str, Any]:
    model = make_model(MODEL_CFG, RUN.seed, requires_grad=True, state=INITIAL_STATE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=ADAM.lr, weight_decay=ADAM.weight_decay,
        betas=ADAM.betas, eps=ADAM.eps,
    )
    generator = torch.Generator().manual_seed(RUN.seed + 6100)
    history = [history_row(ADAM.name, 0, model, 0.0)]
    best_state, best_loss = clone_state(model), history[0]["val_loss"]
    started = time.time()
    for epoch in range(1, RUN.epochs + 1):
        seq_len = curriculum_length(epoch)
        model.train()
        for _ in range(RUN.steps_per_epoch):
            x, y = make_batch(TEXT_DATA.train, RUN.batch_size, seq_len, generator)
            optimizer.zero_grad(set_to_none=True)
            loss = sequence_loss_per_sample(model(x), y, ALOPEX.label_smoothing).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), ADAM.grad_clip)
            optimizer.step()
        row = history_row(ADAM.name, epoch, model, time.time() - started)
        history.append(row)
        if row["val_loss"] < best_loss:
            best_loss, best_state = row["val_loss"], clone_state(model)
        print(f"[{ADAM.name}] epoch={epoch:02d} seq={seq_len} val_bpc={row['val_bpc']:.4f}")
    best_model = make_model(MODEL_CFG, RUN.seed, requires_grad=True, state=best_state)
    return {"model": best_model, "final_model": model, "history": history, "elapsed": time.time() - started}


print("Training Alopex...")
ALOPEX_RESULT = train_alopex()
print("\nTraining matched AdamW...")
ADAM_RESULT = train_adamw()

RESULTS = {ALOPEX.name: ALOPEX_RESULT, ADAM.name: ADAM_RESULT}
HISTORY = pd.concat([pd.DataFrame(result["history"]) for result in RESULTS.values()], ignore_index=True)
SUMMARY = pd.DataFrame([
    {
        "method": name,
        "best_val_loss": min(row["val_loss"] for row in result["history"]),
        "best_val_bpc": min(row["val_bpc"] for row in result["history"]),
        "final_val_bpc": result["history"][-1]["val_bpc"],
        "elapsed_sec": result["elapsed"],
        "backward_used": name == ADAM.name,
        "analytic_head_signal": name == ALOPEX.name,
    }
    for name, result in RESULTS.items()
]).sort_values("best_val_bpc")
display(SUMMARY)

# %% [markdown]
# ## Cross-entropy, perplexity, and BPC curves
#
# Cross-entropy monitors exact next-character prediction. Perplexity is `exp(CE)` and
# measures uncertainty. BPC is `CE / ln(2)` (not `log2(CE)`) and measures the idealized
# number of bits needed to encode each character under the model.

# %%
colors = {ALOPEX.name: "tab:blue", ADAM.name: "tab:orange"}
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
for method, frame in HISTORY.groupby("method"):
    frame = frame.sort_values("epoch")
    color = colors[method]
    axes[0, 0].plot(frame.epoch, frame.train_loss, "--", color=color, alpha=0.65, label=f"{method} train")
    axes[0, 0].plot(frame.epoch, frame.val_loss, "-o", color=color, label=f"{method} validation")
    axes[0, 1].plot(frame.epoch, frame.val_ppl, "-o", color=color, label=method)
    axes[1, 0].plot(frame.epoch, frame.val_bpc, "-o", color=color, label=method)
    axes[1, 1].plot(frame.elapsed_sec, frame.val_bpc, "-o", color=color, label=method)

axes[0, 0].set(title="Cross-Entropy Loss Curve", xlabel="Training epoch", ylabel="Next-character CE (nats)")
axes[0, 1].set(title="Perplexity Trend", xlabel="Training epoch", ylabel="Perplexity (lower is better)")
axes[1, 0].set(title="Bits Per Character (BPC)", xlabel="Training epoch", ylabel="CE / ln(2)")
axes[1, 1].set(title="BPC versus Wall Time", xlabel="Elapsed training time (s)", ylabel="BPC")
for axis in axes.flat:
    axis.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Character samples and next-character probabilities
#
# The heatmap shows the complete vocabulary distribution at each sampled step. The bar
# charts expose which characters compete for one selected next-character position.

# %%
@torch.no_grad()
def sample_with_trace(
    model: CharRNN,
    prompt: str = "ROMEO:",
    length: int = 100,
    temperature: float = 0.8,
    seed: int = 123,
) -> Tuple[str, np.ndarray]:
    model.eval()
    set_seed(seed)
    hidden = torch.zeros(1, model.cfg.hidden_dim, device=DEVICE)
    chars = list(prompt) or [TEXT_DATA.itos[0]]
    for char in chars[:-1]:
        index = torch.tensor([TEXT_DATA.stoi.get(char, 0)], device=DEVICE)
        a = model.W_ih[:, index].T + hidden @ model.W_hh.T + model.b_h
        hidden = torch.tanh(a)
    index = torch.tensor([TEXT_DATA.stoi.get(chars[-1], 0)], device=DEVICE)
    trace = []
    for _ in range(length):
        a = model.W_ih[:, index].T + hidden @ model.W_hh.T + model.b_h
        hidden = torch.tanh(a)
        logits = hidden @ model.W_out.T + model.b_out
        probabilities = F.softmax(logits.squeeze(0) / temperature, dim=-1)
        trace.append(probabilities.cpu().numpy())
        index = torch.multinomial(probabilities, 1)
        chars.append(TEXT_DATA.itos[int(index.item())])
    return "".join(chars), np.stack(trace)


SAMPLES: Dict[str, str] = {}
TRACES: Dict[str, np.ndarray] = {}
for method, result in RESULTS.items():
    text, trace = sample_with_trace(result["model"], length=RUN.sample_len, seed=321)
    SAMPLES[method], TRACES[method] = text, trace
    print("\n", "=" * 24, method, "=" * 24)
    print(text)

steps_to_show = min(50, RUN.sample_len)
fig, axes = plt.subplots(2, 1, figsize=(18, 8), sharex=True)
for axis, (method, trace) in zip(axes, TRACES.items()):
    image = axis.imshow(trace[:steps_to_show].T, aspect="auto", origin="lower", cmap="magma", vmin=0.0)
    axis.set_title(f"Character Sampling Heatmap — {method}")
    axis.set_ylabel("Characters in vocabulary")
    axis.set_yticks(range(TEXT_DATA.vocab_size))
    axis.set_yticklabels([repr(char)[1:-1] for char in TEXT_DATA.chars], fontsize=7)
    fig.colorbar(image, ax=axis, label="Softmax probability (0 to 1)")
axes[-1].set_xlabel("Generated sequence step")
plt.tight_layout()
plt.show()

selected_step = min(10, RUN.sample_len - 1)
fig, axes = plt.subplots(2, 1, figsize=(18, 8), sharex=True)
labels = [repr(char)[1:-1] for char in TEXT_DATA.chars]
for axis, (method, trace) in zip(axes, TRACES.items()):
    probabilities = trace[selected_step]
    axis.bar(np.arange(TEXT_DATA.vocab_size), probabilities, color=colors[method], alpha=0.8)
    axis.set_title(f"Prediction Probability Bar Chart — {method}, generated step {selected_step}")
    axis.set_ylabel("Softmax probability (0 to 1)")
    axis.set_ylim(0.0, max(0.25, probabilities.max() * 1.15))
axes[-1].set_xticks(range(TEXT_DATA.vocab_size))
axes[-1].set_xticklabels(labels, rotation=90, fontsize=8)
axes[-1].set_xlabel("Characters in vocabulary")
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
for axis, (method, trace) in zip(axes, TRACES.items()):
    probabilities = trace[selected_step]
    top = np.argsort(probabilities)[-15:]
    axis.barh([labels[index] for index in top], probabilities[top], color=colors[method])
    axis.set(title=f"Next-Character Probability Chart\n{method}", xlabel="Probability")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Hidden-neuron activation grids
#
# Rows are hidden neurons and columns are input positions. Persistent horizontal bands,
# sign changes, or position-specific responses can reveal neurons that track quotation,
# bracket, speaker, whitespace, or line-boundary state. This visualization is descriptive;
# identifying a semantic rule requires controlled input interventions.

# %%
ACTIVATION_TEXT = "ROMEO:\nBut, soft! what light through yonder window breaks?\n"
valid_text = "".join(char for char in ACTIVATION_TEXT if char in TEXT_DATA.stoi)
x_activation = torch.tensor([[TEXT_DATA.stoi[char] for char in valid_text]], device=DEVICE)

fig, axes = plt.subplots(2, 1, figsize=(18, 10), sharex=True)
for axis, (method, result) in zip(axes, RESULTS.items()):
    with torch.no_grad():
        _, cache = result["model"](x_activation, return_cache=True)
    activations = cache["h_seq"][0].T.cpu().numpy()
    image = axis.imshow(activations, aspect="auto", cmap="coolwarm", vmin=-1.0, vmax=1.0)
    axis.set_title(f"Hidden Layer Activation Grid — {method}")
    axis.set_ylabel("Hidden neuron")
    fig.colorbar(image, ax=axis, label="tanh activation")
axes[-1].set_xticks(range(len(valid_text)))
axes[-1].set_xticklabels([repr(char)[1:-1] for char in valid_text], rotation=90, fontsize=8)
axes[-1].set_xlabel("Input text sequence steps")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Vanishing-gradient and direct-credit diagnostic
#
# The diagnostic loss is placed **only on the final next-character prediction**, making
# long-range credit explicit. The AdamW/BPTT curves are exact reverse-mode preactivation
# gradients. The Alopex forward-credit curve uses full-H antithetic finite differences at
# one timestep at a time; no backward pass is involved.
#
# If the recurrent dynamics forget early information, both quantities may shrink with lag.
# The meaningful distinction is computational:
#
# - AdamW obtains credit through a product of backward recurrent Jacobians.
# - Alopex probes the causal response by rerunning the forward dynamics.
#
# Therefore this chart demonstrates absence of a backward gradient chain, **not guaranteed
# immunity to vanishing causal influence**.

# %%
def final_token_bptt_profile(model: CharRNN, x: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    model.zero_grad(set_to_none=True)
    hidden = torch.zeros(x.shape[0], model.cfg.hidden_dim, device=DEVICE)
    preactivations, logits_values = [], []
    for t in range(x.shape[1]):
        a = model.W_ih[:, x[:, t]].T + hidden @ model.W_hh.T + model.b_h
        a.retain_grad()
        hidden = torch.tanh(a)
        logits_values.append(hidden @ model.W_out.T + model.b_out)
        preactivations.append(a)
    loss = F.cross_entropy(logits_values[-1], y[:, -1])
    loss.backward()
    return np.array([a.grad.norm(dim=-1).mean().item() for a in preactivations])


@torch.no_grad()
def final_token_forward_credit_profile(
    model: CharRNN,
    x: torch.Tensor,
    y: torch.Tensor,
    sigma: float = 1e-3,
) -> np.ndarray:
    hidden_dim, steps = model.cfg.hidden_dim, x.shape[1]
    basis = hadamard(hidden_dim, DEVICE)
    norms = []
    for perturb_time in range(steps):
        candidate_hidden = torch.zeros(2 * hidden_dim, 1, hidden_dim, device=DEVICE)
        positive_negative = torch.cat([basis, -basis], dim=0)[:, None, :]
        final_logits = None
        for t in range(steps):
            a = model.W_ih[:, x[:, t]].T[None] + candidate_hidden @ model.W_hh.T + model.b_h
            if t == perturb_time:
                a = a + sigma * positive_negative
            candidate_hidden = torch.tanh(a)
            final_logits = candidate_hidden @ model.W_out.T + model.b_out
        targets = y[:, -1].expand(2 * hidden_dim)
        losses = F.cross_entropy(final_logits[:, 0, :].float(), targets, reduction="none")
        coefficient = (losses[hidden_dim:] - losses[:hidden_dim]) / (2.0 * sigma)
        estimate = (coefficient[:, None] * basis).mean(dim=0)
        norms.append(float(estimate.norm().item()))
    return np.array(norms)


diagnostic_len = min(24, RUN.seq_len)
diagnostic_generator = torch.Generator().manual_seed(RUN.seed + 777)
x_diag, y_diag = make_batch(TEXT_DATA.val, 1, diagnostic_len, diagnostic_generator)

# Exact BPTT diagnostic on both trained states. The Alopex clone is used only for analysis.
adam_diag_model = make_model(MODEL_CFG, RUN.seed, requires_grad=True, state=clone_state(ADAM_RESULT["model"]))
alopex_diag_model = make_model(MODEL_CFG, RUN.seed, requires_grad=True, state=clone_state(ALOPEX_RESULT["model"]))
adam_bptt = final_token_bptt_profile(adam_diag_model, x_diag, y_diag)
alopex_bptt = final_token_bptt_profile(alopex_diag_model, x_diag, y_diag)

# Forward-only finite-difference credit on the frozen Alopex model.
alopex_forward_credit = final_token_forward_credit_profile(ALOPEX_RESULT["model"], x_diag, y_diag)
alopex_grad_buffers = sum(parameter.grad is not None for parameter in ALOPEX_RESULT["model"].parameters())
alopex_trainable_parameters = sum(parameter.requires_grad for parameter in ALOPEX_RESULT["model"].parameters())
print("Alopex parameter grad buffers:", alopex_grad_buffers)
print("Alopex parameters requiring grad:", alopex_trainable_parameters)

distance_to_final = np.arange(diagnostic_len - 1, -1, -1)
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
axes[0].semilogy(distance_to_final, adam_bptt + 1e-14, "-o", label="Adam state: exact BPTT")
axes[0].semilogy(distance_to_final, alopex_bptt + 1e-14, "-o", label="Alopex state: exact diagnostic BPTT")
axes[0].invert_xaxis()
axes[0].set(
    title="Final-Token Credit versus Sequence Lag",
    xlabel="Distance from final prediction",
    ylabel="Preactivation credit norm (log scale)",
)
axes[0].legend()

axes[1].semilogy(distance_to_final, alopex_bptt + 1e-14, "-o", label="Exact diagnostic BPTT")
axes[1].semilogy(distance_to_final, alopex_forward_credit + 1e-14, "--s", label="Direct forward perturbation credit")
axes[1].invert_xaxis()
axes[1].set(
    title="Alopex State: Backward Gradient vs Forward Credit",
    xlabel="Distance from final prediction",
    ylabel="Credit norm (log scale)",
)
axes[1].legend()
plt.tight_layout()
plt.show()

credit_table = pd.DataFrame({
    "distance_to_final": distance_to_final,
    "adam_bptt_norm": adam_bptt,
    "alopex_exact_bptt_norm_diagnostic_only": alopex_bptt,
    "alopex_forward_credit_norm": alopex_forward_credit,
})
display(credit_table)

# %% [markdown]
# ## Interpretation checklist
#
# - Lower CE, perplexity, and BPC indicate better next-character modeling.
# - Probability plots show confidence and competing characters; they do not by themselves
#   establish calibration.
# - Hidden activation grids suggest hypotheses about neuron function; test those hypotheses
#   with controlled text edits.
# - Alopex training should report zero parameter gradient buffers and zero parameters with
#   `requires_grad=True`.
# - A decaying BPTT profile demonstrates long-range sensitivity loss for the selected final
#   token. The direct-credit profile shows what forward perturbations can measure on the same
#   trained state.
# - Use `EXPERIMENT_MODE="long"` to study late training. Long runs are required before
#   drawing conclusions about convergence, but more epochs do not make a three-seed result
#   statistically conclusive.
