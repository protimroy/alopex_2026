# %% [markdown]
# # v60 — Temporal-code forward credit for a character RNN
#
# This percent-format notebook source is deliberately self-contained.  It does
# not import any previous Alopex experiment.  The two forward-only credit arms
# are:
#
# * `local_only`: the exact same-token activity signal, with no delayed credit;
# * `temporal_dct`: the same local signal plus a manual forward-JVP estimate of
#   delayed credit decoded with a DCT x Hadamard tensor-product design.
#
# Complete Hadamard cycles make the hidden-space reconstruction exact inside
# every sampled temporal mode.  K in {64, 128, 256, 512} therefore corresponds
# to C=K/H in {1, 2, 4, 8} temporal modes when H=64.

# %%
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import os
import random
import re
import tempfile
import time
import urllib.request
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# %% [markdown]
# ## Reproducibility, corpus, and deterministic batch streams

# %%
TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clone_cpu_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def json_ready(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def load_tiny_shakespeare(
    path: Path | str = Path("data/tinyshakespeare/input.txt"),
    *,
    download: bool = True,
) -> str:
    """Load Tiny Shakespeare, downloading it only when explicitly permitted."""

    path = Path(path)
    if not path.exists():
        if not download:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, path)
    text = path.read_text(encoding="utf-8")
    if len(text) < 10_000:
        raise ValueError(f"Corpus at {path} is unexpectedly short ({len(text)} characters)")
    return text


@dataclass(frozen=True)
class TextData:
    chars: Tuple[str, ...]
    stoi: Mapping[str, int]
    itos: Mapping[int, str]
    train: torch.Tensor
    validation: torch.Tensor
    test: torch.Tensor

    @property
    def vocab_size(self) -> int:
        return len(self.chars)


def build_text_data(
    text: str,
    *,
    train_fraction: float = 0.90,
    validation_fraction: float = 0.05,
) -> TextData:
    if train_fraction <= 0 or validation_fraction <= 0:
        raise ValueError("train and validation fractions must be positive")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("the split must leave a nonempty test partition")
    chars = tuple(sorted(set(text)))
    stoi = {char: index for index, char in enumerate(chars)}
    itos = {index: char for char, index in stoi.items()}
    encoded = torch.tensor([stoi[char] for char in text], dtype=torch.long)
    train_end = int(len(encoded) * train_fraction)
    validation_end = int(len(encoded) * (train_fraction + validation_fraction))
    return TextData(
        chars=chars,
        stoi=stoi,
        itos=itos,
        train=encoded[:train_end].contiguous(),
        validation=encoded[train_end:validation_end].contiguous(),
        test=encoded[validation_end:].contiguous(),
    )


class BatchStream:
    """A checkpointable stream of independently sampled text windows."""

    def __init__(self, seed: int):
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(seed)

    def sample(
        self,
        tokens: torch.Tensor,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if tokens.device.type != "cpu":
            tokens = tokens.cpu()
        upper = len(tokens) - seq_len - 1
        if upper <= 0:
            raise ValueError(f"seq_len={seq_len} exceeds a corpus partition of length {len(tokens)}")
        starts = torch.randint(0, upper, (batch_size,), generator=self.generator)
        offsets = torch.arange(seq_len)
        positions = starts[:, None] + offsets[None]
        x = tokens[positions]
        y = tokens[positions + 1]
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True)

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {"generator_state": self.generator.get_state()}

    def load_state_dict(self, state: Mapping[str, torch.Tensor]) -> None:
        self.generator.set_state(state["generator_state"].cpu())


# %% [markdown]
# ## Vanilla tanh character RNN

# %%
@dataclass(frozen=True)
class CharRNNConfig:
    vocab_size: int
    hidden_dim: int = 64
    init_scale: float = 0.12
    recurrent_scale: float = 0.95

    def __post_init__(self) -> None:
        if self.hidden_dim <= 0 or self.hidden_dim & (self.hidden_dim - 1):
            raise ValueError("hidden_dim must be a positive power of two")


class CharRNN(nn.Module):
    """One-hot input tanh RNN with an explicit, inspectable recurrence."""

    def __init__(self, cfg: CharRNNConfig, *, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.cfg = cfg
        vocab, hidden = cfg.vocab_size, cfg.hidden_dim
        self.W_ih = nn.Parameter(torch.empty(hidden, vocab, dtype=dtype))
        self.W_hh = nn.Parameter(torch.empty(hidden, hidden, dtype=dtype))
        self.b_h = nn.Parameter(torch.zeros(hidden, dtype=dtype))
        self.W_out = nn.Parameter(torch.empty(vocab, hidden, dtype=dtype))
        self.b_out = nn.Parameter(torch.zeros(vocab, dtype=dtype))
        nn.init.normal_(self.W_ih, std=cfg.init_scale)
        nn.init.normal_(self.W_out, std=cfg.init_scale)
        with torch.no_grad():
            q, _ = torch.linalg.qr(torch.randn(hidden, hidden, dtype=dtype))
            self.W_hh.copy_(cfg.recurrent_scale * q)

    def set_requires_grad(self, enabled: bool) -> "CharRNN":
        for parameter in self.parameters():
            parameter.requires_grad_(enabled)
        return self

    def forward(
        self,
        x: torch.Tensor,
        h0: Optional[torch.Tensor] = None,
        *,
        return_cache: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        logits, cache = rollout_cache(self, x, h0=h0)
        return (logits, cache) if return_cache else logits


def make_model(
    cfg: CharRNNConfig,
    *,
    device: torch.device | str,
    seed: int,
    requires_grad: bool,
    initial_state: Optional[Mapping[str, torch.Tensor]] = None,
    dtype: torch.dtype = torch.float32,
) -> CharRNN:
    set_seed(seed)
    model = CharRNN(cfg, dtype=dtype).to(device)
    if initial_state is not None:
        model.load_state_dict(initial_state)
    return model.set_requires_grad(requires_grad)


def rollout_cache(
    model: CharRNN,
    x: torch.Tensor,
    h0: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    batch, steps = x.shape
    hidden = model.cfg.hidden_dim
    h = (
        torch.zeros(batch, hidden, device=x.device, dtype=model.W_ih.dtype)
        if h0 is None
        else h0
    )
    previous, preactivations, states, logits_values = [], [], [], []
    for step in range(steps):
        previous.append(h)
        a = model.W_ih[:, x[:, step]].T + h @ model.W_hh.T + model.b_h
        h = torch.tanh(a)
        logits = h @ model.W_out.T + model.b_out
        preactivations.append(a)
        states.append(h)
        logits_values.append(logits)
    logits_seq = torch.stack(logits_values, dim=1)
    return logits_seq, {
        "x_idx": x,
        "h_prev": torch.stack(previous, dim=1),
        "a_seq": torch.stack(preactivations, dim=1),
        "h_seq": torch.stack(states, dim=1),
        "logits": logits_seq,
    }


def sequence_cross_entropy(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))


# %% [markdown]
# ## DCT x Hadamard temporal design
#
# Let `C=K/H`.  Each of the C selected orthonormal DCT modes is paired with a
# complete H-row Hadamard basis.  For random mode selection,
#
#     E[(T/C) sum_c z_c z_c^T] = I_T.
#
# Consequently, after normalizing Hadamard rows by `sqrt(H)`, the decoder
# `(T/C) sum_k r_k xi_k` is unbiased in both time
# and hidden dimensions.  `low_frequency` instead uses the first C DCT modes;
# it is a deliberately biased low-rank projection that can be preferable when
# delayed credit is temporally smooth.

# %%
def sylvester_hadamard(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if n <= 0 or n & (n - 1):
        raise ValueError("Hadamard order must be a positive power of two")
    matrix = torch.ones(1, 1, device=device, dtype=dtype)
    while matrix.shape[0] < n:
        matrix = torch.cat(
            (torch.cat((matrix, matrix), dim=1), torch.cat((matrix, -matrix), dim=1)),
            dim=0,
        )
    return matrix


def orthonormal_dct(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    time_index = torch.arange(n, device=device, dtype=torch.float64)
    frequency = torch.arange(n, device=device, dtype=torch.float64)[:, None]
    matrix = torch.cos(math.pi * (time_index[None] + 0.5) * frequency / n)
    matrix[0].mul_(1.0 / math.sqrt(n))
    if n > 1:
        matrix[1:].mul_(math.sqrt(2.0 / n))
    return matrix.to(dtype)


@torch.no_grad()
def make_temporal_hadamard_design(
    *,
    hidden: int,
    steps: int,
    pairs: int,
    policy: str,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return a `[K,T,H]` tensor-product design and chosen DCT indices."""

    if pairs % hidden:
        raise ValueError(f"pairs={pairs} must be divisible by hidden_dim={hidden}")
    temporal_rank = pairs // hidden
    if temporal_rank > steps:
        raise ValueError(f"C=K/H={temporal_rank} cannot exceed seq_len={steps}")
    if policy not in {"random_unbiased", "low_frequency"}:
        raise ValueError("temporal policy must be random_unbiased or low_frequency")
    dct = orthonormal_dct(steps, device, dtype)
    if policy == "random_unbiased":
        indices = torch.randperm(steps, device=device, generator=generator)[:temporal_rank]
    else:
        indices = torch.arange(temporal_rank, device=device)
    temporal = dct[indices]
    hadamard = sylvester_hadamard(hidden, device, dtype)
    cycles = []
    for code in temporal:
        rows = torch.randperm(hidden, device=device, generator=generator)
        columns = torch.randperm(hidden, device=device, generator=generator)
        signs = torch.where(
            torch.rand(hidden, 1, device=device, generator=generator) < 0.5,
            -torch.ones((), device=device, dtype=dtype),
            torch.ones((), device=device, dtype=dtype),
        )
        spatial = hadamard[rows][:, columns] * signs / math.sqrt(hidden)
        cycles.append(code[:, None, None] * spatial[None, :, :])  # [T,Hrows,H]
    design = torch.cat(cycles, dim=1).permute(1, 0, 2).contiguous()
    return design, indices


# %% [markdown]
# ## Forward-only moment optimizer and state

# %%
@dataclass(frozen=True)
class V60CreditSpec:
    name: str = "v60-temporal-dct"
    credit_engine: str = "temporal_dct"
    pairs: int = 512
    pair_chunk: int = 64
    temporal_policy: str = "random_unbiased"
    lr_recurrent: float = 2e-3
    lr_head: float = 4e-3
    beta1: float = 0.80
    beta2: float = 0.995
    adam_eps: float = 1e-8
    weight_decay: float = 1e-3
    label_smoothing: float = 0.02
    max_signal_rms: float = 50.0
    lr_schedule: str = "constant"
    lr_final_frac: float = 0.10
    recurrent_spectral_cap: Optional[float] = None

    def __post_init__(self) -> None:
        if self.credit_engine not in {"local_only", "temporal_dct"}:
            raise ValueError("credit_engine must be local_only or temporal_dct")
        if self.pairs <= 0 or self.pair_chunk <= 0:
            raise ValueError("pairs and pair_chunk must be positive")
        if self.temporal_policy not in {"random_unbiased", "low_frequency"}:
            raise ValueError("invalid temporal_policy")
        if self.lr_schedule not in {"constant", "cosine"}:
            raise ValueError("lr_schedule must be constant or cosine")


@dataclass(frozen=True)
class V60RunConfig:
    seed: int = 1523
    epochs: int = 6
    steps_per_epoch: int = 80
    batch_size: int = 32
    seq_len: int = 48
    eval_batches: int = 16
    eval_every: int = 1
    curriculum_switch_epoch: int = 10
    curriculum_short_seq_len: int = 24
    output_dir: str = "results/v60"


class MomentSlot:
    """Adam-shaped persistent moments applied to an ascent signal."""

    def __init__(self, like: torch.Tensor):
        self.m = torch.zeros_like(like)
        self.v = torch.zeros_like(like)
        self.t = 0

    @torch.no_grad()
    def step(
        self,
        parameter: torch.Tensor,
        signal: torch.Tensor,
        *,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        max_signal_rms: float,
        weight_decay: float,
    ) -> None:
        rms = signal.float().square().mean().sqrt()
        signal = signal * torch.clamp(max_signal_rms / (rms + 1e-12), max=1.0).to(signal.dtype)
        self.t += 1
        self.m.mul_(beta1).add_(signal, alpha=1.0 - beta1)
        self.v.mul_(beta2).addcmul_(signal, signal, value=1.0 - beta2)
        mhat = self.m / (1.0 - beta1**self.t)
        vhat = self.v / (1.0 - beta2**self.t)
        if weight_decay:
            parameter.mul_(1.0 - lr * weight_decay)
        parameter.addcdiv_(mhat, vhat.sqrt().add_(eps), value=lr)

    def state_dict(self) -> Dict[str, Any]:
        return {"m": self.m.detach().cpu(), "v": self.v.detach().cpu(), "t": self.t}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.m.copy_(state["m"].to(self.m))
        self.v.copy_(state["v"].to(self.v))
        self.t = int(state["t"])


class ForwardCreditState:
    def __init__(self, model: CharRNN, seed: int):
        self.slots = {name: MomentSlot(parameter) for name, parameter in model.named_parameters()}
        self.generator = torch.Generator(device=model.W_ih.device)
        self.generator.manual_seed(seed)
        self.progress = 0.0
        self.global_step = 0

    def state_dict(self) -> Dict[str, Any]:
        return {
            "slots": {name: slot.state_dict() for name, slot in self.slots.items()},
            "generator_state": self.generator.get_state().cpu(),
            "progress": self.progress,
            "global_step": self.global_step,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        for name, slot_state in state["slots"].items():
            self.slots[name].load_state_dict(slot_state)
        # torch.Generator.set_state expects a host ByteTensor even when the
        # generator itself produces CUDA random numbers.
        self.generator.set_state(state["generator_state"].cpu())
        self.progress = float(state.get("progress", 0.0))
        self.global_step = int(state.get("global_step", 0))


def schedule_scale(progress: float, spec: V60CreditSpec) -> float:
    if spec.lr_schedule == "constant":
        return 1.0
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return spec.lr_final_frac + (1.0 - spec.lr_final_frac) * cosine


def smoothed_targets(
    y: torch.Tensor,
    vocab: int,
    smoothing: float,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    target = F.one_hot(y, vocab).to(dtype)
    return target * (1.0 - smoothing) + smoothing / vocab


@torch.no_grad()
def exact_local_activity_credit(
    model: CharRNN,
    cache: Mapping[str, torch.Tensor],
    y: torch.Tensor,
    spec: V60CreditSpec,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return improvement signals with respect to h_t and preactivation a_t."""

    dtype = cache["logits"].dtype
    target = smoothed_targets(y, model.cfg.vocab_size, spec.label_smoothing, dtype=dtype)
    error = target - torch.softmax(cache["logits"], dim=-1)
    q_h = error @ model.W_out
    q_a = q_h * (1.0 - cache["h_seq"].square())
    return q_h, q_a


@torch.no_grad()
def estimate_local_only(
    model: CharRNN,
    cache: Mapping[str, torch.Tensor],
    y: torch.Tensor,
    spec: V60CreditSpec,
) -> Dict[str, Any]:
    _, q_local = exact_local_activity_credit(model, cache, y, spec)
    steps = y.shape[1]
    return {
        "g_a": (q_local / steps).to(model.W_ih.dtype),
        "temporal_rank": 0.0,
        "jvp_evaluations": 0.0,
        "analytic_local_derivatives": 1.0,
        "backward_calls": 0.0,
        "delayed_rms": 0.0,
        "response_rms": 0.0,
        "tangent_rms": 0.0,
        "tangent_max": 0.0,
        "dct_indices": [],
    }


@torch.no_grad()
def estimate_temporal_dct(
    model: CharRNN,
    state: ForwardCreditState,
    cache: Mapping[str, torch.Tensor],
    y: torch.Tensor,
    spec: V60CreditSpec,
) -> Dict[str, Any]:
    """Decode delayed activity credit from DCT x Hadamard forward JVPs."""

    batch, steps = y.shape
    hidden = model.cfg.hidden_dim
    design, dct_indices = make_temporal_hadamard_design(
        hidden=hidden,
        steps=steps,
        pairs=spec.pairs,
        policy=spec.temporal_policy,
        device=y.device,
        dtype=model.W_ih.dtype,
        generator=state.generator,
    )
    temporal_rank = spec.pairs // hidden
    q_h, q_local = exact_local_activity_credit(model, cache, y, spec)
    delayed_sum = torch.zeros_like(q_local)
    response_sq = torch.zeros((), device=y.device)
    response_count = 0
    tangent_sq = torch.zeros((), device=y.device)
    tangent_count = 0
    tangent_max = torch.zeros((), device=y.device)

    for start in range(0, spec.pairs, spec.pair_chunk):
        basis = design[start : start + spec.pair_chunk]  # [k,T,H]
        k = basis.shape[0]
        batch_sign = torch.where(
            torch.rand(k, batch, 1, device=y.device, generator=state.generator) < 0.5,
            -torch.ones((), device=y.device, dtype=model.W_ih.dtype),
            torch.ones((), device=y.device, dtype=model.W_ih.dtype),
        )
        tangent = torch.zeros(k, batch, hidden, device=y.device, dtype=model.W_ih.dtype)
        response = torch.zeros(k, batch, device=y.device, dtype=model.W_ih.dtype)
        direct = torch.zeros_like(response)
        for step in range(steps):
            direction = basis[:, step, None, :] * batch_sign
            tangent_a = tangent @ model.W_hh.T + direction
            tangent = (1.0 - cache["h_seq"][:, step].square())[None] * tangent_a
            response.add_(torch.einsum("bh,kbh->kb", q_h[:, step], tangent), alpha=1.0 / steps)
            direct.add_(
                torch.einsum("bh,kbh->kb", q_local[:, step], direction),
                alpha=1.0 / steps,
            )
            tangent_sq.add_(tangent.square().sum())
            tangent_count += tangent.numel()
            tangent_max = torch.maximum(tangent_max, tangent.abs().max())
        residual = response - direct
        response_sq.add_(residual.square().sum())
        response_count += residual.numel()
        for step in range(steps):
            direction = basis[:, step, None, :] * batch_sign
            delayed_sum[:, step].add_(torch.einsum("kb,kbh->bh", residual, direction))

    if not torch.isfinite(delayed_sum).all() or not torch.isfinite(tangent_sq):
        raise FloatingPointError("nonfinite DCT tangent estimate")
    # Each normalized complete Hadamard cycle resolves the hidden dimension.
    # Uniformly sampled unit-norm DCT rows require the T/C inverse-inclusion
    # factor.  Low-frequency mode uses the same scale deliberately so its
    # projected update remains comparable to the unbiased arm.
    delayed = delayed_sum * (steps / temporal_rank)
    g_a = q_local / steps + delayed
    return {
        "g_a": g_a.to(model.W_ih.dtype),
        "temporal_rank": float(temporal_rank),
        "jvp_evaluations": float(spec.pairs * steps),
        "analytic_local_derivatives": 1.0,
        "backward_calls": 0.0,
        "delayed_rms": float(delayed.square().mean().sqrt()),
        "response_rms": float((response_sq / max(1, response_count)).sqrt()),
        "tangent_rms": float((tangent_sq / max(1, tangent_count)).sqrt()),
        "tangent_max": float(tangent_max),
        "dct_indices": dct_indices.detach().cpu().tolist(),
    }


@torch.no_grad()
def parameter_signals(
    model: CharRNN,
    cache: Mapping[str, torch.Tensor],
    y: torch.Tensor,
    g_a: torch.Tensor,
    spec: V60CreditSpec,
) -> Dict[str, torch.Tensor]:
    batch, steps, hidden = g_a.shape
    signal_input = torch.zeros_like(model.W_ih)
    signal_input.index_add_(1, cache["x_idx"].reshape(-1), g_a.reshape(-1, hidden).T)
    target = smoothed_targets(
        y, model.cfg.vocab_size, spec.label_smoothing, dtype=cache["logits"].dtype
    )
    error = target - torch.softmax(cache["logits"], dim=-1)
    return {
        "W_ih": signal_input / batch,
        "W_hh": torch.einsum("bth,btj->hj", g_a, cache["h_prev"]) / batch,
        "b_h": g_a.sum(dim=1).mean(dim=0),
        "W_out": torch.einsum("btv,bth->vh", error, cache["h_seq"]) / (batch * steps),
        "b_out": error.mean(dim=(0, 1)),
    }


@torch.no_grad()
def project_spectral_norm_(matrix: torch.Tensor, cap: Optional[float]) -> float:
    if cap is None:
        return float("nan")
    spectral = torch.linalg.matrix_norm(matrix.float(), ord=2)
    if spectral > cap:
        matrix.mul_((cap / spectral).to(matrix.dtype))
        spectral = torch.as_tensor(cap, device=matrix.device)
    return float(spectral)


@torch.no_grad()
def forward_credit_step(
    model: CharRNN,
    state: ForwardCreditState,
    x: torch.Tensor,
    y: torch.Tensor,
    spec: V60CreditSpec,
) -> Dict[str, Any]:
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("forward-credit parameters must have requires_grad=False")
    logits, cache = rollout_cache(model, x)
    hard_loss = float(sequence_cross_entropy(logits, y))
    if spec.credit_engine == "local_only":
        estimate = estimate_local_only(model, cache, y, spec)
    else:
        estimate = estimate_temporal_dct(model, state, cache, y, spec)
    signals = parameter_signals(model, cache, y, estimate.pop("g_a"), spec)
    scale = schedule_scale(state.progress, spec)
    for name, parameter in model.named_parameters():
        lr = spec.lr_head if name in {"W_out", "b_out"} else spec.lr_recurrent
        state.slots[name].step(
            parameter,
            signals[name].to(parameter.dtype),
            lr=lr * scale,
            beta1=spec.beta1,
            beta2=spec.beta2,
            eps=spec.adam_eps,
            max_signal_rms=spec.max_signal_rms,
            weight_decay=spec.weight_decay,
        )
    spectral = project_spectral_norm_(model.W_hh, spec.recurrent_spectral_cap)
    state.global_step += 1
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise RuntimeError("forward-credit training created a .grad buffer")
    return {
        "batch_loss": hard_loss,
        "bpc": hard_loss / math.log(2.0),
        "lr_scale": scale,
        "recurrent_spectral_norm": spectral,
        **estimate,
    }


# %% [markdown]
# ## Evaluation, epoch training, and independent checkpoints

# %%
@torch.no_grad()
def evaluate(
    model: CharRNN,
    data: TextData,
    run: V60RunConfig,
    device: torch.device | str,
    *,
    split: str = "validation",
    seq_len: Optional[int] = None,
    seed_offset: int = 100_000,
) -> Dict[str, float]:
    tokens = getattr(data, split)
    stream = BatchStream(run.seed + seed_offset)
    length = run.seq_len if seq_len is None else seq_len
    losses = []
    for _ in range(run.eval_batches):
        x, y = stream.sample(tokens, run.batch_size, length, torch.device(device))
        losses.append(float(sequence_cross_entropy(model(x), y)))
    loss = float(np.mean(losses))
    return {"loss": loss, "bpc": loss / math.log(2.0), "perplexity": math.exp(loss)}


def _mean_metrics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    """Average scalar metrics, synchronizing device tensors once per epoch.

    BlockRTRL deliberately returns device-resident scalar diagnostics.  Stacking
    them here avoids a Python/CUDA synchronization at every training step.
    """

    if not rows:
        return {}
    keys = set.intersection(
        *[
            {
                key
                for key, value in row.items()
                if isinstance(value, (int, float))
                or (torch.is_tensor(value) and value.numel() == 1)
            }
            for row in rows
        ]
    )
    result: Dict[str, float] = {}
    tensor_keys: List[str] = []
    tensor_means: List[torch.Tensor] = []
    for key in sorted(keys):
        values = [row[key] for row in rows]
        tensors = [value for value in values if torch.is_tensor(value)]
        if tensors:
            device = tensors[0].device
            stacked = torch.stack(
                [torch.as_tensor(value, device=device, dtype=torch.float64).reshape(()) for value in values]
            )
            tensor_keys.append(key)
            tensor_means.append(stacked.mean())
        elif all(math.isfinite(float(value)) for value in values):
            result[key] = float(np.mean(values))
    if tensor_means:
        host_values = torch.stack(tensor_means).detach().cpu().tolist()
        result.update(
            (key, float(value))
            for key, value in zip(tensor_keys, host_values)
            if math.isfinite(float(value))
        )
    return result


def save_forward_checkpoint(
    path: Path | str,
    *,
    model: CharRNN,
    state: ForwardCreditState,
    batch_stream: BatchStream,
    history: Sequence[Mapping[str, Any]],
    run: V60RunConfig,
    spec: V60CreditSpec,
    epoch: int,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(
        {
            "epoch": epoch,
            "model": clone_cpu_state_dict(model),
            "forward_state": state.state_dict(),
            "batch_stream": batch_stream.state_dict(),
            "history": list(history),
            "run": asdict(run),
            "spec": asdict(spec),
        },
        path,
    )
    return path


def train_forward_credit(
    initial_state: Mapping[str, torch.Tensor],
    data: TextData,
    run: V60RunConfig,
    spec: V60CreditSpec,
    device: torch.device | str,
    *,
    resume_checkpoint: Optional[Path | str] = None,
    epoch_callback: Optional[Callable[[Mapping[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Train one arm and save it at every epoch before any other arm starts."""

    device = torch.device(device)
    cfg = CharRNNConfig(vocab_size=data.vocab_size, hidden_dim=initial_state["b_h"].numel())
    model = make_model(
        cfg,
        device=device,
        seed=run.seed,
        requires_grad=False,
        initial_state=initial_state,
    )
    state = ForwardCreditState(model, run.seed + 17)
    stream = BatchStream(run.seed + 29)
    history: List[Dict[str, Any]] = []
    start_epoch = 1
    if resume_checkpoint is not None:
        saved = torch.load(resume_checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        state.load_state_dict(saved["forward_state"])
        stream.load_state_dict(saved["batch_stream"])
        history = list(saved["history"])
        start_epoch = int(saved["epoch"]) + 1

    output = Path(run.output_dir)
    arm_name = f"{spec.credit_engine}_K{spec.pairs}_{spec.temporal_policy}_seed{run.seed}"
    best = {"bpc": float("inf"), "epoch": 0, "model": clone_cpu_state_dict(model)}
    started = time.time()
    for epoch in range(start_epoch, run.epochs + 1):
        state.progress = (epoch - 1) / max(1, run.epochs - 1)
        seq_len = (
            run.curriculum_short_seq_len
            if run.epochs > run.curriculum_switch_epoch and epoch <= run.curriculum_switch_epoch
            else run.seq_len
        )
        batch_rows = []
        epoch_started = time.time()
        for _ in range(run.steps_per_epoch):
            x, y = stream.sample(data.train, run.batch_size, seq_len, device)
            batch_rows.append(forward_credit_step(model, state, x, y, spec))
        row: Dict[str, Any] = {
            "method": spec.credit_engine,
            "pairs": spec.pairs,
            "epoch": epoch,
            "seq_len": seq_len,
            "epoch_runtime_sec": time.time() - epoch_started,
            "elapsed_sec": time.time() - started,
            **_mean_metrics(batch_rows),
        }
        if epoch % run.eval_every == 0 or epoch == run.epochs:
            validation = evaluate(model, data, run, device, seq_len=seq_len)
            row.update({f"validation_{key}": value for key, value in validation.items()})
            if validation["bpc"] < best["bpc"]:
                best = {"bpc": validation["bpc"], "epoch": epoch, "model": clone_cpu_state_dict(model)}
        history.append(row)
        checkpoint = output / arm_name / f"epoch_{epoch:03d}.pt"
        save_forward_checkpoint(
            checkpoint,
            model=model,
            state=state,
            batch_stream=stream,
            history=history,
            run=run,
            spec=spec,
            epoch=epoch,
        )
        atomic_json_save(history, output / arm_name / "history.json")
        if epoch_callback is not None:
            epoch_callback(row)

    return {
        "method": spec.credit_engine,
        "model": model,
        "state": state,
        "history": history,
        "best": best,
        "elapsed_sec": time.time() - started,
        "final_checkpoint": str(output / arm_name / f"epoch_{run.epochs:03d}.pt"),
    }


# ---------------------------------------------------------------------------
# Vectorized exact block-local RTRL
# ---------------------------------------------------------------------------


V60_BLOCK_LEAKS: Tuple[float, ...] = (
    1.0,
    1.0 / 2.0,
    1.0 / 4.0,
    1.0 / 8.0,
    1.0 / 12.0,
    1.0 / 16.0,
    1.0 / 24.0,
    1.0 / 32.0,
)
"""Eight timescales, all with characteristic time at most 32 tokens.

The v59 1/64 and 1/128 blocks could only move 31% and 17% of the way to a new
fixed point over 48 and 24 tokens respectively.  They are replaced by 1/12
and 1/24; the original useful 1/16 and 1/32 blocks are retained.
"""


def _block_parameters(model: torch.nn.Module) -> Tuple[torch.Tensor, ...]:
    """Return canonical block parameters without constraining model naming.

    Required attributes are ``W_in``, ``W_rec``, ``b_h``, ``M``, ``b_mix``,
    ``W_out`` and ``b_out``.  ``W_in``/``b_h`` may be flattened across blocks.
    """

    W_rec = model.W_rec
    if W_rec.ndim != 3 or W_rec.shape[-1] != W_rec.shape[-2]:
        raise ValueError("W_rec must have shape [blocks, block_size, block_size]")
    groups, block_size, _ = W_rec.shape
    W_in = model.W_in
    if W_in.ndim == 2:
        W_in = W_in.reshape(groups, block_size, W_in.shape[-1])
    if W_in.ndim != 3 or W_in.shape[:2] != (groups, block_size):
        raise ValueError("W_in must have shape [blocks, block_size, vocab] or [hidden, vocab]")
    b_h = model.b_h.reshape(groups, block_size)
    return W_in, W_rec, b_h, model.M, model.b_mix, model.W_out, model.b_out


@torch.no_grad()
def project_block_spectral_batched_(model: torch.nn.Module, cap: float = 1.0) -> Dict[str, torch.Tensor]:
    """Project all recurrent blocks in one batched SVD operation."""

    if cap <= 0:
        raise ValueError("spectral cap must be positive")
    singular_max = torch.linalg.svdvals(model.W_rec.float())[..., 0]
    scale = torch.clamp(cap / singular_max.clamp_min(1e-12), max=1.0)
    model.W_rec.mul_(scale[:, None, None].to(model.W_rec))
    projected = (scale < 1.0).sum()
    # Keep diagnostics on device. _mean_metrics performs one epoch-boundary sync.
    return {
        "block_spectral_max_before": singular_max.max(),
        "block_spectral_projected": projected,
    }


@torch.no_grad()
def vectorized_block_rtrl_signals(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    label_smoothing: float = 0.0,
    leaks: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor]:
    """Compute exact block-local negative gradients using vectorized RTRL.

    The recurrent trace is reset explicitly on every call.  There is one Python
    loop over sequence time (the recurrence is inherently sequential), but no
    loop over batch, block, neuron, token or parameter and no scalar device sync
    inside the loop.  Direct trace injection uses ``scatter_add_``.

    Signals are *negative* loss gradients, matching an additive MomentSlot
    update.  The returned recurrent signals use the model's original flattened
    shapes where appropriate.
    """

    if x.ndim != 2 or y.shape != x.shape:
        raise ValueError("x and y must both have shape [batch, steps]")
    W_in, W_rec, b_h, M, b_mix, W_out, b_out = _block_parameters(model)
    batch, steps = x.shape
    groups, block_size, vocab = W_in.shape
    hidden = groups * block_size
    if M.shape[-1] != hidden:
        raise ValueError("mixer input width must equal blocks * block_size")
    if W_out.shape[0] != vocab:
        raise ValueError("input and output vocabulary sizes must match")
    if leaks is None:
        if hasattr(model, "alphas"):
            leaks = model.alphas
        else:
            leaks = torch.tensor(V60_BLOCK_LEAKS, device=x.device, dtype=W_in.dtype)
    alpha = leaks.to(device=x.device, dtype=W_in.dtype).reshape(1, groups, 1)
    if alpha.shape[1] != groups:
        raise ValueError(f"expected {groups} leak rates, got {alpha.shape[1]}")

    # E[..., output_neuron, local_parameter]. These are deliberately allocated
    # here, making E_0=0 independently of any prior batch or checkpoint.
    E_in = torch.zeros(batch, groups, block_size, block_size * vocab, device=x.device, dtype=W_in.dtype)
    E_rec = torch.zeros(batch, groups, block_size, block_size * block_size, device=x.device, dtype=W_in.dtype)
    E_bias = torch.zeros(batch, groups, block_size, block_size, device=x.device, dtype=W_in.dtype)
    h = torch.zeros(batch, groups, block_size, device=x.device, dtype=W_in.dtype)

    sig_in = torch.zeros_like(W_in)
    sig_rec = torch.zeros_like(W_rec)
    sig_bias = torch.zeros_like(b_h)
    sig_M = torch.zeros_like(M)
    sig_b_mix = torch.zeros_like(b_mix)
    sig_out = torch.zeros_like(W_out)
    sig_b_out = torch.zeros_like(b_out)
    logits_seq: List[torch.Tensor] = []
    trace_sq_sum = torch.zeros((), device=x.device, dtype=torch.float64)
    trace_max = torch.zeros((), device=x.device, dtype=torch.float32)

    eye_indices = torch.arange(block_size, device=x.device)
    in_row_offset = (eye_indices * vocab).reshape(1, 1, block_size, 1)
    rec_row_offset = (eye_indices * block_size).reshape(1, 1, block_size, 1)
    bias_index = eye_indices.reshape(1, 1, block_size, 1)
    identity = torch.eye(block_size, device=x.device, dtype=W_in.dtype).reshape(1, 1, block_size, block_size)
    normalizer = float(max(1, batch * steps))

    for step in range(steps):
        token = x[:, step]
        target = y[:, step]
        previous = h
        # Advanced indexing stays on device: [G,S,B] -> [B,G,S].
        input_drive = W_in[:, :, token].permute(2, 0, 1)
        preactivation = input_drive + torch.einsum("bgj,gij->bgi", previous, W_rec) + b_h
        nonlinear = torch.tanh(preactivation)
        derivative = 1.0 - nonlinear.square()
        h = (1.0 - alpha) * previous + alpha * nonlinear

        local_jacobian = (1.0 - alpha)[..., None] * identity + (
            alpha * derivative
        )[..., None] * W_rec.unsqueeze(0)
        E_in = torch.einsum("bgij,bgjp->bgip", local_jacobian, E_in)
        E_rec = torch.einsum("bgij,bgjp->bgip", local_jacobian, E_rec)
        E_bias = torch.einsum("bgij,bgjp->bgip", local_jacobian, E_bias)

        direct = alpha * derivative
        token_index = token.reshape(batch, 1, 1, 1).expand(-1, groups, block_size, 1)
        E_in.scatter_add_(-1, in_row_offset + token_index, direct.unsqueeze(-1))
        rec_index = rec_row_offset + eye_indices.reshape(1, 1, 1, block_size)
        rec_index = rec_index.expand(batch, groups, block_size, block_size)
        rec_source = direct.unsqueeze(-1) * previous.unsqueeze(-2)
        E_rec.scatter_add_(-1, rec_index, rec_source)
        E_bias.scatter_add_(-1, bias_index.expand(batch, groups, block_size, 1), direct.unsqueeze(-1))

        flat_h = h.reshape(batch, hidden)
        mix_pre = flat_h @ M.T + b_mix
        mix = torch.tanh(mix_pre)
        logits = mix @ W_out.T + b_out
        logits_seq.append(logits)

        # Preserve fp64 exactly in diagnostics. Production models normally use
        # fp32; mixed-precision callers should invoke this routine outside
        # autocast because eligibility state is intentionally precision-clean.
        probabilities = torch.softmax(logits, -1)
        target_distribution = torch.full_like(probabilities, label_smoothing / vocab)
        target_distribution.scatter_add_(
            1,
            target[:, None],
            torch.full((batch, 1), 1.0 - label_smoothing, device=x.device, dtype=probabilities.dtype),
        )
        output_credit = target_distribution - probabilities
        mix_credit = (output_credit @ W_out) * (1.0 - mix.square())
        hidden_credit = (mix_credit @ M).reshape(batch, groups, block_size)

        sig_out.add_((output_credit.T @ mix / normalizer).to(sig_out))
        sig_b_out.add_((output_credit.sum(0) / normalizer).to(sig_b_out))
        sig_M.add_((mix_credit.T @ flat_h / normalizer).to(sig_M))
        sig_b_mix.add_((mix_credit.sum(0) / normalizer).to(sig_b_mix))
        sig_in.add_((torch.einsum("bgi,bgip->gp", hidden_credit, E_in) / normalizer).reshape_as(sig_in).to(sig_in))
        sig_rec.add_((torch.einsum("bgi,bgip->gp", hidden_credit, E_rec) / normalizer).reshape_as(sig_rec).to(sig_rec))
        sig_bias.add_((torch.einsum("bgi,bgip->gp", hidden_credit, E_bias) / normalizer).reshape_as(sig_bias).to(sig_bias))

        trace_sq_sum.add_(E_in.double().square().sum() + E_rec.double().square().sum() + E_bias.double().square().sum())
        trace_max = torch.maximum(
            trace_max,
            torch.maximum(E_in.float().abs().amax(), torch.maximum(E_rec.float().abs().amax(), E_bias.float().abs().amax())),
        )

    logits_all = torch.stack(logits_seq, dim=1)
    loss = F.cross_entropy(logits_all.reshape(-1, vocab), y.reshape(-1))
    parameter_count = E_in.numel() + E_rec.numel() + E_bias.numel()
    metrics = {
        "batch_hard_loss": loss.detach(),
        "eligibility_rms": torch.sqrt(trace_sq_sum / max(1, steps * parameter_count)),
        "eligibility_abs_max": trace_max,
        "eligibility_nonfinite": (
            (~torch.isfinite(E_in)).sum()
            + (~torch.isfinite(E_rec)).sum()
            + (~torch.isfinite(E_bias)).sum()
        ),
        "backward_calls": torch.zeros((), device=x.device),
    }
    original_W_in = model.W_in
    original_b_h = model.b_h
    signals = {
        "W_in": sig_in.reshape_as(original_W_in),
        "W_rec": sig_rec,
        "b_h": sig_bias.reshape_as(original_b_h),
        "M": sig_M,
        "b_mix": sig_b_mix,
        "W_out": sig_out,
        "b_out": sig_b_out,
    }
    return signals, metrics, logits_all


# ---------------------------------------------------------------------------
# Atomic artifacts and generic epoch runners
# ---------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_json_save(value: Any, path: Path | str) -> Path:
    """Durably replace a JSON file without exposing a partial write."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(_jsonable(value), handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return destination


def atomic_torch_save(value: Any, path: Path | str) -> Path:
    """Durably replace a torch checkpoint without exposing a partial write."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        torch.save(value, temporary)
        with open(temporary, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return destination


def load_torch_checkpoint(path: Path | str) -> Any:
    try:
        return torch.load(Path(path), map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch before weights_only was introduced.
        return torch.load(Path(path), map_location="cpu")


@dataclass(frozen=True)
class ArmSpec:
    """A completely identified experimental arm."""

    name: str
    method: str
    seed: int
    params: Mapping[str, Any] = field(default_factory=dict)

    @property
    def uid(self) -> str:
        canonical = json.dumps(_jsonable(asdict(self)), sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
        slug = re.sub(r"[^a-zA-Z0-9_.-]+", "-", self.name).strip("-").lower()[:48]
        return f"{slug}-{digest}"


class EpochRunner(Protocol):
    """Integration boundary between algorithms and the durable pipeline."""

    def train_epoch(self, epoch: int, steps_per_epoch: int) -> Mapping[str, float]: ...

    def evaluate(self) -> Mapping[str, float]: ...

    def state_dict(self) -> Mapping[str, Any]: ...


RunnerFactory = Callable[[ArmSpec, Optional[Mapping[str, Any]]], EpochRunner]


@dataclass(frozen=True)
class HalvingConfig:
    budgets: Tuple[int, ...] = (2, 6, 18)
    keep_fraction: float = 1.0 / 3.0
    steps_per_epoch: int = 80
    metric: str = "val_bpc"
    tie_tolerance: float = 0.002
    divergence_patience: int = 2

    def __post_init__(self) -> None:
        if not self.budgets or any(a >= b for a, b in zip(self.budgets, self.budgets[1:])):
            raise ValueError("budgets must be strictly increasing")
        if not 0.0 < self.keep_fraction <= 1.0:
            raise ValueError("keep_fraction must be in (0, 1]")
        if self.steps_per_epoch <= 0:
            raise ValueError("steps_per_epoch must be positive")


def arm_artifact_dir(root: Path | str, arm: ArmSpec) -> Path:
    return Path(root) / arm.uid


def _read_history(directory: Path) -> List[Dict[str, Any]]:
    path = directory / "history.json"
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return list(json.load(handle))


def _latest_checkpoint(directory: Path) -> Optional[Path]:
    path = directory / "latest.pt"
    return path if path.exists() else None


def train_arm_to_budget(
    factory: RunnerFactory,
    arm: ArmSpec,
    *,
    target_epochs: int,
    steps_per_epoch: int,
    artifact_root: Path | str,
    metric: str = "val_bpc",
    divergence_patience: int = 2,
) -> Dict[str, Any]:
    """Resume an arm and atomically save state plus metrics after every epoch."""

    directory = arm_artifact_dir(artifact_root, arm)
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json_save(arm, directory / "arm.json")
    history = _read_history(directory)
    latest = _latest_checkpoint(directory)
    checkpoint = load_torch_checkpoint(latest) if latest is not None else None
    completed = int(checkpoint.get("completed_epoch", 0)) if checkpoint else 0
    history_epoch = int(history[-1]["epoch"]) if history else -1
    if checkpoint and history_epoch < completed and checkpoint.get("row") is not None:
        # Recover the narrow interruption window after latest.pt was replaced
        # but before history.json was replaced.
        history.append(dict(checkpoint["row"]))
        atomic_json_save(history, directory / "history.json")
        history_epoch = completed
    if history and history_epoch != completed:
        raise RuntimeError(f"history/checkpoint mismatch for {arm.uid}")
    runner = factory(arm, checkpoint.get("runner_state") if checkpoint else None)
    initial_metric = float(checkpoint.get("initial_metric", float("nan"))) if checkpoint else float("nan")
    bad_epochs = int(checkpoint.get("bad_epochs", 0)) if checkpoint else 0
    best_metric = float(checkpoint.get("best_metric", float("inf"))) if checkpoint else float("inf")
    best_epoch = int(checkpoint.get("best_epoch", 0)) if checkpoint else 0
    elapsed_prior = float(checkpoint.get("elapsed_sec", 0.0)) if checkpoint else 0.0
    started = time.perf_counter()

    if completed == 0 and not history:
        initial = dict(runner.evaluate())
        if metric not in initial:
            raise KeyError(f"runner.evaluate() did not return selection metric {metric!r}")
        initial_metric = float(initial[metric])
        best_metric = initial_metric
        row = {"epoch": 0, "elapsed_sec": 0.0, "arm_uid": arm.uid, "method": arm.method, "seed": arm.seed, **initial}
        history.append(_jsonable(row))
        # Epoch zero is also independently recoverable.
        initial_state = {
            "format": "v60-epoch-runner-v1",
            "arm": asdict(arm),
            "completed_epoch": 0,
            "runner_state": runner.state_dict(),
            "initial_metric": initial_metric,
            "best_metric": best_metric,
            "best_epoch": 0,
            "bad_epochs": 0,
            "elapsed_sec": 0.0,
            "row": row,
        }
        atomic_torch_save(initial_state, directory / "epoch_0000.pt")
        atomic_torch_save(initial_state, directory / "latest.pt")
        atomic_json_save(history, directory / "history.json")

    status = "completed"
    failure: Optional[str] = None
    for epoch in range(completed + 1, target_epochs + 1):
        epoch_started = time.perf_counter()
        train_metrics = dict(runner.train_epoch(epoch, steps_per_epoch))
        evaluation = dict(runner.evaluate())
        if metric not in evaluation:
            raise KeyError(f"runner.evaluate() did not return selection metric {metric!r}")
        score = float(evaluation[metric])
        elapsed = elapsed_prior + time.perf_counter() - started
        row = {
            "epoch": epoch,
            "elapsed_sec": elapsed,
            "epoch_runtime_sec": time.perf_counter() - epoch_started,
            "arm_uid": arm.uid,
            "method": arm.method,
            "seed": arm.seed,
            **train_metrics,
            **evaluation,
        }
        finite = all(math.isfinite(float(value)) for value in evaluation.values() if isinstance(value, (int, float)))
        if finite and score < best_metric:
            best_metric, best_epoch = score, epoch
        bad_epochs = bad_epochs + 1 if (not finite or score > initial_metric) else 0
        history.append(_jsonable(row))
        state = {
            "format": "v60-epoch-runner-v1",
            "arm": asdict(arm),
            "completed_epoch": epoch,
            "runner_state": runner.state_dict(),
            "initial_metric": initial_metric,
            "best_metric": best_metric,
            "best_epoch": best_epoch,
            "bad_epochs": bad_epochs,
            "elapsed_sec": elapsed,
            "row": row,
        }
        # Save the immutable epoch file first. latest/history become visible only
        # after that complete recovery point exists.
        atomic_torch_save(state, directory / f"epoch_{epoch:04d}.pt")
        atomic_torch_save(state, directory / "latest.pt")
        atomic_json_save(history, directory / "history.json")
        atomic_json_save({"status": "running", "completed_epoch": epoch, "best_metric": best_metric, "best_epoch": best_epoch}, directory / "status.json")
        if not finite:
            status, failure = "failed", "nonfinite evaluation"
            break
        if bad_epochs >= divergence_patience:
            status, failure = "pruned", f"selection metric exceeded initialization for {bad_epochs} epochs"
            break

    summary = {
        "arm_uid": arm.uid,
        "name": arm.name,
        "method": arm.method,
        "seed": arm.seed,
        "params": dict(arm.params),
        "status": status,
        "failure": failure,
        "completed_epoch": int(history[-1]["epoch"]),
        "target_epochs": target_epochs,
        "best_metric": best_metric,
        "best_epoch": best_epoch,
        "elapsed_sec": float(history[-1]["elapsed_sec"]),
        "artifact_dir": str(directory),
    }
    atomic_json_save(summary, directory / "summary.json")
    atomic_json_save({**summary}, directory / "status.json")
    return summary


def _rank_stage(rows: Sequence[Mapping[str, Any]], tie_tolerance: float) -> List[Dict[str, Any]]:
    """Rank by metric, using runtime only for candidates within tolerance."""

    remaining = [dict(row) for row in rows if row.get("status") == "completed"]
    ranked: List[Dict[str, Any]] = []
    while remaining:
        floor = min(float(row["best_metric"]) for row in remaining)
        tied = [row for row in remaining if float(row["best_metric"]) <= floor + tie_tolerance]
        tied.sort(key=lambda row: (float(row["elapsed_sec"]), float(row["best_metric"]), str(row["arm_uid"])))
        ranked.extend(tied)
        tied_uids = {row["arm_uid"] for row in tied}
        remaining = [row for row in remaining if row["arm_uid"] not in tied_uids]
    return ranked


def successive_halving(
    factory: RunnerFactory,
    candidates: Sequence[ArmSpec],
    *,
    artifact_root: Path | str,
    config: HalvingConfig = HalvingConfig(),
) -> Dict[str, Any]:
    """Run resumable successive halving, saving a manifest after every arm."""

    if not candidates:
        raise ValueError("successive_halving requires at least one candidate")
    root = Path(artifact_root)
    root.mkdir(parents=True, exist_ok=True)
    active = list(candidates)
    stages: List[Dict[str, Any]] = []
    for stage_index, budget in enumerate(config.budgets):
        stage_rows: List[Dict[str, Any]] = []
        for arm in active:
            try:
                row = train_arm_to_budget(
                    factory,
                    arm,
                    target_epochs=budget,
                    steps_per_epoch=config.steps_per_epoch,
                    artifact_root=root / "arms",
                    metric=config.metric,
                    divergence_patience=config.divergence_patience,
                )
            except Exception as error:  # Preserve all other arms and a readable failure manifest.
                row = {
                    "arm_uid": arm.uid,
                    "name": arm.name,
                    "method": arm.method,
                    "seed": arm.seed,
                    "params": dict(arm.params),
                    "status": "failed",
                    "failure": f"{type(error).__name__}: {error}",
                    "completed_epoch": -1,
                    "target_epochs": budget,
                    "best_metric": float("inf"),
                    "best_epoch": -1,
                    "elapsed_sec": float("inf"),
                }
                atomic_json_save(row, arm_artifact_dir(root / "arms", arm) / "summary.json")
            stage_rows.append(row)
            atomic_json_save(
                {"config": config, "stages": stages + [{"stage": stage_index, "budget": budget, "results": stage_rows}]},
                root / "halving_manifest.json",
            )
        ranked = _rank_stage(stage_rows, config.tie_tolerance)
        if not ranked:
            raise RuntimeError(f"all candidates failed in halving stage {stage_index}")
        keep = len(ranked) if stage_index == len(config.budgets) - 1 else max(1, math.ceil(len(ranked) * config.keep_fraction))
        active_by_uid = {arm.uid: arm for arm in active}
        active = [active_by_uid[row["arm_uid"]] for row in ranked[:keep]]
        stage = {
            "stage": stage_index,
            "budget": budget,
            "results": stage_rows,
            "ranking": [row["arm_uid"] for row in ranked],
            "survivors": [arm.uid for arm in active],
        }
        stages.append(stage)
        atomic_json_save({"config": config, "stages": stages}, root / "halving_manifest.json")
    winner = active[0]
    result = {"winner": asdict(winner), "winner_uid": winner.uid, "stages": stages, "config": asdict(config)}
    atomic_json_save(result, root / "halving_result.json")
    return result


# ---------------------------------------------------------------------------
# Search spaces, multi-seed controls and reporting
# ---------------------------------------------------------------------------


def parameter_grid(values: Mapping[str, Sequence[Any]]) -> Iterable[Dict[str, Any]]:
    keys = tuple(values)
    for combination in itertools.product(*(values[key] for key in keys)):
        yield dict(zip(keys, combination))


def local_only_k_ablation(seed: int = 1523) -> List[ArmSpec]:
    """One exact-local control versus delayed temporal credit at four K values.

    ``local_only`` does not sample candidates, so assigning four nominal K
    values to it would create four duplicate trajectories and mislabel the
    ablation.  K belongs only to the temporal decoder.
    """

    common = {"lr_recurrent": 2e-3, "lr_head": 4e-3, "weight_decay": 1e-3, "lr_schedule": "constant"}
    arms = [ArmSpec("local-only", "local_only", seed, common)]
    arms.extend(
        ArmSpec(
            name=f"temporal-dct-k{k}",
            method="temporal_dct",
            seed=seed,
            params={**common, "pairs": k, "temporal_policy": "random_unbiased"},
        )
        for k in (64, 128, 256, 512)
    )
    return arms


def temporal_decoder_candidates(seed: int = 1523) -> List[ArmSpec]:
    """Candidate grid for the causal low-rank DCT temporal decoder."""

    arms: List[ArmSpec] = []
    grid = parameter_grid(
        {
            "pairs": (64, 128, 256, 512),
            "lr_recurrent": (1e-3, 2e-3, 4e-3),
            "lr_head": (2e-3, 4e-3, 8e-3),
            "weight_decay": (1e-4, 1e-3, 1e-2),
            "lr_schedule": ("constant", "cosine"),
        }
    )
    for index, params in enumerate(grid):
        # Avoid an indiscriminate Cartesian explosion: head LR must be >= hidden
        # LR and no more than 2x it. Successive halving handles the remainder.
        if not params["lr_recurrent"] <= params["lr_head"] <= 2.0 * params["lr_recurrent"]:
            continue
        arms.append(ArmSpec(f"temporal-dct-{index:04d}", "temporal_dct", seed, params))
    return arms


def tuned_adamw_candidates(seed: int = 1523) -> List[ArmSpec]:
    """Matched grids for vanilla and block-architecture AdamW controls."""

    arms: List[ArmSpec] = []
    for architecture in ("vanilla", "block"):
        for lr, weight_decay, schedule in itertools.product(
            (1e-3, 2e-3, 3e-3), (1e-4, 1e-3, 1e-2), ("constant", "cosine")
        ):
            params = {"architecture": architecture, "lr": lr, "weight_decay": weight_decay, "schedule": schedule}
            name = f"adamw-{architecture}-lr{lr:g}-wd{weight_decay:g}-{schedule}"
            arms.append(ArmSpec(name, f"adamw_{architecture}", seed, params))
    return arms


def with_seed(arm: ArmSpec, seed: int, *, suffix: bool = True) -> ArmSpec:
    name = f"{arm.name}-seed{seed}" if suffix else arm.name
    return ArmSpec(name=name, method=arm.method, seed=int(seed), params=copy.deepcopy(dict(arm.params)))


def run_multiseed_controls(
    factory: RunnerFactory,
    selected_arms: Sequence[ArmSpec],
    *,
    artifact_root: Path | str,
    seeds: Sequence[int] = (1523, 1524, 1525),
    epochs: int = 50,
    steps_per_epoch: int = 200,
) -> List[Dict[str, Any]]:
    """Run selected forward arm(s) and both tuned controls on identical seeds."""

    root = Path(artifact_root)
    results: List[Dict[str, Any]] = []
    for seed in seeds:
        for prototype in selected_arms:
            arm = with_seed(prototype, int(seed))
            try:
                summary = train_arm_to_budget(
                    factory,
                    arm,
                    target_epochs=epochs,
                    steps_per_epoch=steps_per_epoch,
                    artifact_root=root / "arms",
                    metric="val_bpc",
                    divergence_patience=2,
                )
            except Exception as error:
                summary = {
                    "arm_uid": arm.uid,
                    "name": arm.name,
                    "method": arm.method,
                    "seed": seed,
                    "params": dict(arm.params),
                    "status": "failed",
                    "failure": f"{type(error).__name__}: {error}",
                }
            results.append(summary)
            atomic_json_save(results, root / "multiseed_manifest.json")
    return results


def load_artifact_histories(artifact_root: Path | str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in Path(artifact_root).glob("**/history.json"):
        try:
            with path.open("r", encoding="utf-8") as handle:
                history = json.load(handle)
            for row in history:
                rows.append({**row, "history_path": str(path)})
        except (OSError, ValueError):
            continue
    return rows


def _best_by_time(history: Sequence[Mapping[str, Any]], wall_time: float, metric: str = "val_bpc") -> float:
    eligible = [float(row[metric]) for row in history if float(row.get("elapsed_sec", math.inf)) <= wall_time and row.get(metric) is not None]
    return min(eligible) if eligible else float("nan")


def equal_budget_summary(rows: Sequence[Mapping[str, Any]], epoch: int = 50) -> Dict[str, Any]:
    """Summarize equal-epoch and equal-wall-clock best BPC by method and seed."""

    grouped: Dict[Tuple[str, int], List[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["method"]), int(row["seed"])), []).append(row)
    for history in grouped.values():
        history.sort(key=lambda row: int(row["epoch"]))
    final_times = [float(history[-1]["elapsed_sec"]) for history in grouped.values() if history]
    common_time = min(final_times) if final_times else float("nan")
    per_run: List[Dict[str, Any]] = []
    for (method, seed), history in grouped.items():
        eligible_epoch = [row for row in history if int(row["epoch"]) <= epoch]
        per_run.append(
            {
                "method": method,
                "seed": seed,
                "equal_epoch_bpc": min(float(row["val_bpc"]) for row in eligible_epoch),
                "equal_wall_bpc": _best_by_time(history, common_time),
                "common_wall_sec": common_time,
            }
        )
    aggregate: List[Dict[str, Any]] = []
    for method in sorted({row["method"] for row in per_run}):
        subset = [row for row in per_run if row["method"] == method]
        aggregate.append(
            {
                "method": method,
                "seeds": len(subset),
                "equal_epoch_mean_bpc": float(np.mean([row["equal_epoch_bpc"] for row in subset])),
                "equal_epoch_std_bpc": float(np.std([row["equal_epoch_bpc"] for row in subset], ddof=1)) if len(subset) > 1 else 0.0,
                "equal_wall_mean_bpc": float(np.mean([row["equal_wall_bpc"] for row in subset])),
                "equal_wall_std_bpc": float(np.std([row["equal_wall_bpc"] for row in subset], ddof=1)) if len(subset) > 1 else 0.0,
            }
        )
    return {"common_wall_sec": common_time, "per_run": per_run, "aggregate": aggregate}


def acceptance_report(
    summary: Mapping[str, Any],
    candidate_method: str = "block_rtrl",
    controls: Tuple[str, str] = ("adamw_vanilla", "adamw_block"),
    margin_bpc: float = 0.01,
) -> Dict[str, Any]:
    """Apply the pre-registered v60 victory criterion without post-hoc relabeling."""

    per_run = list(summary["per_run"])
    by_method_seed = {(row["method"], int(row["seed"])): row for row in per_run}
    seeds = sorted({int(row["seed"]) for row in per_run if row["method"] == candidate_method})
    comparisons: Dict[str, Any] = {}
    all_pass = True
    for control in controls:
        available = [seed for seed in seeds if (control, seed) in by_method_seed and (candidate_method, seed) in by_method_seed]
        epoch_wins = sum(
            by_method_seed[(candidate_method, seed)]["equal_epoch_bpc"] + margin_bpc
            <= by_method_seed[(control, seed)]["equal_epoch_bpc"]
            for seed in available
        )
        wall_wins = sum(
            by_method_seed[(candidate_method, seed)]["equal_wall_bpc"] + margin_bpc
            <= by_method_seed[(control, seed)]["equal_wall_bpc"]
            for seed in available
        )
        cand_epoch = np.mean([by_method_seed[(candidate_method, seed)]["equal_epoch_bpc"] for seed in available]) if available else math.nan
        ctrl_epoch = np.mean([by_method_seed[(control, seed)]["equal_epoch_bpc"] for seed in available]) if available else math.nan
        cand_wall = np.mean([by_method_seed[(candidate_method, seed)]["equal_wall_bpc"] for seed in available]) if available else math.nan
        ctrl_wall = np.mean([by_method_seed[(control, seed)]["equal_wall_bpc"] for seed in available]) if available else math.nan
        passed = (
            len(available) >= 3
            and epoch_wins >= 2
            and wall_wins >= 2
            and cand_epoch + margin_bpc <= ctrl_epoch
            and cand_wall + margin_bpc <= ctrl_wall
        )
        comparisons[control] = {
            "seeds": available,
            "equal_epoch_seed_wins": int(epoch_wins),
            "equal_wall_seed_wins": int(wall_wins),
            "equal_epoch_mean_margin": float(ctrl_epoch - cand_epoch),
            "equal_wall_mean_margin": float(ctrl_wall - cand_wall),
            "passed": bool(passed),
        }
        all_pass = all_pass and passed
    return {
        "candidate": candidate_method,
        "controls": comparisons,
        "declared_victory": bool(all_pass),
        "label": "Alopex victory" if all_pass else "forward-mode baseline",
    }


def plot_v60_histories(rows: Sequence[Mapping[str, Any]], *, title: str = "v60 validation BPC") -> Any:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 5))
    keys = sorted({(str(row["method"]), int(row["seed"])) for row in rows})
    for method, seed in keys:
        selected = sorted(
            (row for row in rows if row["method"] == method and int(row["seed"]) == seed),
            key=lambda row: int(row["epoch"]),
        )
        axis.plot([row["epoch"] for row in selected], [row["val_bpc"] for row in selected], label=f"{method} / {seed}", alpha=0.8)
    axis.set(xlabel="Epoch", ylabel="Validation bits/character", title=title)
    axis.grid(alpha=0.25)
    axis.legend(ncol=2, fontsize=8)
    figure.tight_layout()
    return figure


def plot_local_k_ablation(rows: Sequence[Mapping[str, Any]]) -> Any:
    import matplotlib.pyplot as plt

    points: List[Tuple[int, float]] = []
    local_value: Optional[float] = None
    for row in rows:
        name = str(row.get("name", row.get("arm_uid", "")))
        if name == "local-only" and row.get("best_metric") is not None:
            local_value = float(row["best_metric"])
        match = re.search(r"temporal-dct-k(64|128|256|512)", name)
        if match and row.get("best_metric") is not None:
            points.append((int(match.group(1)), float(row["best_metric"])))
    points.sort()
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot([point[0] for point in points], [point[1] for point in points], "o-")
    if local_value is not None:
        axis.axhline(local_value, color="black", linestyle="--", label=f"local-only: {local_value:.4f}")
        axis.legend()
    axis.set(xscale="log", xlabel="Temporal decoder K", ylabel="Best validation BPC", title="Local-only control versus temporal credit K")
    axis.set_xticks((64, 128, 256, 512), labels=("64", "128", "256", "512"))
    axis.grid(alpha=0.25)
    figure.tight_layout()
    return figure


# %% [markdown]
# ## Concrete block model and durable epoch runners
#
# These adapters make the search pipeline above directly executable.  Every
# runner owns its batch RNG and optimizer/credit state, and `state_dict()` is a
# complete trajectory checkpoint.  Eligibility tensors are intentionally not
# checkpointed: `vectorized_block_rtrl_signals` creates zero E0 on every batch.

# %%
@dataclass(frozen=True)
class BlockRNNConfig:
    vocab_size: int
    hidden_dim: int = 64
    block_size: int = 8
    mixer_dim: int = 60
    recurrent_scale: float = 0.90

    def __post_init__(self) -> None:
        if self.hidden_dim % self.block_size:
            raise ValueError("hidden_dim must be divisible by block_size")
        if self.hidden_dim // self.block_size != len(V60_BLOCK_LEAKS):
            raise ValueError("v60 requires exactly eight recurrent blocks")


class BlockRNN(nn.Module):
    """Block-diagonal recurrence with memoryless cross-block mixing."""

    def __init__(self, cfg: BlockRNNConfig, *, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.cfg = cfg
        groups, size = cfg.hidden_dim // cfg.block_size, cfg.block_size
        self.W_in = nn.Parameter(torch.empty(cfg.hidden_dim, cfg.vocab_size, dtype=dtype))
        self.W_rec = nn.Parameter(torch.empty(groups, size, size, dtype=dtype))
        self.b_h = nn.Parameter(torch.zeros(cfg.hidden_dim, dtype=dtype))
        self.M = nn.Parameter(torch.empty(cfg.mixer_dim, cfg.hidden_dim, dtype=dtype))
        self.b_mix = nn.Parameter(torch.zeros(cfg.mixer_dim, dtype=dtype))
        self.W_out = nn.Parameter(torch.empty(cfg.vocab_size, cfg.mixer_dim, dtype=dtype))
        self.b_out = nn.Parameter(torch.zeros(cfg.vocab_size, dtype=dtype))
        self.register_buffer("alphas", torch.tensor(V60_BLOCK_LEAKS, dtype=dtype))
        nn.init.normal_(self.W_in, std=1.0 / math.sqrt(cfg.vocab_size))
        nn.init.normal_(self.M, std=1.0 / math.sqrt(cfg.hidden_dim))
        nn.init.normal_(self.W_out, std=1.0 / math.sqrt(cfg.mixer_dim))
        with torch.no_grad():
            for group in range(groups):
                orthogonal, _ = torch.linalg.qr(torch.randn(size, size, dtype=dtype))
                self.W_rec[group].copy_(cfg.recurrent_scale * orthogonal)

    def set_requires_grad(self, enabled: bool) -> "BlockRNN":
        for parameter in self.parameters():
            parameter.requires_grad_(enabled)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        W_in, W_rec, b_h, M, b_mix, W_out, b_out = _block_parameters(self)
        batch, steps = x.shape
        groups, size, _ = W_in.shape
        h = torch.zeros(batch, groups, size, device=x.device, dtype=W_in.dtype)
        alpha = self.alphas.reshape(1, groups, 1)
        outputs = []
        for step in range(steps):
            drive = W_in[:, :, x[:, step]].permute(2, 0, 1)
            preactivation = drive + torch.einsum("bgj,gij->bgi", h, W_rec) + b_h
            h = (1.0 - alpha) * h + alpha * torch.tanh(preactivation)
            mixed = torch.tanh(h.reshape(batch, -1) @ M.T + b_mix)
            outputs.append(mixed @ W_out.T + b_out)
        return torch.stack(outputs, dim=1)


def make_block_model(
    cfg: BlockRNNConfig,
    *,
    device: torch.device | str,
    seed: int,
    requires_grad: bool,
    initial_state: Optional[Mapping[str, torch.Tensor]] = None,
    dtype: torch.dtype = torch.float32,
) -> BlockRNN:
    set_seed(seed)
    model = BlockRNN(cfg, dtype=dtype).to(device)
    if initial_state is not None:
        model.load_state_dict(initial_state)
    return model.set_requires_grad(requires_grad)


@torch.no_grad()
def evaluate_any_model(
    model: nn.Module,
    data: TextData,
    run: V60RunConfig,
    device: torch.device,
    seed: int,
    split: str = "validation",
) -> Dict[str, float]:
    stream = BatchStream(seed + (100_000 if split == "validation" else 200_000))
    tokens = getattr(data, split)
    losses = []
    for _ in range(run.eval_batches):
        x, y = stream.sample(tokens, run.batch_size, run.seq_len, device)
        losses.append(float(sequence_cross_entropy(model(x), y)))
    loss = float(np.mean(losses))
    return {"val_loss": loss, "val_bpc": loss / math.log(2.0), "val_perplexity": math.exp(min(20.0, loss))}


def _runner_seq_len(run: V60RunConfig, epoch: int) -> int:
    return run.curriculum_short_seq_len if epoch <= run.curriculum_switch_epoch else run.seq_len


def _credit_spec_from_arm(arm: ArmSpec) -> V60CreditSpec:
    allowed = set(V60CreditSpec.__dataclass_fields__)
    values = {key: value for key, value in dict(arm.params).items() if key in allowed}
    values["credit_engine"] = arm.method
    if arm.method == "local_only":
        values.setdefault("pairs", 64)  # Metadata only; local-only performs no sampling.
    return V60CreditSpec(**values)


@dataclass(frozen=True)
class V60StudyContext:
    data: TextData
    run: V60RunConfig
    device: torch.device
    hidden_dim: int = 64


class ForwardEpochRunner:
    def __init__(self, context: V60StudyContext, arm: ArmSpec, saved: Optional[Mapping[str, Any]]):
        self.context, self.arm = context, arm
        self.run = replace(context.run, seed=arm.seed)
        self.spec = _credit_spec_from_arm(arm)
        cfg = CharRNNConfig(context.data.vocab_size, hidden_dim=context.hidden_dim)
        self.model = make_model(cfg, device=context.device, seed=arm.seed, requires_grad=False)
        self.credit = ForwardCreditState(self.model, arm.seed + 17)
        self.stream = BatchStream(arm.seed + 29)
        if saved:
            self.model.load_state_dict(saved["model"])
            self.credit.load_state_dict(saved["credit"])
            self.stream.load_state_dict(saved["batch_stream"])

    def train_epoch(self, epoch: int, steps_per_epoch: int) -> Mapping[str, float]:
        self.credit.progress = (epoch - 1) / 49.0
        rows = []
        seq_len = _runner_seq_len(self.run, epoch)
        for _ in range(steps_per_epoch):
            x, y = self.stream.sample(self.context.data.train, self.run.batch_size, seq_len, self.context.device)
            rows.append(forward_credit_step(self.model, self.credit, x, y, self.spec))
        return {"seq_len": float(seq_len), **_mean_metrics(rows)}

    def evaluate(self) -> Mapping[str, float]:
        return evaluate_any_model(self.model, self.context.data, self.run, self.context.device, self.arm.seed)

    def state_dict(self) -> Mapping[str, Any]:
        return {"model": clone_cpu_state_dict(self.model), "credit": self.credit.state_dict(), "batch_stream": self.stream.state_dict()}


class BlockRTRLEpochRunner:
    def __init__(self, context: V60StudyContext, arm: ArmSpec, saved: Optional[Mapping[str, Any]]):
        self.context, self.arm = context, arm
        self.run = replace(context.run, seed=arm.seed)
        cfg = BlockRNNConfig(context.data.vocab_size, hidden_dim=context.hidden_dim)
        self.model = make_block_model(cfg, device=context.device, seed=arm.seed, requires_grad=False)
        self.slots = {name: MomentSlot(parameter) for name, parameter in self.model.named_parameters()}
        self.stream = BatchStream(arm.seed + 29)
        if saved:
            self.model.load_state_dict(saved["model"])
            for name, state in saved["slots"].items():
                self.slots[name].load_state_dict(state)
            self.stream.load_state_dict(saved["batch_stream"])

    def train_epoch(self, epoch: int, steps_per_epoch: int) -> Mapping[str, float]:
        params = dict(self.arm.params)
        lr_recurrent = float(params.get("lr_recurrent", 4e-3))
        lr_head = float(params.get("lr_head", 8e-3))
        beta1, beta2 = params.get("betas", (0.80, 0.995))
        weight_decay = float(params.get("weight_decay", 1e-3))
        schedule = str(params.get("lr_schedule", "constant"))
        progress = (epoch - 1) / 49.0
        scale = 1.0 if schedule == "constant" else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        seq_len = _runner_seq_len(self.run, epoch)
        rows = []
        for _ in range(steps_per_epoch):
            x, y = self.stream.sample(self.context.data.train, self.run.batch_size, seq_len, self.context.device)
            signals, metrics, _ = vectorized_block_rtrl_signals(self.model, x, y, label_smoothing=0.02)
            for name, parameter in self.model.named_parameters():
                lr = lr_head if name in {"M", "b_mix", "W_out", "b_out"} else lr_recurrent
                self.slots[name].step(
                    parameter,
                    signals[name],
                    lr=lr * scale,
                    beta1=float(beta1),
                    beta2=float(beta2),
                    eps=1e-8,
                    max_signal_rms=50.0,
                    weight_decay=weight_decay,
                )
            metrics.update(project_block_spectral_batched_(self.model, 1.0))
            rows.append(metrics)
        if any(parameter.grad is not None or parameter.requires_grad for parameter in self.model.parameters()):
            raise RuntimeError("BlockRTRL created autograd state")
        return {"seq_len": float(seq_len), **_mean_metrics(rows)}

    def evaluate(self) -> Mapping[str, float]:
        return evaluate_any_model(self.model, self.context.data, self.run, self.context.device, self.arm.seed)

    def state_dict(self) -> Mapping[str, Any]:
        return {
            "model": clone_cpu_state_dict(self.model),
            "slots": {name: slot.state_dict() for name, slot in self.slots.items()},
            "batch_stream": self.stream.state_dict(),
        }


class AdamWEpochRunner:
    def __init__(self, context: V60StudyContext, arm: ArmSpec, saved: Optional[Mapping[str, Any]]):
        self.context, self.arm = context, arm
        self.run = replace(context.run, seed=arm.seed)
        block = arm.method == "adamw_block"
        if block:
            self.model: nn.Module = make_block_model(
                BlockRNNConfig(context.data.vocab_size, hidden_dim=context.hidden_dim),
                device=context.device,
                seed=arm.seed,
                requires_grad=True,
            )
        else:
            self.model = make_model(
                CharRNNConfig(context.data.vocab_size, hidden_dim=context.hidden_dim),
                device=context.device,
                seed=arm.seed,
                requires_grad=True,
            )
        params = dict(arm.params)
        self.base_lr = float(params.get("lr", 2e-3))
        self.schedule = str(params.get("schedule", "constant"))
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.base_lr, betas=(0.9, 0.999), weight_decay=float(params.get("weight_decay", 1e-3))
        )
        self.stream = BatchStream(arm.seed + 29)
        self.backward_calls = 0
        if saved:
            self.model.load_state_dict(saved["model"])
            self.optimizer.load_state_dict(saved["optimizer"])
            self.stream.load_state_dict(saved["batch_stream"])
            self.backward_calls = int(saved.get("backward_calls", 0))

    def train_epoch(self, epoch: int, steps_per_epoch: int) -> Mapping[str, float]:
        progress = (epoch - 1) / 49.0
        scale = 1.0 if self.schedule == "constant" else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        for group in self.optimizer.param_groups:
            group["lr"] = self.base_lr * scale
        seq_len = _runner_seq_len(self.run, epoch)
        losses = []
        for _ in range(steps_per_epoch):
            x, y = self.stream.sample(self.context.data.train, self.run.batch_size, seq_len, self.context.device)
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), label_smoothing=0.02)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            losses.append(float(loss.detach()))
            self.backward_calls += 1
        return {"seq_len": float(seq_len), "train_objective_loss": float(np.mean(losses)), "backward_calls": float(self.backward_calls)}

    def evaluate(self) -> Mapping[str, float]:
        return evaluate_any_model(self.model, self.context.data, self.run, self.context.device, self.arm.seed)

    def state_dict(self) -> Mapping[str, Any]:
        return {
            "model": clone_cpu_state_dict(self.model),
            "optimizer": self.optimizer.state_dict(),
            "batch_stream": self.stream.state_dict(),
            "backward_calls": self.backward_calls,
        }


_V60_STUDY_CONTEXT: Optional[V60StudyContext] = None


def configure_runner_factory(data: TextData, run: V60RunConfig, device: torch.device | str) -> V60StudyContext:
    global _V60_STUDY_CONTEXT
    _V60_STUDY_CONTEXT = V60StudyContext(data=data, run=run, device=torch.device(device))
    return _V60_STUDY_CONTEXT


def runner_factory(arm: ArmSpec, saved: Optional[Mapping[str, Any]]) -> EpochRunner:
    if _V60_STUDY_CONTEXT is None:
        raise RuntimeError("call configure_runner_factory(DATA, RUN, DEVICE) before launching a study")
    if arm.method in {"local_only", "temporal_dct"}:
        return ForwardEpochRunner(_V60_STUDY_CONTEXT, arm, saved)
    if arm.method == "block_rtrl":
        return BlockRTRLEpochRunner(_V60_STUDY_CONTEXT, arm, saved)
    if arm.method in {"adamw_vanilla", "adamw_block"}:
        return AdamWEpochRunner(_V60_STUDY_CONTEXT, arm, saved)
    raise ValueError(f"unknown arm method {arm.method!r}")


def block_rtrl_candidates(seed: int = 1523) -> List[ArmSpec]:
    pairs = ((1e-3, 2e-3), (2e-3, 4e-3), (4e-3, 8e-3), (8e-3, 12e-3))
    arms = []
    for index, ((lr_rec, lr_head), betas, decay, schedule) in enumerate(
        itertools.product(pairs, ((0.80, 0.995), (0.90, 0.999)), (1e-4, 1e-3, 1e-2), ("constant", "cosine"))
    ):
        arms.append(
            ArmSpec(
                f"block-rtrl-{index:03d}",
                "block_rtrl",
                seed,
                {"lr_recurrent": lr_rec, "lr_head": lr_head, "betas": betas, "weight_decay": decay, "lr_schedule": schedule},
            )
        )
    return arms


def arm_from_dict(value: Mapping[str, Any]) -> ArmSpec:
    return ArmSpec(
        name=str(value["name"]),
        method=str(value["method"]),
        seed=int(value["seed"]),
        params=dict(value.get("params", {})),
    )


def run_required_ablation(
    *,
    artifact_root: Path | str,
    seed: int = 1523,
    epochs: int = 6,
    steps_per_epoch: int = 80,
) -> List[Dict[str, Any]]:
    """Run one exact-local control and temporal DCT at K=64/128/256/512."""

    rows = []
    for arm in local_only_k_ablation(seed):
        rows.append(
            train_arm_to_budget(
                runner_factory,
                arm,
                target_epochs=epochs,
                steps_per_epoch=steps_per_epoch,
                artifact_root=Path(artifact_root) / "arms",
            )
        )
        atomic_json_save(rows, Path(artifact_root) / "ablation_manifest.json")
    return rows


def run_successive_halving_suite(
    *,
    artifact_root: Path | str,
    seed: int = 1523,
    config: HalvingConfig = HalvingConfig(),
) -> Dict[str, Any]:
    """Tune each method family separately so architecture is not a pruning proxy."""

    root = Path(artifact_root)
    families = {
        "temporal_dct": temporal_decoder_candidates(seed),
        "block_rtrl": block_rtrl_candidates(seed),
        "adamw_vanilla": [arm for arm in tuned_adamw_candidates(seed) if arm.method == "adamw_vanilla"],
        "adamw_block": [arm for arm in tuned_adamw_candidates(seed) if arm.method == "adamw_block"],
    }
    results = {}
    for name, candidates in families.items():
        results[name] = successive_halving(
            runner_factory,
            candidates,
            artifact_root=root / name,
            config=config,
        )
        atomic_json_save(results, root / "tuning_suite.json")
    return results


def run_selected_multiseed(
    tuning: Mapping[str, Any],
    *,
    artifact_root: Path | str,
    seeds: Sequence[int] = (1523, 1524, 1525),
    epochs: int = 50,
    steps_per_epoch: int = 200,
) -> List[Dict[str, Any]]:
    selected = [arm_from_dict(tuning[name]["winner"]) for name in ("temporal_dct", "block_rtrl", "adamw_vanilla", "adamw_block")]
    return run_multiseed_controls(
        runner_factory,
        selected,
        artifact_root=artifact_root,
        seeds=seeds,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
    )


__all__ = [
    "V60_BLOCK_LEAKS",
    "vectorized_block_rtrl_signals",
    "project_block_spectral_batched_",
    "ArmSpec",
    "EpochRunner",
    "HalvingConfig",
    "atomic_json_save",
    "atomic_torch_save",
    "train_arm_to_budget",
    "successive_halving",
    "local_only_k_ablation",
    "temporal_decoder_candidates",
    "tuned_adamw_candidates",
    "run_multiseed_controls",
    "load_artifact_histories",
    "equal_budget_summary",
    "acceptance_report",
    "plot_v60_histories",
    "plot_local_k_ablation",
    "BlockRNNConfig",
    "BlockRNN",
    "make_block_model",
    "V60StudyContext",
    "ForwardEpochRunner",
    "BlockRTRLEpochRunner",
    "AdamWEpochRunner",
    "configure_runner_factory",
    "runner_factory",
    "block_rtrl_candidates",
    "run_required_ablation",
    "run_successive_halving_suite",
    "run_selected_multiseed",
]

# %% [markdown]
# ## Minimal smoke run
#
# This cell is disabled by default so importing the source and opening the
# generated notebook has no side effects.  Set `RUN_SMOKE=True` interactively.

# %%
RUN_SMOKE = False

if RUN_SMOKE:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    TEXT = load_tiny_shakespeare()
    DATA = build_text_data(TEXT)
    CONFIG = CharRNNConfig(vocab_size=DATA.vocab_size)
    INITIAL_MODEL = make_model(CONFIG, device=DEVICE, seed=1523, requires_grad=False)
    INITIAL_STATE = clone_cpu_state_dict(INITIAL_MODEL)
    SMOKE_RUN = V60RunConfig(epochs=1, steps_per_epoch=2, batch_size=4, seq_len=12, eval_batches=1)
    SMOKE_SPEC = V60CreditSpec(credit_engine="temporal_dct", pairs=64, pair_chunk=32)
    SMOKE_RESULT = train_forward_credit(INITIAL_STATE, DATA, SMOKE_RUN, SMOKE_SPEC, DEVICE)
    print(SMOKE_RESULT["history"][-1])


# %% [markdown]
# ## Independent fp64 math audit
#
# The audit below is part of this notebook, not an imported test module.  At
# full temporal rank (`K=T*H`) the DCT-Hadamard decoder must equal BPTT.  The
# vectorized block eligibility signal must also equal BPTT for every parameter.
# Backward is used only by this diagnostic reference; all training arms keep
# their own backward-call counters.

# %%
def _alignment(candidate: Sequence[torch.Tensor], reference: Sequence[torch.Tensor]) -> Tuple[float, float]:
    left = torch.cat([value.reshape(-1) for value in candidate])
    right = torch.cat([value.reshape(-1) for value in reference])
    cosine = F.cosine_similarity(left, right, dim=0)
    gain = left.norm() / right.norm().clamp_min(torch.finfo(right.dtype).tiny)
    return float(cosine), float(gain)


def run_fp64_alignment_audit() -> Dict[str, float]:
    device = torch.device("cpu")
    vocab, hidden, steps, batch = 7, 8, 6, 2
    generator = torch.Generator().manual_seed(60)
    x = torch.randint(vocab, (batch, steps), generator=generator)
    y = torch.randint(vocab, (batch, steps), generator=generator)

    # Full-rank temporal decoder against BPTT.
    cfg = CharRNNConfig(vocab, hidden_dim=hidden)
    reference = make_model(cfg, device=device, seed=60, requires_grad=True, dtype=torch.float64)
    state_dict = clone_cpu_state_dict(reference)
    loss = sequence_cross_entropy(reference(x), y)
    loss.backward()
    bptt = [-parameter.grad.detach() for parameter in reference.parameters()]

    forward = make_model(
        cfg,
        device=device,
        seed=60,
        requires_grad=False,
        initial_state=state_dict,
        dtype=torch.float64,
    )
    logits, cache = rollout_cache(forward, x)
    spec = V60CreditSpec(
        credit_engine="temporal_dct",
        pairs=hidden * steps,
        pair_chunk=hidden * steps,
        temporal_policy="random_unbiased",
        label_smoothing=0.0,
    )
    credit_state = ForwardCreditState(forward, seed=61)
    estimate = estimate_temporal_dct(forward, credit_state, cache, y, spec)
    signals = parameter_signals(forward, cache, y, estimate["g_a"], spec)
    tangent_cosine, tangent_gain = _alignment(
        [signals[name] for name, _ in forward.named_parameters()], bptt
    )

    # Vectorized exact block-local RTRL against BPTT.
    block_cfg = BlockRNNConfig(vocab, hidden_dim=hidden, block_size=1, mixer_dim=5)
    # The production leak tuple has eight entries, so block_size=1 keeps eight
    # independent fp64 blocks while making the diagnostic very small.
    block_reference = make_block_model(
        block_cfg, device=device, seed=62, requires_grad=True, dtype=torch.float64
    )
    block_state = clone_cpu_state_dict(block_reference)
    block_loss = sequence_cross_entropy(block_reference(x), y)
    block_loss.backward()
    block_bptt = {
        name: -parameter.grad.detach() for name, parameter in block_reference.named_parameters()
    }
    block_forward = make_block_model(
        block_cfg,
        device=device,
        seed=62,
        requires_grad=False,
        initial_state=block_state,
        dtype=torch.float64,
    )
    block_signals, _, _ = vectorized_block_rtrl_signals(block_forward, x, y)
    block_cosine, block_gain = _alignment(
        [block_signals[name] for name, _ in block_forward.named_parameters()],
        [block_bptt[name] for name, _ in block_forward.named_parameters()],
    )
    spectral = torch.linalg.svdvals(block_forward.W_rec)[..., 0].max()
    result = {
        "tangent_cosine": tangent_cosine,
        "tangent_gain": tangent_gain,
        "block_rtrl_cosine": block_cosine,
        "block_rtrl_gain": block_gain,
        "block_spectral_max": float(spectral),
    }
    assert tangent_cosine >= 0.99 and 0.98 <= tangent_gain <= 1.02, result
    assert block_cosine >= 0.99 and 0.98 <= block_gain <= 1.02, result
    assert all(parameter.grad is None for parameter in forward.parameters())
    assert all(parameter.grad is None for parameter in block_forward.parameters())
    return result


FP64_AUDIT = run_fp64_alignment_audit()
print("fp64 alignment audit:", FP64_AUDIT)


# %% [markdown]
# ## Runnable study configuration
#
# `RUN_REQUIRED_ABLATION` defaults to true only inside a notebook.  It runs one
# exact-local arm and the temporal decoder at K=64,128,256,512, using identical
# initialization and batch streams.  Every arm and epoch is atomically saved.
# The larger tuning and three-seed controls are explicit switches because their
# registered budgets are expensive.  Rerunning a cell resumes completed arms.

# %%
IN_NOTEBOOK = "get_ipython" in globals()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CORPUS_CANDIDATES = (
    Path("current_experimentation/data/tinyshakespeare/input.txt"),
    Path("data/tinyshakespeare/input.txt"),
)
CORPUS_PATH = next((path for path in CORPUS_CANDIDATES if path.exists()), CORPUS_CANDIDATES[0])
TEXT = load_tiny_shakespeare(CORPUS_PATH, download=True)
DATA = build_text_data(TEXT)
STUDY_RUN = V60RunConfig(
    seed=1523,
    epochs=6,
    steps_per_epoch=80,
    batch_size=32,
    seq_len=48,
    eval_batches=16,
    curriculum_switch_epoch=0,
    output_dir="results/v60_temporal_codes",
)
configure_runner_factory(DATA, STUDY_RUN, DEVICE)
ARTIFACT_ROOT = Path(STUDY_RUN.output_dir)

RUN_REQUIRED_ABLATION = IN_NOTEBOOK
RUN_SUCCESSIVE_HALVING = False
RUN_OPTIMIZED_MULTI_SEED = False

print(
    f"device={DEVICE} | vocab={DATA.vocab_size} | train chars={len(DATA.train):,} | "
    f"artifacts={ARTIFACT_ROOT.resolve()}"
)


# %%
ABLATION_SUMMARIES: List[Dict[str, Any]] = []
if RUN_REQUIRED_ABLATION:
    ABLATION_SUMMARIES = run_required_ablation(
        artifact_root=ARTIFACT_ROOT / "local_vs_temporal_k",
        seed=STUDY_RUN.seed,
        epochs=STUDY_RUN.epochs,
        steps_per_epoch=STUDY_RUN.steps_per_epoch,
    )
    for row in ABLATION_SUMMARIES:
        print(
            f"{row['name']:<22} best val BPC={row['best_metric']:.4f} "
            f"epoch={row['best_epoch']} runtime={row['elapsed_sec']:.1f}s status={row['status']}"
        )


# %% [markdown]
# ## Ablation curves: cross-entropy, perplexity, and BPC

# %%
def plot_ablation_quality(summaries: Sequence[Mapping[str, Any]]) -> Any:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    metrics = (("val_loss", "Cross-entropy"), ("val_perplexity", "Perplexity"), ("val_bpc", "Bits/character"))
    for summary in summaries:
        history_path = Path(str(summary["artifact_dir"])) / "history.json"
        history = json.loads(history_path.read_text(encoding="utf-8"))
        epochs = [row["epoch"] for row in history]
        for axis, (metric, label) in zip(axes, metrics):
            axis.plot(epochs, [row[metric] for row in history], marker="o", ms=3, label=summary["name"])
            axis.set(xlabel="Epoch", ylabel=label)
            axis.grid(alpha=0.25)
    axes[0].set_title("Validation cross-entropy")
    axes[1].set_title("Validation perplexity")
    axes[2].set_title("Validation BPC")
    axes[-1].legend(fontsize=8)
    figure.tight_layout()
    return figure


if ABLATION_SUMMARIES:
    plot_ablation_quality(ABLATION_SUMMARIES)
    plot_local_k_ablation(ABLATION_SUMMARIES)


# %% [markdown]
# ## Character probabilities and hidden-state diagnostics
#
# These plots use the final checkpoint of the best ablation arm.  The heatmap
# shows the full vocabulary distribution at every sequence position; the bar
# chart isolates the competitors for one next character; and the activation
# grid exposes temporal selectivity of individual recurrent units.

# %%
@torch.no_grad()
def plot_character_diagnostics(
    summaries: Sequence[Mapping[str, Any]], data: TextData, device: torch.device
) -> Any:
    import matplotlib.pyplot as plt

    winner = min(summaries, key=lambda row: float(row["best_metric"]))
    checkpoint = load_torch_checkpoint(Path(str(winner["artifact_dir"])) / "latest.pt")
    model = make_model(
        CharRNNConfig(data.vocab_size, hidden_dim=64),
        device=device,
        seed=int(winner["seed"]),
        requires_grad=False,
        initial_state=checkpoint["runner_state"]["model"],
    )
    stream = BatchStream(160_023)
    x, y = stream.sample(data.validation, batch_size=1, seq_len=48, device=device)
    logits, cache = rollout_cache(model, x)
    probabilities = torch.softmax(logits[0], dim=-1).cpu()
    activations = cache["h_seq"][0].T.cpu()
    input_text = "".join(data.itos[int(index)] for index in x[0].cpu())
    step = probabilities.shape[0] - 1
    top_probability, top_index = probabilities[step].topk(min(15, data.vocab_size))
    top_labels = [repr(data.itos[int(index)])[1:-1] for index in top_index]

    figure, axes = plt.subplots(3, 1, figsize=(15, 12), constrained_layout=True)
    heatmap = axes[0].imshow(probabilities.T, aspect="auto", origin="lower", cmap="magma")
    axes[0].set(
        title=f"Full next-character distribution — {winner['name']}",
        xlabel="Input sequence position",
        ylabel="Vocabulary index",
    )
    figure.colorbar(heatmap, ax=axes[0], label="Softmax probability")

    axes[1].bar(top_labels, top_probability.numpy())
    axes[1].set(
        title=f"Top next-character competitors after {input_text[-16:]!r}",
        xlabel="Character",
        ylabel="Probability",
        ylim=(0.0, max(0.05, float(top_probability.max()) * 1.1)),
    )

    activation_plot = axes[2].imshow(activations, aspect="auto", cmap="coolwarm", vmin=-1.0, vmax=1.0)
    axes[2].set(
        title="Hidden-unit activation grid",
        xlabel="Input sequence position",
        ylabel="Hidden neuron",
    )
    figure.colorbar(activation_plot, ax=axes[2], label="tanh activation")
    return figure


if ABLATION_SUMMARIES:
    plot_character_diagnostics(ABLATION_SUMMARIES, DATA, DEVICE)


# %% [markdown]
# ## Successive halving and registered controls
#
# Each family is tuned separately at budgets `(2,6,18)` epochs and 80 steps per
# epoch.  This prevents fast architectures from eliminating slower ones before
# their quality can be compared.  The winners then run for 50x200 on seeds
# 1523, 1524, and 1525.  Equal-epoch and equal-wall-clock reports are computed
# without relabeling a failed acceptance test as an Alopex win.

# %%
TUNING_RESULTS: Dict[str, Any] = {}
if RUN_SUCCESSIVE_HALVING:
    TUNING_RESULTS = run_successive_halving_suite(
        artifact_root=ARTIFACT_ROOT / "successive_halving",
        seed=1523,
        config=HalvingConfig(budgets=(2, 6, 18), keep_fraction=1.0 / 3.0, steps_per_epoch=80),
    )

MULTISEED_RESULTS: List[Dict[str, Any]] = []
if RUN_OPTIMIZED_MULTI_SEED:
    if not TUNING_RESULTS:
        tuning_path = ARTIFACT_ROOT / "successive_halving" / "tuning_suite.json"
        TUNING_RESULTS = json.loads(tuning_path.read_text(encoding="utf-8"))
    MULTISEED_RESULTS = run_selected_multiseed(
        TUNING_RESULTS,
        artifact_root=ARTIFACT_ROOT / "multiseed_50x200",
        seeds=(1523, 1524, 1525),
        epochs=50,
        steps_per_epoch=200,
    )
    report_rows = load_artifact_histories(ARTIFACT_ROOT / "multiseed_50x200")
    BUDGET_REPORT = equal_budget_summary(report_rows, epoch=50)
    ACCEPTANCE = acceptance_report(BUDGET_REPORT)
    print(json.dumps(json_ready(BUDGET_REPORT["aggregate"]), indent=2))
    print(json.dumps(json_ready(ACCEPTANCE), indent=2))
