"""v59 radical char-RNN forward-credit experiments.

This module deliberately keeps three methods separate:

* ALOPEX-Node-CV uses antithetic hidden-preactivation interventions.
* ForwardTangent-CV uses manually propagated forward JVP sketches.
* BlockRTRL-Hybrid uses exact block-local real-time recurrent learning.

Only the AdamW controls use ``backward`` during training.  Autograd is used by
the fp64 diagnostics solely as an independent reference.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from alopex_v53_char_rnn_v42_correlative import (
    AdamWSpec,
    CharRNN,
    CharRNNConfig,
    RunConfig,
    TextData,
    build_text_data,
    clone_cpu_state_dict,
    generate_text,
    json_ready,
    load_tiny_shakespeare,
    make_batch,
    make_model,
    sequence_loss_per_sample,
    set_seed,
)


ENGINE_NAMES = {
    "node_fd": "ALOPEX-Node-CV",
    "tangent_cv": "ForwardTangent-CV",
    "block_rtrl": "BlockRTRL-Hybrid",
    "adamw": "AdamW-BPTT",
    "block_adamw": "BlockRNN-AdamW",
}


@dataclass(frozen=True)
class BlockRNNConfig:
    vocab_size: int
    hidden_dim: int = 64
    block_size: int = 8
    mixer_dim: int = 60
    init_scale: float = 0.12
    recurrent_scale: float = 0.90

    def __post_init__(self) -> None:
        if self.hidden_dim % self.block_size:
            raise ValueError("hidden_dim must be divisible by block_size")
        if self.hidden_dim // self.block_size != 8:
            raise ValueError("v59 requires eight recurrent blocks")


@dataclass(frozen=True)
class V59Spec:
    name: str = "v59-forward-credit"
    credit_engine: str = "tangent_cv"
    pairs: int = 512
    pair_chunk: int = 128
    baseline_beta: float = 0.99
    tangent_factorization: bool = True
    sigma_rel: float = 0.01
    sigma_min: float = 1e-4
    rms_beta: float = 0.98
    lr_hidden: float = 2e-3
    lr_head: float = 4e-3
    beta1: float = 0.80
    beta2: float = 0.995
    adam_eps: float = 1e-8
    weight_decay: float = 1e-3
    label_smoothing: float = 0.02
    max_signal_rms: float = 50.0
    damping_initial: float = 0.05
    damping_final: float = 0.50
    head_precondition: bool = True
    lr_schedule: str = "constant"
    lr_final_frac: float = 0.10
    curriculum_seq_lens: Tuple[int, ...] = (24, 48)
    curriculum_switch_epoch: int = 10
    block_spectral_cap: float = 1.0
    metric_every: int = 10

    def __post_init__(self) -> None:
        if self.credit_engine not in {"node_fd", "tangent_cv", "block_rtrl"}:
            raise ValueError(f"Unknown credit_engine={self.credit_engine!r}")
        if self.pairs <= 0 or self.pair_chunk <= 0:
            raise ValueError("pairs and pair_chunk must be positive")
        if self.lr_schedule not in {"constant", "cosine"}:
            raise ValueError("lr_schedule must be constant or cosine")


def _copy_dataclass(instance: Any, **updates: Any) -> Any:
    values = asdict(instance)
    values.update(updates)
    return type(instance)(**values)


class BlockRNN(nn.Module):
    """Eight leaky recurrent blocks and a memoryless dense mixer."""

    def __init__(self, cfg: BlockRNNConfig, *, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.cfg = cfg
        groups = cfg.hidden_dim // cfg.block_size
        h, s, v, m = cfg.hidden_dim, cfg.block_size, cfg.vocab_size, cfg.mixer_dim
        self.W_in = nn.Parameter(torch.empty(h, v, dtype=dtype))
        self.W_rec = nn.Parameter(torch.empty(groups, s, s, dtype=dtype))
        self.b_h = nn.Parameter(torch.zeros(h, dtype=dtype))
        self.M = nn.Parameter(torch.empty(m, h, dtype=dtype))
        self.b_mix = nn.Parameter(torch.zeros(m, dtype=dtype))
        self.W_out = nn.Parameter(torch.empty(v, m, dtype=dtype))
        self.b_out = nn.Parameter(torch.zeros(v, dtype=dtype))
        self.register_buffer(
            "alphas",
            torch.tensor([1.0 / (2**index) for index in range(groups)], dtype=dtype),
        )
        nn.init.normal_(self.W_in, std=1.0 / math.sqrt(v))
        nn.init.normal_(self.M, std=1.0 / math.sqrt(h))
        nn.init.normal_(self.W_out, std=1.0 / math.sqrt(m))
        with torch.no_grad():
            for block in range(groups):
                q, _ = torch.linalg.qr(torch.randn(s, s, dtype=dtype))
                self.W_rec[block].copy_(cfg.recurrent_scale * q)

    def set_requires_grad(self, enabled: bool) -> "BlockRNN":
        for parameter in self.parameters():
            parameter.requires_grad_(enabled)
        return self

    def forward(
        self,
        x: torch.Tensor,
        h0: Optional[torch.Tensor] = None,
        return_cache: bool = False,
    ) -> Any:
        logits, cache = block_rollout_cache(self, x, h0=h0, track_grad=torch.is_grad_enabled())
        return (logits, cache) if return_cache else logits


def make_block_model(
    cfg: BlockRNNConfig,
    device: torch.device,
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


def clone_model_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def assert_forward_only(model: nn.Module) -> None:
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("forward-only model has parameters requiring gradients")
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise RuntimeError("forward-only model acquired a gradient buffer")


def sylvester_hadamard(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if n <= 0 or n & (n - 1):
        raise ValueError("hidden_dim must be a power of two for Hadamard probes")
    matrix = torch.ones(1, 1, device=device, dtype=dtype)
    while matrix.shape[0] < n:
        matrix = torch.cat(
            (torch.cat((matrix, matrix), 1), torch.cat((matrix, -matrix), 1)), 0
        )
    return matrix


def rademacher(
    shape: Sequence[int], device: torch.device, dtype: torch.dtype, generator: torch.Generator
) -> torch.Tensor:
    values = torch.rand(tuple(shape), device=device, generator=generator)
    return torch.where(values < 0.5, -torch.ones((), device=device), torch.ones((), device=device)).to(dtype)


@torch.no_grad()
def make_direction_cycles(
    hidden: int,
    pairs: int,
    batch: int,
    steps: int,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator,
    *,
    unit_norm: bool,
) -> torch.Tensor:
    if pairs % hidden:
        raise ValueError(f"pairs={pairs} must be a multiple of hidden_dim={hidden}")
    hadamard = sylvester_hadamard(hidden, device, dtype)
    cycles: List[torch.Tensor] = []
    for _ in range(pairs // hidden):
        row_perm = torch.randperm(hidden, device=device, generator=generator)
        col_perm = torch.randperm(hidden, device=device, generator=generator)
        base = hadamard[row_perm][:, col_perm]
        base = base * rademacher((hidden, 1), device, dtype, generator)
        cycles.append(base)
    base = torch.cat(cycles, dim=0)
    signs = rademacher((pairs, batch, steps, 1), device, dtype, generator)
    directions = base[:, None, None, :] * signs
    if unit_norm:
        directions = directions / math.sqrt(hidden)
    return directions


@torch.no_grad()
def target_probs(y: torch.Tensor, vocab: int, smoothing: float) -> torch.Tensor:
    target = F.one_hot(y, vocab).float()
    return target * (1.0 - smoothing) + smoothing / vocab


def base_rollout_cache(
    model: CharRNN, x: torch.Tensor, h0: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    batch, steps = x.shape
    h = torch.zeros(batch, model.cfg.hidden_dim, device=x.device, dtype=model.W_ih.dtype) if h0 is None else h0
    h_prev, a_values, h_values, logits_values = [], [], [], []
    for step in range(steps):
        h_prev.append(h)
        a = model.W_ih[:, x[:, step]].T + h @ model.W_hh.T + model.b_h
        h = torch.tanh(a)
        logits = h @ model.W_out.T + model.b_out
        a_values.append(a)
        h_values.append(h)
        logits_values.append(logits)
    logits_seq = torch.stack(logits_values, 1)
    return logits_seq, {
        "x_idx": x,
        "h_prev": torch.stack(h_prev, 1),
        "a_seq": torch.stack(a_values, 1),
        "h_seq": torch.stack(h_values, 1),
        "logits": logits_seq,
    }


def block_rollout_cache(
    model: BlockRNN,
    x: torch.Tensor,
    h0: Optional[torch.Tensor] = None,
    *,
    track_grad: bool = False,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    del track_grad  # graph construction is controlled by the caller's grad mode.
    batch, steps = x.shape
    h = torch.zeros(batch, model.cfg.hidden_dim, device=x.device, dtype=model.W_in.dtype) if h0 is None else h0
    groups, size = model.W_rec.shape[:2]
    h_prev_values, a_values, candidate_values, h_values, z_values, logits_values = [], [], [], [], [], []
    for step in range(steps):
        h_prev_values.append(h)
        old = h.view(batch, groups, size)
        input_term = model.W_in[:, x[:, step]].T.view(batch, groups, size)
        a = input_term + torch.einsum("bgj,gij->bgi", old, model.W_rec) + model.b_h.view(groups, size)
        candidate = torch.tanh(a)
        alpha = model.alphas.view(1, groups, 1)
        h = ((1.0 - alpha) * old + alpha * candidate).reshape(batch, -1)
        z = torch.tanh(h @ model.M.T + model.b_mix)
        logits = z @ model.W_out.T + model.b_out
        a_values.append(a.reshape(batch, -1))
        candidate_values.append(candidate.reshape(batch, -1))
        h_values.append(h)
        z_values.append(z)
        logits_values.append(logits)
    logits_seq = torch.stack(logits_values, 1)
    return logits_seq, {
        "x_idx": x,
        "h_prev": torch.stack(h_prev_values, 1),
        "a_seq": torch.stack(a_values, 1),
        "candidate_seq": torch.stack(candidate_values, 1),
        "h_seq": torch.stack(h_values, 1),
        "z_seq": torch.stack(z_values, 1),
        "logits": logits_seq,
    }


class MomentSlot:
    def __init__(self, like: torch.Tensor):
        self.m = torch.zeros_like(like)
        self.v = torch.zeros_like(like)
        self.t = 0

    @torch.no_grad()
    def delta(self, signal: torch.Tensor, lr: float, spec: V59Spec) -> torch.Tensor:
        rms = signal.float().square().mean().sqrt()
        scale = torch.clamp(spec.max_signal_rms / (rms + 1e-12), max=1.0)
        signal = signal * scale.to(signal.dtype)
        self.t += 1
        self.m.mul_(spec.beta1).add_(signal, alpha=1.0 - spec.beta1)
        self.v.mul_(spec.beta2).addcmul_(signal, signal, value=1.0 - spec.beta2)
        mhat = self.m / (1.0 - spec.beta1**self.t)
        vhat = self.v / (1.0 - spec.beta2**self.t)
        return lr * mhat / (vhat.sqrt() + spec.adam_eps)

    def state_dict(self) -> Dict[str, Any]:
        return {"m": self.m.detach().cpu(), "v": self.v.detach().cpu(), "t": self.t}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.m.copy_(state["m"].to(self.m))
        self.v.copy_(state["v"].to(self.v))
        self.t = int(state["t"])


class ForwardCreditState:
    def __init__(self, model: CharRNN, spec: V59Spec, seed: int):
        device = model.W_ih.device
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.slots = {name: MomentSlot(parameter) for name, parameter in model.named_parameters()}
        self.context_baseline = torch.zeros(
            model.cfg.vocab_size, model.cfg.hidden_dim, device=device, dtype=model.W_ih.dtype
        )
        self.context_counts = torch.zeros(model.cfg.vocab_size, device=device)
        self.rms_a: Optional[float] = None
        self.progress = 0.0
        self.global_step = 0

    def state_dict(self) -> Dict[str, Any]:
        return {
            "slots": {name: slot.state_dict() for name, slot in self.slots.items()},
            "context_baseline": self.context_baseline.detach().cpu(),
            "context_counts": self.context_counts.detach().cpu(),
            "rms_a": self.rms_a,
            "global_step": self.global_step,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        for name, slot_state in state["slots"].items():
            self.slots[name].load_state_dict(slot_state)
        self.context_baseline.copy_(state["context_baseline"].to(self.context_baseline))
        self.context_counts.copy_(state["context_counts"].to(self.context_counts))
        self.rms_a = state.get("rms_a")
        self.global_step = int(state.get("global_step", 0))


class BlockRTRLState:
    def __init__(self, model: BlockRNN, spec: V59Spec):
        self.slots = {name: MomentSlot(parameter) for name, parameter in model.named_parameters()}
        self.progress = 0.0
        self.global_step = 0

    def state_dict(self) -> Dict[str, Any]:
        return {"slots": {name: slot.state_dict() for name, slot in self.slots.items()}, "global_step": self.global_step}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        for name, slot_state in state["slots"].items():
            self.slots[name].load_state_dict(slot_state)
        self.global_step = int(state.get("global_step", 0))


def lr_scale(progress: float, spec: V59Spec) -> float:
    if spec.lr_schedule == "constant":
        return 1.0
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
    return spec.lr_final_frac + (1.0 - spec.lr_final_frac) * cosine


def damping(progress: float, spec: V59Spec) -> float:
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
    return spec.damping_final + (spec.damping_initial - spec.damping_final) * cosine


@torch.no_grad()
def vanilla_local_credits(
    model: CharRNN, cache: Mapping[str, torch.Tensor], y: torch.Tensor, spec: V59Spec
) -> Tuple[torch.Tensor, torch.Tensor]:
    logits = cache["logits"]
    error = target_probs(y, model.cfg.vocab_size, spec.label_smoothing) - torch.softmax(logits.float(), -1)
    q_h = error @ model.W_out.float()
    q_a = q_h * (1.0 - cache["h_seq"].float().square())
    return q_h, q_a


@torch.no_grad()
def perturbed_token_losses(
    model: CharRNN,
    x: torch.Tensor,
    y: torch.Tensor,
    directions: torch.Tensor,
    sigma: float,
    spec: V59Spec,
) -> Tuple[torch.Tensor, torch.Tensor]:
    k, batch, steps, hidden = directions.shape
    noise = torch.cat((directions, -directions), 0)
    h = torch.zeros(2 * k, batch, hidden, device=x.device, dtype=model.W_ih.dtype)
    losses: List[torch.Tensor] = []
    for step in range(steps):
        a = model.W_ih[:, x[:, step]].T[None] + h @ model.W_hh.T + model.b_h
        h = torch.tanh(a + sigma * noise[:, :, step])
        logits = h @ model.W_out.T + model.b_out
        logp = torch.log_softmax(logits.float(), -1)
        target = y[:, step][None].expand(2 * k, -1)
        nll = -logp.gather(-1, target[..., None]).squeeze(-1)
        if spec.label_smoothing:
            nll = (1.0 - spec.label_smoothing) * nll + spec.label_smoothing * (-logp.mean(-1))
        losses.append(nll)
    stacked = torch.stack(losses, 2)
    return stacked[:k], stacked[k:]


@torch.no_grad()
def _decode_with_context_baseline(
    coefficient: torch.Tensor,
    directions: torch.Tensor,
    x: torch.Tensor,
    baseline_table: torch.Tensor,
    covariance_decoder: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode delayed activity credit with an exact projected add-back."""

    baseline = baseline_table[x]
    projected = torch.einsum("bth,kbth->kbt", baseline.to(directions.dtype), directions)
    centered = coefficient - projected
    delayed = baseline + covariance_decoder * torch.einsum(
        "kbt,kbth->bth", centered, directions
    )
    return delayed, baseline


@torch.no_grad()
def _update_context_baseline(
    state: ForwardCreditState, x: torch.Tensor, delayed: torch.Tensor, beta: float
) -> None:
    hidden = delayed.shape[-1]
    tokens = x.reshape(-1)
    values = delayed.reshape(-1, hidden).to(state.context_baseline.dtype)
    sums = torch.zeros_like(state.context_baseline)
    counts = torch.zeros_like(state.context_counts)
    sums.index_add_(0, tokens, values)
    counts.index_add_(0, tokens, torch.ones_like(tokens, dtype=counts.dtype))
    seen = counts > 0
    means = sums[seen] / counts[seen, None]
    state.context_baseline[seen] = beta * state.context_baseline[seen] + (1.0 - beta) * means
    state.context_counts.add_(counts)


@torch.no_grad()
def estimate_node_cv(
    model: CharRNN,
    state: ForwardCreditState,
    x: torch.Tensor,
    y: torch.Tensor,
    cache: Mapping[str, torch.Tensor],
    spec: V59Spec,
) -> Dict[str, Any]:
    batch, steps = x.shape
    hidden = model.cfg.hidden_dim
    if spec.pairs % hidden:
        raise ValueError("node_fd requires complete Hadamard cycles")
    directions = make_direction_cycles(
        hidden, spec.pairs, batch, steps, x.device, model.W_ih.dtype, state.gen, unit_norm=False
    )
    _, q_local = vanilla_local_credits(model, cache, y, spec)
    current_rms = float(cache["a_seq"].float().square().mean().sqrt())
    state.rms_a = current_rms if state.rms_a is None else spec.rms_beta * state.rms_a + (1.0 - spec.rms_beta) * current_rms
    sigma = max(spec.sigma_min, spec.sigma_rel * state.rms_a)
    signal_sum = torch.zeros_like(q_local)
    response_abs = 0.0
    count = 0
    loss_sum = 0.0
    baseline_snapshot = state.context_baseline.detach().clone()
    for start in range(0, spec.pairs, spec.pair_chunk):
        direction = directions[start : start + spec.pair_chunk]
        plus, minus = perturbed_token_losses(model, x, y, direction, sigma, spec)
        observed = minus - plus
        direct = 2.0 * sigma * torch.einsum("bth,kbth->kbt", q_local.to(direction.dtype), direction).float()
        residual = observed - direct
        coefficient = torch.flip(torch.cumsum(torch.flip(residual, (2,)), 2), (2,)) / (
            2.0 * sigma * steps
        )
        baseline = baseline_snapshot[x]
        projected = torch.einsum("bth,kbth->kbt", baseline.to(direction.dtype), direction)
        signal_sum.add_(torch.einsum("kbt,kbth->bth", coefficient - projected, direction))
        response_abs += float(coefficient.abs().sum())
        count += coefficient.numel()
        loss_sum += float(plus.sum() + minus.sum())
    delayed = baseline_snapshot[x] + signal_sum / spec.pairs
    g_a = q_local / steps + delayed
    _update_context_baseline(state, x, delayed, spec.baseline_beta)
    return {
        "g_a": g_a.to(model.W_ih.dtype),
        "sigma": sigma,
        "finite_difference_probes": float(2 * spec.pairs),
        "tangent_evaluations": 0.0,
        "jvp_evaluations": 0.0,
        "analytic_local_derivatives": 1.0,
        "backward_calls": 0.0,
        "response_abs_mean": response_abs / max(1, count),
        "loss_stream": loss_sum / max(1, 2 * spec.pairs * batch * steps),
        "tangent_rms": 0.0,
        "tangent_max_scale": 0.0,
        "tangent_nonfinite": 0.0,
    }


@torch.no_grad()
def estimate_tangent_cv(
    model: CharRNN,
    state: ForwardCreditState,
    x: torch.Tensor,
    y: torch.Tensor,
    cache: Mapping[str, torch.Tensor],
    spec: V59Spec,
) -> Dict[str, Any]:
    batch, steps = x.shape
    hidden = model.cfg.hidden_dim
    if spec.pairs % hidden:
        raise ValueError("tangent_cv requires complete Hadamard cycles")
    directions = make_direction_cycles(
        hidden, spec.pairs, batch, steps, x.device, model.W_ih.dtype, state.gen, unit_norm=True
    )
    q_h, q_local = vanilla_local_credits(model, cache, y, spec)
    baseline_snapshot = state.context_baseline.detach().clone()
    signal_sum = torch.zeros_like(q_local)
    tangent_sq_sum = 0.0
    tangent_count = 0
    max_scale = 0.0
    nonfinite = 0
    response_abs = 0.0
    response_count = 0
    for start in range(0, spec.pairs, spec.pair_chunk):
        direction = directions[start : start + spec.pair_chunk]
        k = direction.shape[0]
        tangent = torch.zeros(k, batch, hidden, device=x.device, dtype=torch.float32)
        token_response: List[torch.Tensor] = []
        for step in range(steps):
            tangent_a = tangent @ model.W_hh.float().T + direction[:, :, step].float()
            tangent_h = (1.0 - cache["h_seq"][:, step].float().square())[None] * tangent_a
            if spec.tangent_factorization:
                scale = tangent_h.norm(dim=-1, keepdim=True)
                unit = tangent_h / scale.clamp_min(torch.finfo(tangent_h.dtype).tiny)
                tangent = unit * scale
                max_scale = max(max_scale, float(scale.max()))
            else:
                tangent = tangent_h
                max_scale = max(max_scale, float(tangent.norm(dim=-1).max()))
            if not torch.isfinite(tangent).all():
                nonfinite += int((~torch.isfinite(tangent)).sum())
                raise FloatingPointError("nonfinite forward tangent")
            tangent_sq_sum += float(tangent.square().sum())
            tangent_count += tangent.numel()
            token_response.append(torch.einsum("bh,kbh->kb", q_h[:, step], tangent))
        response = torch.stack(token_response, 2)
        direct = torch.einsum("bth,kbth->kbt", q_local, direction.float())
        residual = response - direct
        coefficient = torch.flip(torch.cumsum(torch.flip(residual, (2,)), 2), (2,)) / steps
        baseline = baseline_snapshot[x]
        projected = torch.einsum("bth,kbth->kbt", baseline, direction.float())
        # Unit-norm directions have covariance I/H; restore it with H/K.
        signal_sum.add_(torch.einsum("kbt,kbth->bth", coefficient - projected, direction.float()))
        response_abs += float(coefficient.abs().sum())
        response_count += coefficient.numel()
    delayed = baseline_snapshot[x] + (hidden / spec.pairs) * signal_sum
    g_a = q_local / steps + delayed
    _update_context_baseline(state, x, delayed, spec.baseline_beta)
    return {
        "g_a": g_a.to(model.W_ih.dtype),
        "sigma": 0.0,
        "finite_difference_probes": 0.0,
        "tangent_evaluations": float(spec.pairs),
        "jvp_evaluations": float(spec.pairs * steps),
        "analytic_local_derivatives": 1.0,
        "backward_calls": 0.0,
        "response_abs_mean": response_abs / max(1, response_count),
        "loss_stream": float("nan"),
        "tangent_rms": math.sqrt(tangent_sq_sum / max(1, tangent_count)),
        "tangent_max_scale": max_scale,
        "tangent_nonfinite": float(nonfinite),
    }


@torch.no_grad()
def reconstruct_vanilla_signals(
    model: CharRNN,
    g_a: torch.Tensor,
    cache: Mapping[str, torch.Tensor],
    y: torch.Tensor,
    spec: V59Spec,
    current_damping: float,
) -> Dict[str, torch.Tensor]:
    batch, steps, hidden = g_a.shape
    W_in = torch.zeros_like(model.W_ih)
    W_in.index_add_(1, cache["x_idx"].reshape(-1), g_a.reshape(-1, hidden).T)
    signals = {
        "W_ih": W_in / batch,
        "W_hh": torch.einsum("bth,btj->hj", g_a, cache["h_prev"]) / batch,
        "b_h": g_a.sum(1).mean(0),
    }
    error = target_probs(y, model.cfg.vocab_size, spec.label_smoothing) - torch.softmax(cache["logits"].float(), -1)
    raw = torch.einsum("btv,bth->vh", error, cache["h_seq"]) / (batch * steps)
    h_flat = cache["h_seq"].reshape(batch * steps, hidden).float()
    if spec.head_precondition:
        covariance = h_flat.T @ h_flat / (batch * steps)
        covariance.add_(torch.eye(hidden, device=h_flat.device), alpha=current_damping)
        preconditioned = torch.linalg.solve(covariance, raw.float().T).T.to(raw.dtype)
        preconditioned.mul_(raw.square().mean().sqrt() / (preconditioned.square().mean().sqrt() + 1e-12))
        signals["W_out"] = preconditioned
    else:
        signals["W_out"] = raw
    signals["b_out"] = error.mean((0, 1)).to(model.b_out.dtype)
    return signals


@torch.no_grad()
def apply_moment_updates(
    model: nn.Module,
    slots: Mapping[str, MomentSlot],
    signals: Mapping[str, torch.Tensor],
    spec: V59Spec,
    scale: float,
) -> None:
    for name, signal in signals.items():
        parameter = dict(model.named_parameters())[name]
        lr = (spec.lr_head if name in {"W_out", "b_out", "M", "b_mix"} else spec.lr_hidden) * scale
        if spec.weight_decay:
            parameter.mul_(1.0 - lr * spec.weight_decay)
        parameter.add_(slots[name].delta(signal.to(parameter.dtype), lr, spec))


@torch.no_grad()
def forward_credit_train_step(
    model: CharRNN,
    state: ForwardCreditState,
    x: torch.Tensor,
    y: torch.Tensor,
    spec: V59Spec,
) -> Dict[str, float]:
    assert_forward_only(model)
    state.global_step += 1
    logits, cache = base_rollout_cache(model, x)
    estimate = (
        estimate_node_cv(model, state, x, y, cache, spec)
        if spec.credit_engine == "node_fd"
        else estimate_tangent_cv(model, state, x, y, cache, spec)
    )
    signals = reconstruct_vanilla_signals(model, estimate["g_a"], cache, y, spec, damping(state.progress, spec))
    apply_moment_updates(model, state.slots, signals, spec, lr_scale(state.progress, spec))
    assert_forward_only(model)
    hard = float(F.cross_entropy(logits.reshape(-1, model.cfg.vocab_size), y.reshape(-1)).item())
    return {
        "batch_hard_loss": hard,
        "train_objective_loss": float(sequence_loss_per_sample(logits, y, spec.label_smoothing).mean()),
        "context_baseline_rms": float(state.context_baseline.float().square().mean().sqrt()),
        **{key: float(value) for key, value in estimate.items() if key != "g_a"},
    }


@torch.no_grad()
def project_block_spectral(model: BlockRNN, cap: float = 1.0) -> Dict[str, float]:
    max_before = 0.0
    max_after = 0.0
    projected = 0
    for block in range(model.W_rec.shape[0]):
        norm = torch.linalg.svdvals(model.W_rec[block].float())[0]
        max_before = max(max_before, float(norm))
        if float(norm) > cap:
            model.W_rec[block].mul_(cap / norm.to(model.W_rec.dtype))
            projected += 1
        after = torch.linalg.svdvals(model.W_rec[block].float())[0]
        max_after = max(max_after, float(after))
    return {
        "block_spectral_before": max_before,
        "block_spectral_max": max_after,
        "block_projection_count": float(projected),
    }


@torch.no_grad()
def block_rtrl_signals(
    model: BlockRNN, x: torch.Tensor, y: torch.Tensor, spec: V59Spec, current_damping: float
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float], torch.Tensor]:
    """Exact negative-gradient signals with traces created fresh per batch."""

    batch, steps = x.shape
    groups, size = model.W_rec.shape[:2]
    vocab = model.cfg.vocab_size
    dtype, device = model.W_in.dtype, x.device
    hidden = torch.zeros(batch, groups, size, device=device, dtype=dtype)
    # E_0 is deliberately local: this tensor never enters optimizer state.
    p_in, p_rec, p_bias = size * vocab, size * size, size
    eligibility = torch.zeros(
        batch, groups, size, p_in + p_rec + p_bias, device=device, dtype=dtype
    )
    eye = torch.eye(size, device=device, dtype=dtype)
    signals = {name: torch.zeros_like(parameter) for name, parameter in model.named_parameters()}
    logits_values: List[torch.Tensor] = []
    covariance = torch.zeros(model.cfg.mixer_dim, model.cfg.mixer_dim, device=device, dtype=torch.float32)
    eligibility_sq = 0.0
    eligibility_count = 0
    eligibility_max = 0.0
    scale = 1.0 / (batch * steps)
    for step in range(steps):
        old = hidden
        token = x[:, step]
        input_term = model.W_in[:, token].T.reshape(batch, groups, size)
        a = input_term + torch.einsum("bgj,gij->bgi", old, model.W_rec) + model.b_h.view(groups, size)
        candidate = torch.tanh(a)
        derivative = 1.0 - candidate.square()
        alpha = model.alphas.view(1, groups, 1)
        hidden = (1.0 - alpha) * old + alpha * candidate
        jacobian = (
            (1.0 - alpha)[..., None] * eye.view(1, 1, size, size)
            + alpha[..., None] * derivative[..., None] * model.W_rec[None]
        )
        eligibility = torch.einsum("bgij,bgjp->bgip", jacobian, eligibility)
        local_factor = alpha * derivative
        for row in range(size):
            for sample in range(batch):
                eligibility[
                    sample, :, row, row * vocab + int(token[sample])
                ].add_(local_factor[sample, :, row])
            eligibility[:, :, row, p_in + row * size : p_in + (row + 1) * size].add_(
                local_factor[:, :, row, None] * old
            )
            eligibility[:, :, row, p_in + p_rec + row].add_(local_factor[:, :, row])
        eligibility_sq += float(eligibility.float().square().sum())
        eligibility_count += eligibility.numel()
        eligibility_max = max(eligibility_max, float(eligibility.float().abs().max()))
        h_flat = hidden.reshape(batch, -1)
        z = torch.tanh(h_flat @ model.M.T + model.b_mix)
        logits = z @ model.W_out.T + model.b_out
        logits_values.append(logits)
        target = target_probs(y[:, step], vocab, spec.label_smoothing)
        error = target - torch.softmax(logits.float(), -1)
        q_mix = (error @ model.W_out.float()) * (1.0 - z.float().square())
        q_hidden = (q_mix @ model.M.float()).reshape(batch, groups, size)
        signals["W_out"].add_(error.T.to(dtype) @ z, alpha=scale)
        signals["b_out"].add_(error.sum(0).to(dtype), alpha=scale)
        signals["M"].add_(q_mix.T.to(dtype) @ h_flat, alpha=scale)
        signals["b_mix"].add_(q_mix.sum(0).to(dtype), alpha=scale)
        combined = torch.einsum("bgi,bgip->gp", q_hidden.to(dtype), eligibility)
        signals["W_in"].add_(combined[:, :p_in].reshape(groups * size, vocab), alpha=scale)
        signals["W_rec"].add_(combined[:, p_in : p_in + p_rec].reshape(groups, size, size), alpha=scale)
        signals["b_h"].add_(combined[:, p_in + p_rec :].reshape(-1), alpha=scale)
        covariance.add_(z.float().T @ z.float(), alpha=1.0 / (batch * steps))
    raw_head = signals["W_out"]
    if spec.head_precondition:
        covariance.add_(torch.eye(covariance.shape[0], device=device), alpha=current_damping)
        preconditioned = torch.linalg.solve(covariance, raw_head.float().T).T.to(dtype)
        preconditioned.mul_(raw_head.square().mean().sqrt() / (preconditioned.square().mean().sqrt() + 1e-12))
        signals["W_out"] = preconditioned
    logits_seq = torch.stack(logits_values, 1)
    metrics = {
        "eligibility_rms": math.sqrt(eligibility_sq / max(1, eligibility_count)),
        "eligibility_max": eligibility_max,
        "finite_difference_probes": 0.0,
        "tangent_evaluations": 0.0,
        "jvp_evaluations": 0.0,
        "analytic_local_derivatives": float(steps),
        "backward_calls": 0.0,
        "trace_initial_norm": 0.0,
    }
    return signals, metrics, logits_seq


@torch.no_grad()
def block_rtrl_train_step(
    model: BlockRNN,
    state: BlockRTRLState,
    x: torch.Tensor,
    y: torch.Tensor,
    spec: V59Spec,
) -> Dict[str, float]:
    assert_forward_only(model)
    state.global_step += 1
    signals, metrics, logits = block_rtrl_signals(model, x, y, spec, damping(state.progress, spec))
    apply_moment_updates(model, state.slots, signals, spec, lr_scale(state.progress, spec))
    projection = project_block_spectral(model, spec.block_spectral_cap)
    assert_forward_only(model)
    return {
        "batch_hard_loss": float(F.cross_entropy(logits.reshape(-1, model.cfg.vocab_size), y.reshape(-1))),
        "train_objective_loss": float(sequence_loss_per_sample(logits, y, spec.label_smoothing).mean()),
        **metrics,
        **projection,
    }


@torch.no_grad()
def evaluate_model(
    model: nn.Module, data: torch.Tensor, run: RunConfig, seed: int
) -> Dict[str, float]:
    model.eval()
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(seed)
    total = 0.0
    count = 0
    for _ in range(run.eval_batches):
        x, y = make_batch(data, run.batch_size, run.seq_len, device, generator)
        logits = model(x)
        losses = sequence_loss_per_sample(logits, y, 0.0)
        total += float(losses.sum())
        count += losses.numel()
    loss = total / max(1, count)
    return {"loss": loss, "bpc": loss / math.log(2.0), "ppl": math.exp(min(20.0, loss))}


def fixed_eval_row(model: nn.Module, data: TextData, run: RunConfig) -> Dict[str, float]:
    train = evaluate_model(model, data.train_data, run, run.seed + 1200)
    val = evaluate_model(model, data.val_data, run, run.seed + 2200)
    return {
        "train_loss": train["loss"],
        "train_bpc": train["bpc"],
        "train_ppl": train["ppl"],
        "val_loss": val["loss"],
        "val_bpc": val["bpc"],
        "val_ppl": val["ppl"],
    }


def curriculum_length(run: RunConfig, spec: V59Spec, epoch: int) -> int:
    values = tuple(min(run.seq_len, int(value)) for value in spec.curriculum_seq_lens)
    if not values:
        return run.seq_len
    if len(values) == 1:
        return values[0]
    return values[0] if epoch <= spec.curriculum_switch_epoch else values[-1]


def _mean_metrics(rows: Sequence[Mapping[str, float]]) -> Dict[str, float]:
    output: Dict[str, float] = {}
    for key in sorted({key for row in rows for key in row}):
        values = np.asarray([float(row.get(key, float("nan"))) for row in rows], dtype=np.float64)
        output[key] = float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")
    return output


def _peak_memory_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device) / (1024**2))
    return float("nan")


def train_forward_credit(
    initial_state: Mapping[str, torch.Tensor],
    cfg: CharRNNConfig,
    data: TextData,
    run: RunConfig,
    spec: V59Spec,
    optimizer_state: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    set_seed(run.seed)
    device = torch.device(run.device)
    model = make_model(cfg, device, run.seed, False, initial_state=dict(initial_state))
    state = ForwardCreditState(model, spec, run.seed + 5900)
    if optimizer_state is not None:
        state.load_state_dict(optimizer_state)
    method = ENGINE_NAMES[spec.credit_engine]
    train_gen = torch.Generator().manual_seed(run.seed + 6100)
    initial_eval = fixed_eval_row(model, data, run)
    history: List[Dict[str, Any]] = [{"method": method, "optimizer": spec.credit_engine, "epoch": 0, **initial_eval, "elapsed_sec": 0.0}]
    best = {"epoch": 0, "val_loss": initial_eval["val_loss"], "val_bpc": initial_eval["val_bpc"], "state": clone_model_state(model)}
    t0 = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    above_initial = 0
    for epoch in range(1, run.epochs + 1):
        state.progress = (epoch - 1) / max(1, run.epochs - 1)
        seq_len = curriculum_length(run, spec, epoch)
        batch_rows = []
        for _ in range(run.steps_per_epoch):
            x, y = make_batch(data.train_data, run.batch_size, seq_len, device, train_gen)
            batch_rows.append(forward_credit_train_step(model, state, x, y, spec))
        row = {"method": method, "optimizer": spec.credit_engine, "epoch": epoch, "seq_len_train": seq_len, **_mean_metrics(batch_rows), **fixed_eval_row(model, data, run)}
        row["elapsed_sec"] = time.time() - t0
        history.append(row)
        if not all(math.isfinite(float(row[key])) for key in ("train_loss", "val_loss")):
            raise FloatingPointError(f"{method} produced nonfinite evaluation at epoch {epoch}")
        above_initial = above_initial + 1 if row["val_loss"] > initial_eval["val_loss"] else 0
        if above_initial >= 2:
            raise RuntimeError(f"{method} failed divergence guard for two consecutive epochs")
        if row["val_loss"] < best["val_loss"]:
            best.update(epoch=epoch, val_loss=row["val_loss"], val_bpc=row["val_bpc"], state=clone_model_state(model))
        print(f"[{method}] epoch={epoch:03d} seq={seq_len} val_bpc={row['val_bpc']:.4f} best={best['val_bpc']:.4f}@{best['epoch']}")
    best_model = make_model(cfg, device, run.seed, False, initial_state=best["state"])
    return {
        "method": method,
        "optimizer": spec.credit_engine,
        "history": history,
        "best": {key: value for key, value in best.items() if key != "state"},
        "elapsed_sec": time.time() - t0,
        "peak_memory_mb": _peak_memory_mb(device),
        "model": best_model,
        "final_model": model,
        "optimizer_state": state.state_dict(),
    }


def train_block_rtrl(
    initial_state: Mapping[str, torch.Tensor],
    cfg: BlockRNNConfig,
    data: TextData,
    run: RunConfig,
    spec: V59Spec,
    optimizer_state: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    set_seed(run.seed)
    device = torch.device(run.device)
    model = make_block_model(cfg, device, run.seed, False, initial_state)
    state = BlockRTRLState(model, spec)
    if optimizer_state is not None:
        state.load_state_dict(optimizer_state)
    method = ENGINE_NAMES["block_rtrl"]
    train_gen = torch.Generator().manual_seed(run.seed + 6100)
    initial_eval = fixed_eval_row(model, data, run)
    history: List[Dict[str, Any]] = [{"method": method, "optimizer": "block_rtrl", "epoch": 0, **initial_eval, "elapsed_sec": 0.0}]
    best = {"epoch": 0, "val_loss": initial_eval["val_loss"], "val_bpc": initial_eval["val_bpc"], "state": clone_model_state(model)}
    t0 = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    above_initial = 0
    for epoch in range(1, run.epochs + 1):
        state.progress = (epoch - 1) / max(1, run.epochs - 1)
        seq_len = curriculum_length(run, spec, epoch)
        rows = []
        for _ in range(run.steps_per_epoch):
            x, y = make_batch(data.train_data, run.batch_size, seq_len, device, train_gen)
            rows.append(block_rtrl_train_step(model, state, x, y, spec))
        row = {"method": method, "optimizer": "block_rtrl", "epoch": epoch, "seq_len_train": seq_len, **_mean_metrics(rows), **fixed_eval_row(model, data, run)}
        row["elapsed_sec"] = time.time() - t0
        history.append(row)
        if not math.isfinite(row["val_loss"]):
            raise FloatingPointError(f"BlockRTRL produced nonfinite validation at epoch {epoch}")
        above_initial = above_initial + 1 if row["val_loss"] > initial_eval["val_loss"] else 0
        if above_initial >= 2:
            raise RuntimeError("BlockRTRL failed divergence guard for two consecutive epochs")
        if row["val_loss"] < best["val_loss"]:
            best.update(epoch=epoch, val_loss=row["val_loss"], val_bpc=row["val_bpc"], state=clone_model_state(model))
        print(f"[{method}] epoch={epoch:03d} seq={seq_len} val_bpc={row['val_bpc']:.4f} best={best['val_bpc']:.4f}@{best['epoch']}")
    best_model = make_block_model(cfg, device, run.seed, False, best["state"])
    return {
        "method": method,
        "optimizer": "block_rtrl",
        "history": history,
        "best": {key: value for key, value in best.items() if key != "state"},
        "elapsed_sec": time.time() - t0,
        "peak_memory_mb": _peak_memory_mb(device),
        "model": best_model,
        "final_model": model,
        "optimizer_state": state.state_dict(),
    }


def train_adamw_control(
    initial_state: Mapping[str, torch.Tensor],
    cfg: CharRNNConfig | BlockRNNConfig,
    data: TextData,
    run: RunConfig,
    spec: V59Spec,
    *,
    block: bool,
    lr: float = 2e-3,
) -> Dict[str, Any]:
    set_seed(run.seed)
    device = torch.device(run.device)
    if block:
        model: nn.Module = make_block_model(cfg, device, run.seed, True, initial_state)  # type: ignore[arg-type]
        method = ENGINE_NAMES["block_adamw"]
    else:
        model = make_model(cfg, device, run.seed, True, initial_state=dict(initial_state))  # type: ignore[arg-type]
        method = ENGINE_NAMES["adamw"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=spec.weight_decay)
    train_gen = torch.Generator().manual_seed(run.seed + 6100)
    initial_eval = fixed_eval_row(model, data, run)
    history: List[Dict[str, Any]] = [{"method": method, "optimizer": "adamw_bptt", "epoch": 0, **initial_eval, "elapsed_sec": 0.0, "backward_calls": 0.0}]
    best = {"epoch": 0, "val_loss": initial_eval["val_loss"], "val_bpc": initial_eval["val_bpc"], "state": clone_model_state(model)}
    t0 = time.time()
    cumulative_backward = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, run.epochs + 1):
        progress = (epoch - 1) / max(1, run.epochs - 1)
        for group in optimizer.param_groups:
            group["lr"] = lr * lr_scale(progress, spec)
        seq_len = curriculum_length(run, spec, epoch)
        losses = []
        for _ in range(run.steps_per_epoch):
            x, y = make_batch(data.train_data, run.batch_size, seq_len, device, train_gen)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = sequence_loss_per_sample(logits, y, spec.label_smoothing).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
            cumulative_backward += 1
        row = {"method": method, "optimizer": "adamw_bptt", "epoch": epoch, "seq_len_train": seq_len, "train_objective_loss": float(np.mean(losses)), "backward_calls": float(cumulative_backward), "finite_difference_probes": 0.0, "tangent_evaluations": 0.0, "jvp_evaluations": 0.0, "analytic_local_derivatives": 0.0, **fixed_eval_row(model, data, run)}
        row["elapsed_sec"] = time.time() - t0
        history.append(row)
        if row["val_loss"] < best["val_loss"]:
            best.update(epoch=epoch, val_loss=row["val_loss"], val_bpc=row["val_bpc"], state=clone_model_state(model))
        print(f"[{method}] epoch={epoch:03d} seq={seq_len} val_bpc={row['val_bpc']:.4f} best={best['val_bpc']:.4f}@{best['epoch']}")
    if block:
        best_model = make_block_model(cfg, device, run.seed, False, best["state"])  # type: ignore[arg-type]
    else:
        best_model = make_model(cfg, device, run.seed, False, initial_state=best["state"])  # type: ignore[arg-type]
    return {
        "method": method,
        "optimizer": "adamw_bptt",
        "history": history,
        "best": {key: value for key, value in best.items() if key != "state"},
        "elapsed_sec": time.time() - t0,
        "peak_memory_mb": _peak_memory_mb(device),
        "model": best_model,
        "final_model": model,
    }


def run_benchmark(
    run: RunConfig,
    data: TextData,
    spec: V59Spec,
    methods: Sequence[str] = ("node_fd", "tangent_cv", "block_rtrl", "adamw", "block_adamw"),
) -> Dict[str, Dict[str, Any]]:
    device = torch.device(run.device)
    vanilla_cfg = CharRNNConfig(data.vocab_size, hidden_dim=64)
    block_cfg = BlockRNNConfig(data.vocab_size)
    vanilla_initial = clone_model_state(make_model(vanilla_cfg, device, run.seed, False))
    block_initial = clone_model_state(make_block_model(block_cfg, device, run.seed, False))
    results: Dict[str, Dict[str, Any]] = {}
    for method in methods:
        if method in {"node_fd", "tangent_cv"}:
            results[method] = train_forward_credit(vanilla_initial, vanilla_cfg, data, run, _copy_dataclass(spec, credit_engine=method))
        elif method == "block_rtrl":
            results[method] = train_block_rtrl(block_initial, block_cfg, data, run, _copy_dataclass(spec, credit_engine="block_rtrl"))
        elif method == "adamw":
            results[method] = train_adamw_control(vanilla_initial, vanilla_cfg, data, run, spec, block=False)
        elif method == "block_adamw":
            results[method] = train_adamw_control(block_initial, block_cfg, data, run, spec, block=True)
        else:
            raise ValueError(f"Unknown benchmark method {method!r}")
    return results


def summarize(result: Mapping[str, Any]) -> Dict[str, Any]:
    history = result["history"]
    best = result.get("best") or min(history, key=lambda row: row["val_loss"])
    final = history[-1]
    return {
        "method": result["method"],
        "optimizer": result.get("optimizer"),
        "best_epoch": int(best["epoch"]),
        "best_val_loss": float(best["val_loss"]),
        "best_val_bpc": float(best["val_bpc"]),
        "final_val_loss": float(final["val_loss"]),
        "final_val_bpc": float(final["val_bpc"]),
        "elapsed_sec": float(result.get("elapsed_sec", final.get("elapsed_sec", 0.0))),
        "peak_memory_mb": float(result.get("peak_memory_mb", float("nan"))),
    }


def _cosine_gain(actual: torch.Tensor, target: torch.Tensor) -> Tuple[float, float]:
    actual_flat, target_flat = actual.reshape(-1), target.reshape(-1)
    cosine = F.cosine_similarity(actual_flat, target_flat, dim=0)
    gain = (actual_flat @ target_flat) / (target_flat.square().sum() + 1e-30)
    return float(cosine), float(gain)


def gradient_alignment_report(device: str | torch.device = "cpu") -> List[Dict[str, Any]]:
    """Independent fp64 directional and exact-eligibility alignment report."""

    device = torch.device(device)
    rows: List[Dict[str, Any]] = []
    torch.manual_seed(5901)

    # Exact manual tangent directional responses against an autograd JVP oracle.
    vocab, hidden, batch, steps, pairs = 5, 8, 2, 6, 8
    cfg = CharRNNConfig(vocab, hidden_dim=hidden)
    model = make_model(cfg, device, 5901, False).double()
    x = torch.randint(0, vocab, (batch, steps), device=device)
    y = torch.randint(0, vocab, (batch, steps), device=device)
    generator = torch.Generator(device=device).manual_seed(5902)
    directions = make_direction_cycles(hidden, pairs, batch, steps, device, torch.float64, generator, unit_norm=True)
    logits, cache = base_rollout_cache(model, x)
    error = F.one_hot(y, vocab).to(torch.float64) - logits.softmax(-1)
    q_h = error @ model.W_out
    tangent = torch.zeros(pairs, batch, hidden, device=device, dtype=torch.float64)
    response = torch.zeros(pairs, batch, device=device, dtype=torch.float64)
    for step in range(steps):
        tangent_a = tangent @ model.W_hh.T + directions[:, :, step]
        tangent_h = (1.0 - cache["h_seq"][:, step].square())[None] * tangent_a
        scale = tangent_h.norm(dim=-1, keepdim=True)
        tangent = (tangent_h / scale.clamp_min(torch.finfo(torch.float64).tiny)) * scale
        response.add_(torch.einsum("bh,kbh->kb", q_h[:, step], tangent), alpha=1.0 / steps)
    noise = torch.zeros(batch, steps, hidden, device=device, dtype=torch.float64, requires_grad=True)
    h = torch.zeros(batch, hidden, device=device, dtype=torch.float64)
    losses = []
    for step in range(steps):
        a = model.W_ih[:, x[:, step]].T + h @ model.W_hh.T + model.b_h + noise[:, step]
        h = torch.tanh(a)
        losses.append(F.cross_entropy(h @ model.W_out.T + model.b_out, y[:, step], reduction="none"))
    per_sample = torch.stack(losses, 1).mean(1)
    gradient_noise = torch.autograd.grad(per_sample.sum(), noise)[0]
    reference_response = -torch.einsum("bth,kbth->kb", gradient_noise, directions)
    cosine, gain = _cosine_gain(response, reference_response)
    rows.append({"engine": "tangent_directional_fp64", "parameter": "loss_jvp", "cosine": cosine, "gain": gain})

    # Exact block RTRL signals against negative BPTT.
    block_cfg = BlockRNNConfig(vocab, hidden_dim=8, block_size=1, mixer_dim=4)
    grad_block = make_block_model(block_cfg, device, 5903, True, dtype=torch.float64)
    bx = torch.randint(0, vocab, (batch, steps), device=device)
    by = torch.randint(0, vocab, (batch, steps), device=device)
    block_loss = F.cross_entropy(grad_block(bx).reshape(-1, vocab), by.reshape(-1))
    block_loss.backward()
    targets = {name: -parameter.grad.detach().clone() for name, parameter in grad_block.named_parameters()}
    frozen = make_block_model(block_cfg, device, 5903, False, clone_model_state(grad_block), dtype=torch.float64)
    diagnostic_spec = V59Spec(
        credit_engine="block_rtrl", pairs=8, pair_chunk=8, label_smoothing=0.0, head_precondition=False
    )
    signals, _, _ = block_rtrl_signals(frozen, bx, by, diagnostic_spec, 1.0)
    for name, target in targets.items():
        cosine, gain = _cosine_gain(signals[name], target)
        rows.append({"engine": "block_rtrl_fp64", "parameter": name, "cosine": cosine, "gain": gain})
    return rows


def _node_alignment_means(device: torch.device) -> List[Dict[str, float]]:
    vocab, hidden, batch, steps = 5, 8, 4, 6
    cfg = CharRNNConfig(vocab, hidden_dim=hidden)
    base_model = make_model(cfg, device, 5910, False).double()
    x = torch.randint(0, vocab, (batch, steps), device=device)
    y = torch.randint(0, vocab, (batch, steps), device=device)
    noise = torch.zeros(batch, steps, hidden, device=device, dtype=torch.float64, requires_grad=True)
    h = torch.zeros(batch, hidden, device=device, dtype=torch.float64)
    losses = []
    for step in range(steps):
        a = base_model.W_ih[:, x[:, step]].T + h @ base_model.W_hh.T + base_model.b_h + noise[:, step]
        h = torch.tanh(a)
        losses.append(F.cross_entropy(h @ base_model.W_out.T + base_model.b_out, y[:, step], reduction="none"))
    exact = -torch.autograd.grad(torch.stack(losses, 1).mean(1).sum(), noise)[0]
    reports = []
    for pairs in (8, 16, 32):
        cosines = []
        for replicate in range(8):
            spec = V59Spec(
                credit_engine="node_fd", pairs=pairs, pair_chunk=pairs, sigma_rel=0.005,
                label_smoothing=0.0, head_precondition=False,
            )
            state = ForwardCreditState(base_model, spec, 5920 + replicate)
            _, cache = base_rollout_cache(base_model, x)
            estimate = estimate_node_cv(base_model, state, x, y, cache, spec)
            cosines.append(_cosine_gain(estimate["g_a"], exact)[0])
        mean = float(np.mean(cosines))
        sem = float(np.std(cosines, ddof=1) / math.sqrt(len(cosines)))
        reports.append({"pairs": float(pairs), "mean_cosine": mean, "sem": sem})
    return reports


def run_smoke_tests() -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    alignment = gradient_alignment_report(device)
    for row in alignment:
        if row["cosine"] < 0.99 or not 0.98 <= row["gain"] <= 1.02:
            raise AssertionError(f"v59 fp64 alignment failed: {row}")
    node_scaling = _node_alignment_means(device)
    if node_scaling[-1]["mean_cosine"] + node_scaling[-1]["sem"] < node_scaling[0]["mean_cosine"]:
        raise AssertionError(f"replicated Node-CV alignment did not improve with K: {node_scaling}")

    # One real forward-only update for each engine checks no-grad and caps.
    text = build_text_data("abc cab bca\n" * 128, train_frac=0.8)
    x, y = make_batch(text.train_data, 4, 6, device, torch.Generator().manual_seed(5930))
    vanilla_cfg = CharRNNConfig(text.vocab_size, hidden_dim=8)
    vanilla = make_model(vanilla_cfg, device, 5931, False)
    tangent_spec = V59Spec(
        credit_engine="tangent_cv", pairs=8, pair_chunk=8, lr_hidden=1e-3, lr_head=1e-3,
        label_smoothing=0.0, head_precondition=False,
    )
    forward_state = ForwardCreditState(vanilla, tangent_spec, 5932)
    forward_metrics = forward_credit_train_step(vanilla, forward_state, x, y, tangent_spec)
    saved_forward = forward_state.state_dict()
    loaded_forward = ForwardCreditState(vanilla, tangent_spec, 1)
    loaded_forward.load_state_dict(saved_forward)
    torch.testing.assert_close(loaded_forward.context_baseline, forward_state.context_baseline)
    if float(loaded_forward.context_baseline.abs().sum()) == 0.0:
        raise AssertionError("contextual baseline did not update")
    if loaded_forward.slots["W_ih"].t != forward_state.slots["W_ih"].t:
        raise AssertionError("moment timestep was not restored")
    assert_forward_only(vanilla)

    block_cfg = BlockRNNConfig(text.vocab_size)
    block_model = make_block_model(block_cfg, device, 5933, False)
    block_spec = V59Spec(
        credit_engine="block_rtrl", pairs=64, pair_chunk=64, lr_hidden=1e-3, lr_head=1e-3,
        label_smoothing=0.0, head_precondition=False,
    )
    block_state = BlockRTRLState(block_model, block_spec)
    block_metrics = block_rtrl_train_step(block_model, block_state, x, y, block_spec)
    if "eligibility" in block_state.state_dict():
        raise AssertionError("sequence eligibility leaked into persistent optimizer state")
    if block_metrics["block_spectral_max"] > 1.0001 or block_metrics["trace_initial_norm"] != 0.0:
        raise AssertionError(f"BlockRTRL invariant failed: {block_metrics}")
    assert_forward_only(block_model)
    return {
        "alignment": alignment,
        "node_cv_scaling": node_scaling,
        "forward_metrics": forward_metrics,
        "block_metrics": block_metrics,
    }


def save_benchmark_results(
    results: Mapping[str, Mapping[str, Any]],
    run: RunConfig,
    spec: V59Spec,
    data: TextData,
    base: Path,
) -> Path:
    results_dir = Path(run.results_dir)
    if not results_dir.is_absolute():
        results_dir = base / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = results_dir / f"alopex_v59_forward_credit_seed{run.seed}_{stamp}_{time.time_ns()}.json"
    checkpoint = path.with_suffix(".pt")
    torch.save(
        {
            key: {
                "best_model": clone_model_state(result["model"]),
                "final_model": clone_model_state(result["final_model"]),
                "optimizer_state": result.get("optimizer_state"),
                "method": result["method"],
            }
            for key, result in results.items()
        }
        | {"run_config": asdict(run), "optimizer_spec": asdict(spec)},
        checkpoint,
    )
    payload = {
        "timestamp": stamp,
        "run_config": asdict(run),
        "optimizer_spec": asdict(spec),
        "vocab_size": data.vocab_size,
        "checkpoint": checkpoint.name,
        "summaries": [summarize(result) for result in results.values()],
        "histories": {
            key: {name: value for name, value in result.items() if name not in {"model", "final_model", "optimizer_state"}}
            for key, result in results.items()
        },
    }
    path.write_text(json.dumps(json_ready(payload), indent=2), encoding="utf-8")
    return path


def screen_configurations(method: str, base_spec: V59Spec) -> List[Tuple[V59Spec, Optional[float]]]:
    lr_pairs = ((0.001, 0.002), (0.002, 0.004), (0.004, 0.008), (0.008, 0.012))
    decays = (1e-4, 1e-3, 1e-2)
    schedules = ("constant", "cosine")
    dampings = ((0.05, 0.5), (0.1, 1.0))
    configurations: List[Tuple[V59Spec, Optional[float]]] = []
    if method in {"node_fd", "tangent_cv"}:
        pair_values = (256, 512) if method == "node_fd" else (256, 512, 1024)
        for pairs in pair_values:
            for hidden_lr, head_lr in lr_pairs:
                for decay in decays:
                    for schedule in schedules:
                        for damp0, damp1 in dampings:
                            configurations.append((
                                _copy_dataclass(
                                    base_spec, credit_engine=method, pairs=pairs,
                                    pair_chunk=min(base_spec.pair_chunk, pairs), lr_hidden=hidden_lr,
                                    lr_head=head_lr, weight_decay=decay, lr_schedule=schedule,
                                    damping_initial=damp0, damping_final=damp1,
                                ),
                                None,
                            ))
    elif method == "block_rtrl":
        for hidden_lr, head_lr in lr_pairs:
            for decay in decays:
                for schedule in schedules:
                    for damp0, damp1 in dampings:
                        for beta1, beta2 in ((0.80, 0.995), (0.90, 0.999)):
                            configurations.append((
                                _copy_dataclass(
                                    base_spec, credit_engine="block_rtrl", lr_hidden=hidden_lr,
                                    lr_head=head_lr, weight_decay=decay, lr_schedule=schedule,
                                    damping_initial=damp0, damping_final=damp1,
                                    beta1=beta1, beta2=beta2,
                                ),
                                None,
                            ))
    elif method in {"adamw", "block_adamw"}:
        for adam_lr in (1e-3, 2e-3, 3e-3):
            for decay in decays:
                for schedule in schedules:
                    configurations.append((_copy_dataclass(base_spec, weight_decay=decay, lr_schedule=schedule), adam_lr))
    else:
        raise ValueError(method)
    return configurations


def run_screen(
    run: RunConfig,
    data: TextData,
    base_spec: V59Spec,
    methods: Sequence[str],
    limit: int = 0,
) -> List[Dict[str, Any]]:
    device = torch.device(run.device)
    vanilla_cfg = CharRNNConfig(data.vocab_size, hidden_dim=64)
    block_cfg = BlockRNNConfig(data.vocab_size)
    vanilla_initial = clone_model_state(make_model(vanilla_cfg, device, run.seed, False))
    block_initial = clone_model_state(make_block_model(block_cfg, device, run.seed, False))
    rows: List[Dict[str, Any]] = []
    for method in methods:
        configs = screen_configurations(method, base_spec)
        if limit > 0:
            configs = configs[:limit]
        for index, (spec, adam_lr) in enumerate(configs):
            print(f"SCREEN {method} {index + 1}/{len(configs)}")
            try:
                if method in {"node_fd", "tangent_cv"}:
                    result = train_forward_credit(vanilla_initial, vanilla_cfg, data, run, spec)
                elif method == "block_rtrl":
                    result = train_block_rtrl(block_initial, block_cfg, data, run, spec)
                elif method == "adamw":
                    result = train_adamw_control(vanilla_initial, vanilla_cfg, data, run, spec, block=False, lr=float(adam_lr))
                else:
                    result = train_adamw_control(block_initial, block_cfg, data, run, spec, block=True, lr=float(adam_lr))
                rows.append({"method_key": method, "status": "ok", "spec": asdict(spec), "adam_lr": adam_lr, **summarize(result)})
            except (FloatingPointError, RuntimeError) as exc:
                rows.append({"method_key": method, "status": "aborted", "reason": str(exc), "spec": asdict(spec), "adam_lr": adam_lr})
    return rows


def _parse_methods(value: str) -> Tuple[str, ...]:
    methods = tuple(item.strip() for item in value.split(",") if item.strip())
    unknown = set(methods) - set(ENGINE_NAMES)
    if unknown:
        raise ValueError(f"Unknown methods: {sorted(unknown)}")
    return methods


def main() -> None:
    parser = argparse.ArgumentParser(description="v59 forward-credit and block-eligibility char-RNN")
    parser.add_argument("--mode", choices=("smoke", "benchmark", "screen"), default="smoke")
    parser.add_argument("--methods", default="node_fd,tangent_cv,block_rtrl,adamw,block_adamw")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--steps-per-epoch", type=int, default=80)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=48)
    parser.add_argument("--pairs", type=int, default=512)
    parser.add_argument("--pair-chunk", type=int, default=128)
    parser.add_argument("--baseline-beta", type=float, default=0.99)
    parser.add_argument("--tangent-factorization", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lr-hidden", type=float, default=2e-3)
    parser.add_argument("--lr-head", type=float, default=4e-3)
    parser.add_argument("--beta1", type=float, default=0.80)
    parser.add_argument("--beta2", type=float, default=0.995)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--damping-initial", type=float, default=0.05)
    parser.add_argument("--damping-final", type=float, default=0.50)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--seed", type=int, default=1523)
    parser.add_argument("--screen-limit", type=int, default=0)
    parser.add_argument("--resume-checkpoint", type=str, default=None)
    parser.add_argument("--resume-method", choices=("node_fd", "tangent_cv", "block_rtrl"), default=None)
    args = parser.parse_args()
    if args.mode == "smoke":
        print(json.dumps(json_ready(run_smoke_tests()), indent=2))
        return
    base = Path(__file__).resolve().parent
    run = RunConfig(
        seed=args.seed,
        device="cuda" if torch.cuda.is_available() else "cpu",
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        eval_batches=args.eval_batches,
        sample_len=200,
    )
    spec = V59Spec(
        pairs=args.pairs,
        pair_chunk=args.pair_chunk,
        baseline_beta=args.baseline_beta,
        tangent_factorization=args.tangent_factorization,
        lr_hidden=args.lr_hidden,
        lr_head=args.lr_head,
        beta1=args.beta1,
        beta2=args.beta2,
        weight_decay=args.weight_decay,
        damping_initial=args.damping_initial,
        damping_final=args.damping_final,
        lr_schedule=args.lr_schedule,
    )
    data = load_tiny_shakespeare(run, base)
    methods = _parse_methods(args.methods)
    if args.mode == "screen":
        rows = run_screen(run, data, spec, methods, args.screen_limit)
        results_dir = base / run.results_dir
        results_dir.mkdir(parents=True, exist_ok=True)
        path = results_dir / f"alopex_v59_screen_seed{run.seed}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path.write_text(json.dumps(json_ready(rows), indent=2), encoding="utf-8")
        print(json.dumps({"screen_rows": len(rows), "result_path": str(path)}, indent=2))
    else:
        if args.resume_checkpoint:
            if args.resume_method is None or methods != (args.resume_method,):
                raise ValueError("resume requires --resume-method and a matching single --methods value")
            checkpoint = torch.load(args.resume_checkpoint, map_location="cpu", weights_only=False)
            entry = checkpoint[args.resume_method]
            if args.resume_method in {"node_fd", "tangent_cv"}:
                cfg = CharRNNConfig(data.vocab_size, hidden_dim=64)
                method_spec = _copy_dataclass(spec, credit_engine=args.resume_method)
                result = train_forward_credit(
                    entry["final_model"], cfg, data, run, method_spec, entry.get("optimizer_state")
                )
            else:
                cfg = BlockRNNConfig(data.vocab_size)
                method_spec = _copy_dataclass(spec, credit_engine="block_rtrl")
                result = train_block_rtrl(
                    entry["final_model"], cfg, data, run, method_spec, entry.get("optimizer_state")
                )
            results = {args.resume_method: result}
        else:
            results = run_benchmark(run, data, spec, methods)
        path = save_benchmark_results(results, run, spec, data, base)
        print(json.dumps({"summaries": [summarize(result) for result in results.values()], "result_path": str(path)}, indent=2))


if __name__ == "__main__":
    main()
