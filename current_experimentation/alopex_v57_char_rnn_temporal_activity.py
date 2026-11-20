from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from alopex_v53_char_rnn_v42_correlative import (
    AdamWSpec,
    CharRNN,
    CharRNNConfig,
    RunConfig,
    TextData,
    assert_alopex_gradient_free,
    build_text_data,
    clone_cpu_state_dict,
    evaluate_lm,
    generate_text,
    json_ready,
    load_tiny_shakespeare,
    make_batch,
    make_model,
    rademacher,
    sequence_loss_per_sample,
    set_seed,
)
from alopex_v55_char_rnn_fast_correlative import FastParamSlot, _amp_context
from alopex_v56_char_rnn_corrected_correlative import (
    CorrectedParamAlopexSpec,
    CorrectedParamAlopexState,
    _fixed_eval_row,
    _mean_metric,
    constrain_recurrent_with_state,
)


@dataclass(frozen=True)
class TemporalActivitySpec(CorrectedParamAlopexSpec):
    name: str = "ALOPEX-v57-temporal-activity-analytic-head"
    optimizer: str = "temporal_activity_correlative_forward_only"
    direction_mode: str = "hidden_hadamard_independent_time_signs"
    credit_mode: str = "loss_to_go"
    n_pairs_min: int = 64
    n_pairs_mid: int = 64
    n_pairs_max: int = 64
    pair_chunk: int = 64
    sigma_rel: float = 0.03
    sigma_rel_final: float = 0.03
    rms_beta: float = 0.98
    lr_hidden: float = 4.0e-3
    lr_head: float = 8.0e-3
    head_precond_damping: float = 0.5
    head_precond_rescale: bool = True
    hadamard_scramble: bool = True
    spectral_radius_target: float = 1.05
    recurrent_rms_max: float = 0.25
    schedule_horizon_epochs: int = 6
    lr_final_frac: float = 0.5
    curriculum_seq_lens: str = "24,48"


class TemporalActivityState(CorrectedParamAlopexState):
    def __init__(self, model: CharRNN, spec: TemporalActivitySpec, seed: int):
        super().__init__(model, spec, seed)
        self.rms_a: Optional[float] = None

    def schedules(self) -> Tuple[float, float]:
        clipped = min(max(self.progress, 0.0), 1.0)
        cosw = 0.5 * (1.0 + math.cos(math.pi * clipped))
        sigma_rel = self.spec.sigma_rel_final + (self.spec.sigma_rel - self.spec.sigma_rel_final) * cosw
        lr_scale = self.spec.lr_final_frac + (1.0 - self.spec.lr_final_frac) * cosw
        return sigma_rel, lr_scale

    def update_rms_a(self, a: torch.Tensor) -> float:
        current = float(a.float().square().mean().sqrt().item())
        if self.rms_a is None:
            self.rms_a = current
        else:
            self.rms_a = self.spec.rms_beta * self.rms_a + (1.0 - self.spec.rms_beta) * current
        return self.rms_a


@torch.no_grad()
def target_probs(y: torch.Tensor, vocab: int, smoothing: float) -> torch.Tensor:
    one_hot = F.one_hot(y, vocab).float()
    return one_hot * (1.0 - smoothing) + smoothing / vocab


@torch.no_grad()
def base_rollout_cache(model: CharRNN, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Exact cached base rollout using token gathers instead of one-hot GEMMs."""

    batch, steps = x.shape
    h = torch.zeros(batch, model.cfg.hidden_dim, device=x.device, dtype=model.W_ih.dtype)
    h_prev_values: List[torch.Tensor] = []
    a_values: List[torch.Tensor] = []
    h_values: List[torch.Tensor] = []
    logits_values: List[torch.Tensor] = []
    for t in range(steps):
        h_prev_values.append(h)
        a = model.W_ih[:, x[:, t]].T + h @ model.W_hh.T + model.b_h
        h = torch.tanh(a)
        logits = h @ model.W_out.T + model.b_out
        a_values.append(a)
        h_values.append(h)
        logits_values.append(logits)
    logits_seq = torch.stack(logits_values, dim=1)
    return logits_seq, {
        "x_idx": x,
        "h_prev": torch.stack(h_prev_values, dim=1),
        "a_seq": torch.stack(a_values, dim=1),
        "h_seq": torch.stack(h_values, dim=1),
        "logits": logits_seq,
    }


@torch.no_grad()
def make_temporal_directions(
    model: CharRNN,
    state: TemporalActivityState,
    spec: TemporalActivitySpec,
    batch: int,
    steps: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], float]:
    hidden = model.cfg.hidden_dim
    k = max(1, int(spec.n_pairs_max))
    row_parts: List[torch.Tensor] = []
    remaining = k
    while remaining > 0:
        permutation = torch.randperm(hidden, device=state.device, generator=state.gen)
        take = min(hidden, remaining)
        row_parts.append(permutation[:take])
        remaining -= take
    rows = torch.cat(row_parts)
    base = state.hadamard[rows].to(dtype=model.W_ih.dtype)
    if spec.hadamard_scramble:
        perm = torch.randperm(hidden, device=state.device, generator=state.gen)
        base = base[:, perm]
    if spec.credit_mode == "sampled_timestep":
        sampled_times = torch.randint(0, steps, (batch,), device=state.device, generator=state.gen)
        signs = rademacher((k, batch, 1), state.device, model.W_ih.dtype, state.gen)
        active = base[:, None, :] * signs
        directions = torch.zeros(k, batch, steps, hidden, device=state.device, dtype=model.W_ih.dtype)
        batch_indices = torch.arange(batch, device=state.device)
        directions[:, batch_indices, sampled_times, :] = active
        return directions, sampled_times, float(steps)
    signs = rademacher((k, batch, steps, 1), state.device, model.W_ih.dtype, state.gen)
    return base[:, None, None, :] * signs, None, 1.0


@torch.no_grad()
def fused_activity_token_losses(
    model: CharRNN,
    x: torch.Tensor,
    y: torch.Tensor,
    directions: torch.Tensor,
    sigma: float,
    spec: TemporalActivitySpec,
) -> Tuple[torch.Tensor, torch.Tensor]:
    k, batch, steps, hidden = directions.shape
    candidates = 2 * k
    noise = torch.cat([directions, -directions], dim=0)
    token_losses: List[torch.Tensor] = []

    with _amp_context(x.device, spec):
        h = torch.zeros(candidates, batch, hidden, device=x.device, dtype=model.W_ih.dtype)
        for t in range(steps):
            input_term = model.W_ih[:, x[:, t]].T
            a = input_term[None, :, :] + torch.matmul(h, model.W_hh.T) + model.b_h
            h = torch.tanh(a + sigma * noise[:, :, t, :])
            logits = torch.matmul(h, model.W_out.T) + model.b_out
            logp = torch.log_softmax(logits.float(), dim=-1)
            target = y[:, t][None, :].expand(candidates, -1)
            nll = -logp.gather(dim=-1, index=target.unsqueeze(-1)).squeeze(-1)
            if spec.label_smoothing > 0.0:
                smooth = -logp.mean(dim=-1)
                nll = (1.0 - spec.label_smoothing) * nll + spec.label_smoothing * smooth
            token_losses.append(nll)

    losses = torch.stack(token_losses, dim=2)
    return losses[:k], losses[k:]


def _coefficient_metrics(coeff: torch.Tensor) -> Dict[str, float]:
    flat = coeff.detach().float().reshape(-1)
    std = flat.std(unbiased=False)
    return {
        "activity_coeff_abs_mean": float(flat.abs().mean().item()),
        "activity_coeff_abs_to_std": float((flat.abs().mean() / (std + 1e-12)).item()),
        "activity_coeff_zero_fraction": float((flat == 0).float().mean().item()),
    }


@torch.no_grad()
def estimate_temporal_activity_signal(
    model: CharRNN,
    state: TemporalActivityState,
    x: torch.Tensor,
    y: torch.Tensor,
    spec: TemporalActivitySpec,
    sigma: float,
    compute_metrics: bool = True,
) -> Dict[str, Any]:
    batch, steps = x.shape
    directions, sampled_times, normalization_multiplier = make_temporal_directions(
        model, state, spec, batch, steps
    )
    k_total = int(directions.shape[0])
    pair_chunk = max(1, min(int(spec.pair_chunk), k_total))
    g_a = torch.zeros(batch, steps, model.cfg.hidden_dim, device=x.device, dtype=model.W_ih.dtype)
    coeff_parts: List[torch.Tensor] = []
    loss_sum = 0.0
    loss_count = 0

    for start in range(0, k_total, pair_chunk):
        direction = directions[start : start + pair_chunk]
        plus, minus = fused_activity_token_losses(model, x, y, direction, sigma, spec)
        token_difference = minus - plus
        if spec.credit_mode in {"loss_to_go", "sampled_timestep"}:
            coeff = torch.flip(
                torch.cumsum(torch.flip(token_difference, dims=(2,)), dim=2),
                dims=(2,),
            ) / (2.0 * sigma * max(1, steps))
        elif spec.credit_mode == "sequence":
            sequence_coeff = token_difference.mean(dim=2) / (2.0 * sigma)
            coeff = sequence_coeff[:, :, None].expand(-1, -1, steps)
        else:
            raise ValueError(f"Unknown credit_mode: {spec.credit_mode}")
        g_a.add_(torch.einsum("kbt,kbth->bth", coeff, direction))
        if compute_metrics:
            if sampled_times is None:
                coeff_parts.append(coeff.detach())
            else:
                batch_indices = torch.arange(batch, device=x.device)
                coeff_parts.append(coeff[:, batch_indices, sampled_times].detach())
            loss_sum += float(plus.sum().item() + minus.sum().item())
            loss_count += int(plus.numel() + minus.numel())

    g_a.div_(max(1, k_total))
    # Sampled-time designs activate only a fraction of all K probes at each
    # timestep. This restores the correct per-timestep normalization.
    g_a.mul_(normalization_multiplier)
    metrics = {
        "activity_coeff_abs_mean": float("nan"),
        "activity_coeff_abs_to_std": float("nan"),
        "activity_coeff_zero_fraction": float("nan"),
    }
    if compute_metrics:
        coeff_all = torch.cat([part.reshape(-1) for part in coeff_parts])
        metrics = _coefficient_metrics(coeff_all)
    return {
        "g_a": g_a,
        "effective_k": float(k_total),
        "sampled_timestep_mode": float(sampled_times is not None),
        "loss_stream": loss_sum / max(1, loss_count) if compute_metrics else float("nan"),
        **metrics,
    }


@torch.no_grad()
def reconstruct_hidden_signals(
    g_a: torch.Tensor,
    cache: Dict[str, torch.Tensor],
    vocab_size: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    batch = max(1, int(g_a.shape[0]))
    # Per-sample sequence loss already averages over T.  Dividing by B*T here
    # would introduce the extra 1/T bug present in v53.
    if "x_idx" in cache:
        if vocab_size is None:
            raise ValueError("vocab_size is required for index-based input reconstruction")
        input_signal = torch.zeros(g_a.shape[-1], vocab_size, device=g_a.device, dtype=g_a.dtype)
        input_signal.index_add_(1, cache["x_idx"].reshape(-1), g_a.reshape(-1, g_a.shape[-1]).T)
    else:
        input_signal = torch.einsum("bth,btv->hv", g_a, cache["x_onehot"])
    return {
        "W_ih": input_signal / batch,
        "W_hh": torch.einsum("bth,btj->hj", g_a, cache["h_prev"]) / batch,
        "b_h": g_a.sum(dim=1).mean(dim=0),
    }


@torch.no_grad()
def analytic_head_signals(
    model: CharRNN,
    cache: Dict[str, torch.Tensor],
    y: torch.Tensor,
    spec: TemporalActivitySpec,
) -> Dict[str, torch.Tensor]:
    h = cache["h_seq"]
    logits = cache["logits"]
    batch, steps, _ = h.shape
    target = target_probs(y, model.cfg.vocab_size, spec.label_smoothing)
    error = target - torch.softmax(logits.float(), dim=-1)
    raw = torch.einsum("btv,bth->vh", error, h) / max(1, batch * steps)

    if spec.head_precond_damping > 0.0:
        h_flat = h.reshape(batch * steps, -1).float()
        covariance = (h_flat.T @ h_flat) / max(1, batch * steps)
        covariance.add_(
            torch.eye(covariance.shape[0], device=covariance.device, dtype=covariance.dtype),
            alpha=spec.head_precond_damping,
        )
        preconditioned = torch.linalg.solve(covariance, raw.float().T).T.to(raw.dtype)
        if spec.head_precond_rescale:
            preconditioned.mul_(raw.square().mean().sqrt() / (preconditioned.square().mean().sqrt() + 1e-12))
        weight_signal = preconditioned
    else:
        weight_signal = raw
    return {
        "W_out": weight_signal,
        "W_out_raw": raw,
        "b_out": error.mean(dim=(0, 1)).to(model.b_out.dtype),
    }


@torch.no_grad()
def slot_delta(
    slot: FastParamSlot,
    signal: torch.Tensor,
    lr: float,
    spec: TemporalActivitySpec,
) -> torch.Tensor:
    rms = signal.float().square().mean().sqrt()
    clip_scale = torch.clamp(spec.max_signal_rms / (rms + 1e-12), max=1.0)
    signal = signal * torch.where(torch.isfinite(clip_scale), clip_scale, torch.ones_like(clip_scale))
    slot.t += 1
    slot.m.mul_(spec.beta1).add_(signal, alpha=1.0 - spec.beta1)
    slot.v.mul_(spec.beta2).addcmul_(signal, signal, value=1.0 - spec.beta2)
    mhat = slot.m / (1.0 - spec.beta1**slot.t)
    vhat = slot.v / (1.0 - spec.beta2**slot.t)
    return lr * mhat / (vhat.sqrt() + spec.adam_eps)


@torch.no_grad()
def recurrent_tangent_delta(
    model: CharRNN,
    state: TemporalActivityState,
    delta: torch.Tensor,
    spec: TemporalActivitySpec,
    compute_metrics: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    weight = model.W_hh
    u = state.spectral_u
    for _ in range(max(1, spec.spectral_power_iters)):
        v = weight.T @ u
        v.div_(v.norm() + 1e-12)
        u = weight @ v
        u.div_(u.norm() + 1e-12)
    sigma = torch.dot(u, weight @ v).abs()
    radial = torch.dot(u, delta @ v)
    original_norm = delta.norm()
    # Remove only the first-order amount that would cross the boundary.  This
    # preserves available inward/outward room and also corrects small existing
    # overshoots instead of deleting the whole outward component.
    predicted_excess = torch.clamp(sigma + radial - spec.spectral_radius_target, min=0.0)
    removed = predicted_excess * u[:, None] * v[None, :]
    delta = delta - removed
    state.spectral_u = u.detach()
    if not compute_metrics:
        return delta, {
            "preupdate_spectral_est": float("nan"),
            "boundary_active": float("nan"),
            "outward_radial_update": float("nan"),
            "predicted_spectral_excess": float("nan"),
            "removed_delta_fraction": float("nan"),
        }
    return delta, {
        "preupdate_spectral_est": float(sigma.item()),
        "boundary_active": float(predicted_excess.item() > 0.0),
        "outward_radial_update": float(max(0.0, radial.item())),
        "predicted_spectral_excess": float(predicted_excess.item()),
        "removed_delta_fraction": float(removed.norm().item() / (original_norm.item() + 1e-12)),
    }


@torch.no_grad()
def temporal_activity_train_step(
    model: CharRNN,
    state: TemporalActivityState,
    x: torch.Tensor,
    y: torch.Tensor,
    spec: TemporalActivitySpec,
) -> Dict[str, float]:
    model.eval()
    assert_alopex_gradient_free(model)
    state.global_step += 1
    compute_metrics = state.global_step % max(1, spec.metric_every) == 0
    sigma_rel, lr_scale = state.schedules()
    logits, cache = base_rollout_cache(model, x)
    hard_loss = float("nan")
    objective_loss = float("nan")
    if compute_metrics:
        hard_loss = float(sequence_loss_per_sample(logits, y, 0.0).mean().item())
        objective_loss = float(sequence_loss_per_sample(logits, y, spec.label_smoothing).mean().item())
    sigma = max(spec.sigma_min, sigma_rel * state.update_rms_a(cache["a_seq"]))

    activity = estimate_temporal_activity_signal(model, state, x, y, spec, sigma, compute_metrics=compute_metrics)
    hidden_signals = reconstruct_hidden_signals(activity["g_a"], cache, model.cfg.vocab_size)
    head_signals = analytic_head_signals(model, cache, y, spec)
    signals = {**hidden_signals, "W_out": head_signals["W_out"], "b_out": head_signals["b_out"]}

    lr_hidden = spec.lr_hidden * lr_scale
    lr_head = spec.lr_head * lr_scale
    deltas = {
        name: slot_delta(state.slots[name], signal, lr_head if name in {"W_out", "b_out"} else lr_hidden, spec)
        for name, signal in signals.items()
    }
    deltas["W_hh"], tangent_metrics = recurrent_tangent_delta(
        model, state, deltas["W_hh"], spec, compute_metrics=compute_metrics
    )
    for name, delta in deltas.items():
        getattr(model, name).add_(delta)
    projection = constrain_recurrent_with_state(model, state, spec)
    fallback_scale = float(projection["recurrent_projection_scale"])
    assert_alopex_gradient_free(model)

    hidden_rms = float("nan")
    tanh_derivative_rms = float("nan")
    signal_metrics = {f"signal_rms_{name}": float("nan") for name in signals}
    if compute_metrics:
        hidden_rms = float(cache["h_seq"].float().square().mean().sqrt().item())
        tanh_derivative_rms = float((1.0 - cache["h_seq"].float().square()).square().mean().sqrt().item())
        signal_metrics = {
            f"signal_rms_{name}": float(signal.float().square().mean().sqrt().item())
            for name, signal in signals.items()
        }
    return {
        "batch_hard_loss": hard_loss,
        "train_objective_loss": objective_loss,
        "loss_stream": float(activity["loss_stream"]),
        "sigma_activity": float(sigma),
        "lr_scale_t": float(lr_scale),
        "effective_k": float(activity["effective_k"]),
        "logical_forward_evals": float(2 * int(activity["effective_k"]) + 1),
        "physical_rollout_calls": 2.0,
        "backward_calls": 0.0,
        "analytic_derivative_used": 1.0,
        "activity_coeff_abs_mean": float(activity["activity_coeff_abs_mean"]),
        "activity_coeff_abs_to_std": float(activity["activity_coeff_abs_to_std"]),
        "activity_coeff_zero_fraction": float(activity["activity_coeff_zero_fraction"]),
        "hidden_rms": hidden_rms,
        "tanh_derivative_rms": tanh_derivative_rms,
        **signal_metrics,
        **tangent_metrics,
        **projection,
        "fallback_clipped": float(fallback_scale < 1.0),
        "fallback_log_projection_scale": float(math.log(max(fallback_scale, 1e-30))),
    }


def summarize(result: Dict[str, Any]) -> Dict[str, Any]:
    final = result["history"][-1]
    best = result["best"]
    return {
        "method": result["method"],
        "optimizer": result["optimizer"],
        "best_epoch": int(best["epoch"]),
        "best_val_loss": float(best["val_loss"]),
        "best_val_bpc": float(best["val_bpc"]),
        "final_train_loss": float(final["train_loss"]),
        "final_val_loss": float(final["val_loss"]),
        "final_val_bpc": float(final["val_bpc"]),
        "elapsed_sec": float(result["elapsed_sec"]),
    }


def curriculum_seq_len(run: RunConfig, spec: TemporalActivitySpec, epoch: int) -> int:
    values = [min(run.seq_len, int(value)) for value in spec.curriculum_seq_lens.split(",") if value.strip()]
    if not values:
        return run.seq_len
    return values[min(len(values) - 1, int((epoch - 1) * len(values) / run.epochs))]


def train_temporal_activity(
    initial_state: Dict[str, torch.Tensor],
    model_cfg: CharRNNConfig,
    data: TextData,
    run: RunConfig,
    spec: TemporalActivitySpec,
) -> Dict[str, Any]:
    set_seed(run.seed)
    device = torch.device(run.device)
    model = make_model(model_cfg, device, run.seed, requires_grad=False, initial_state=initial_state)
    state = TemporalActivityState(model, spec, run.seed)
    train_gen = torch.Generator().manual_seed(run.seed + 6100)
    initial_eval = _fixed_eval_row(model, data, run)
    history: List[Dict[str, Any]] = [{
        "method": spec.name,
        "optimizer": spec.optimizer,
        "epoch": 0,
        **initial_eval,
        "elapsed_sec": 0.0,
        "initial_row": True,
    }]
    best = {"epoch": 0, "val_loss": initial_eval["val_loss"], "val_bpc": initial_eval["val_bpc"], "state_dict": clone_cpu_state_dict(model)}
    cumulative_forwards = 0.0
    cumulative_tokens = 0.0
    t0 = time.time()

    for epoch in range(1, run.epochs + 1):
        epoch_t0 = time.time()
        state.progress = min(1.0, (epoch - 1) / max(1, spec.schedule_horizon_epochs - 1))
        seq_len = curriculum_seq_len(run, spec, epoch)
        batches = []
        for _ in range(run.steps_per_epoch):
            x, y = make_batch(data.train_data, run.batch_size, seq_len, device, train_gen)
            batches.append(temporal_activity_train_step(model, state, x, y, spec))
        row: Dict[str, Any] = {"method": spec.name, "optimizer": spec.optimizer, "epoch": epoch, "seq_len_train": seq_len}
        for key in sorted({key for batch in batches for key in batch}):
            row[key] = _mean_metric(batches, key)
        row.update(_fixed_eval_row(model, data, run))
        if row["val_loss"] < best["val_loss"]:
            best.update({"epoch": epoch, "val_loss": row["val_loss"], "val_bpc": row["val_bpc"], "state_dict": clone_cpu_state_dict(model)})
        epoch_forwards = run.steps_per_epoch * row["logical_forward_evals"]
        epoch_tokens = epoch_forwards * run.batch_size * seq_len
        cumulative_forwards += epoch_forwards
        cumulative_tokens += epoch_tokens
        row["logical_forward_evals_epoch"] = epoch_forwards
        row["logical_forward_evals_cumulative"] = cumulative_forwards
        row["logical_candidate_tokens_epoch"] = epoch_tokens
        row["logical_candidate_tokens_cumulative"] = cumulative_tokens
        row["epoch_runtime_sec"] = time.time() - epoch_t0
        row["elapsed_sec"] = time.time() - t0
        history.append(row)
        print(
            f"[{spec.name}] epoch={epoch:03d} seq={seq_len} val_bpc={row['val_bpc']:.3f} "
            f"best={best['val_bpc']:.3f}@{best['epoch']} K={row['effective_k']:.0f}"
        )

    best_model = make_model(model_cfg, device, run.seed, requires_grad=False, initial_state=best["state_dict"])
    return {
        "method": spec.name,
        "optimizer": spec.optimizer,
        "history": history,
        "best": {key: value for key, value in best.items() if key != "state_dict"},
        "elapsed_sec": time.time() - t0,
        "sample": generate_text(best_model, data.stoi, data.itos, "\n", run.sample_len),
        "model": best_model,
        "final_model": model,
    }


def train_matched_adamw(
    initial_state: Dict[str, torch.Tensor],
    model_cfg: CharRNNConfig,
    data: TextData,
    run: RunConfig,
    activity_spec: TemporalActivitySpec,
    adam_spec: AdamWSpec,
) -> Dict[str, Any]:
    """AdamW control with identical batches, curriculum, objective and eval windows."""

    set_seed(run.seed)
    device = torch.device(run.device)
    model = make_model(model_cfg, device, run.seed, requires_grad=True, initial_state=initial_state)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=adam_spec.lr,
        betas=adam_spec.betas,
        eps=adam_spec.eps,
        weight_decay=adam_spec.weight_decay,
    )
    train_gen = torch.Generator().manual_seed(run.seed + 6100)
    initial_eval = _fixed_eval_row(model, data, run)
    method = "ADAMW-BPTT-matched-v57"
    history: List[Dict[str, Any]] = [{
        "method": method,
        "optimizer": "adamw_bptt_matched",
        "epoch": 0,
        **initial_eval,
        "elapsed_sec": 0.0,
        "initial_row": True,
    }]
    best = {"epoch": 0, "val_loss": initial_eval["val_loss"], "val_bpc": initial_eval["val_bpc"], "state_dict": clone_cpu_state_dict(model)}
    t0 = time.time()
    for epoch in range(1, run.epochs + 1):
        epoch_t0 = time.time()
        seq_len = curriculum_seq_len(run, activity_spec, epoch)
        losses = []
        model.train()
        for _ in range(run.steps_per_epoch):
            x, y = make_batch(data.train_data, run.batch_size, seq_len, device, train_gen)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = sequence_loss_per_sample(logits, y, activity_spec.label_smoothing).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), adam_spec.grad_clip)
            optimizer.step()
            losses.append(float(loss.item()))
        row: Dict[str, Any] = {
            "method": method,
            "optimizer": "adamw_bptt_matched",
            "epoch": epoch,
            "seq_len_train": seq_len,
            "train_objective_loss": float(np.mean(losses)),
            "physical_rollout_calls_epoch": float(run.steps_per_epoch),
            "backward_calls_epoch": float(run.steps_per_epoch),
            **_fixed_eval_row(model, data, run),
        }
        if row["val_loss"] < best["val_loss"]:
            best.update({"epoch": epoch, "val_loss": row["val_loss"], "val_bpc": row["val_bpc"], "state_dict": clone_cpu_state_dict(model)})
        row["epoch_runtime_sec"] = time.time() - epoch_t0
        row["elapsed_sec"] = time.time() - t0
        history.append(row)
        print(f"[{method}] epoch={epoch:03d} seq={seq_len} val_bpc={row['val_bpc']:.3f} best={best['val_bpc']:.3f}@{best['epoch']}")
    best_model = make_model(model_cfg, device, run.seed, requires_grad=False, initial_state=best["state_dict"])
    return {
        "method": method,
        "optimizer": "adamw_bptt_matched",
        "history": history,
        "best": {key: value for key, value in best.items() if key != "state_dict"},
        "elapsed_sec": time.time() - t0,
        "sample": generate_text(best_model, data.stoi, data.itos, "\n", run.sample_len),
        "model": best_model,
        "final_model": model,
    }


def save_result(
    result: Dict[str, Any],
    run: RunConfig,
    model_cfg: CharRNNConfig,
    spec: TemporalActivitySpec,
    data: TextData,
    base: Path,
) -> Path:
    results_dir = Path(run.results_dir)
    if not results_dir.is_absolute():
        results_dir = base / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    nonce = time.time_ns()
    path = results_dir / f"alopex_v57_char_rnn_temporal_activity_seed{run.seed}_{timestamp}_{nonce}.json"
    checkpoint_path = path.with_suffix(".pt")
    torch.save(
        {
            "best_model": clone_cpu_state_dict(result["model"]),
            "final_model": clone_cpu_state_dict(result["final_model"]),
            "run_config": asdict(run),
            "model_config": asdict(model_cfg),
            "optimizer_spec": asdict(spec),
        },
        checkpoint_path,
    )
    stripped = {key: value for key, value in result.items() if key not in {"model", "final_model"}}
    payload = {
        "timestamp": timestamp,
        "run_config": asdict(run),
        "model_config": asdict(model_cfg),
        "optimizer_spec": asdict(spec),
        "vocab_size": data.vocab_size,
        "checkpoint": checkpoint_path.name,
        "summary_rows": [summarize(result)],
        "histories": [stripped],
    }
    path.write_text(json.dumps(json_ready(payload), indent=2), encoding="utf-8")
    return path


def save_adam_result(
    result: Dict[str, Any],
    run: RunConfig,
    model_cfg: CharRNNConfig,
    activity_spec: TemporalActivitySpec,
    adam_spec: AdamWSpec,
    data: TextData,
    base: Path,
) -> Path:
    results_dir = Path(run.results_dir)
    if not results_dir.is_absolute():
        results_dir = base / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    nonce = time.time_ns()
    path = results_dir / f"alopex_v57_matched_adamw_seed{run.seed}_{timestamp}_{nonce}.json"
    checkpoint_path = path.with_suffix(".pt")
    torch.save(
        {
            "best_model": clone_cpu_state_dict(result["model"]),
            "final_model": clone_cpu_state_dict(result["final_model"]),
            "run_config": asdict(run),
            "model_config": asdict(model_cfg),
            "optimizer_spec": asdict(adam_spec),
        },
        checkpoint_path,
    )
    stripped = {key: value for key, value in result.items() if key not in {"model", "final_model"}}
    payload = {
        "timestamp": timestamp,
        "run_config": asdict(run),
        "model_config": asdict(model_cfg),
        "activity_objective_spec": asdict(activity_spec),
        "optimizer_spec": asdict(adam_spec),
        "vocab_size": data.vocab_size,
        "checkpoint": checkpoint_path.name,
        "summary_rows": [summarize(result)],
        "histories": [stripped],
    }
    path.write_text(json.dumps(json_ready(payload), indent=2), encoding="utf-8")
    return path


def _alignment_metrics(signal: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    cosine = F.cosine_similarity(signal.flatten(), target.flatten(), dim=0)
    gain = (signal * target).sum() / (target.square().sum() + 1e-12)
    relative_error = (signal - target).norm() / (target.norm() + 1e-12)
    return {"cosine": float(cosine.item()), "gain": float(gain.item()), "relative_error": float(relative_error.item())}


def gradient_alignment_report(device: str, seeds: int = 16) -> Dict[str, Dict[str, float]]:
    data = build_text_data("abc cab bca\n" * 512, train_frac=0.8)
    cfg = CharRNNConfig(data.vocab_size, hidden_dim=8)
    grad_model = make_model(cfg, torch.device(device), 91, requires_grad=True)
    x, y = make_batch(data.train_data, 32, 6, torch.device(device), torch.Generator().manual_seed(92))
    loss = sequence_loss_per_sample(grad_model(x), y, 0.02).mean()
    loss.backward()
    targets = {name: -param.grad.detach().clone() for name, param in grad_model.named_parameters()}
    initial = clone_cpu_state_dict(grad_model)
    model = make_model(cfg, torch.device(device), 91, requires_grad=False, initial_state=initial)
    spec = TemporalActivitySpec(n_pairs_min=8, n_pairs_mid=8, n_pairs_max=8, pair_chunk=2, amp_dtype="fp32")
    logits, cache = base_rollout_cache(model, x)
    mean_signals = {name: torch.zeros_like(getattr(model, name)) for name in ("W_ih", "W_hh", "b_h")}
    sigma = 1e-3
    for seed in range(seeds):
        state = TemporalActivityState(model, spec, 1000 + seed)
        estimate = estimate_temporal_activity_signal(model, state, x, y, spec, sigma)
        signals = reconstruct_hidden_signals(estimate["g_a"], cache, model.cfg.vocab_size)
        for name, signal in signals.items():
            mean_signals[name].add_(signal, alpha=1.0 / seeds)
    head = analytic_head_signals(model, cache, y, spec)
    mean_signals["W_out"] = head["W_out_raw"]
    mean_signals["b_out"] = head["b_out"]
    report = {name: _alignment_metrics(signal, targets[name]) for name, signal in mean_signals.items()}
    report["W_out_preconditioned"] = _alignment_metrics(head["W_out"], targets["W_out"])
    return report


def run_smoke_tests() -> Dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    alignment = gradient_alignment_report(device)
    for name, metrics in alignment.items():
        threshold = 0.50 if name == "W_out_preconditioned" else 0.75
        if metrics["cosine"] < threshold:
            raise AssertionError(f"Low v57 alignment for {name}: {metrics}")
        if not 0.50 < metrics["gain"] < 1.50:
            raise AssertionError(f"Incorrect v57 estimator scale for {name}: {metrics}")

    data = build_text_data("abc abc cab bca\n" * 256, train_frac=0.8)
    run = RunConfig(seed=93, device=device, batch_size=8, seq_len=8, epochs=2, steps_per_epoch=12, eval_batches=4, sample_len=32)
    cfg = CharRNNConfig(data.vocab_size, hidden_dim=8)
    initial_model = make_model(cfg, torch.device(device), run.seed, requires_grad=False)
    spec = TemporalActivitySpec(
        n_pairs_min=8,
        n_pairs_mid=8,
        n_pairs_max=8,
        pair_chunk=4,
        curriculum_seq_lens="8",
        lr_hidden=2e-3,
        lr_head=3e-3,
        amp_dtype="fp32",
    )
    result = train_temporal_activity(clone_cpu_state_dict(initial_model), cfg, data, run, spec)
    if result["history"][-1]["val_loss"] >= result["history"][0]["val_loss"]:
        raise AssertionError("v57 synthetic training failed to improve validation loss")
    return {"alignment": alignment, "summary": summarize(result)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Temporal activity-space correlative char-RNN")
    parser.add_argument("--mode", choices=("smoke", "benchmark", "adam"), default="smoke")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--steps-per-epoch", type=int, default=80)
    parser.add_argument("--pairs", type=int, default=TemporalActivitySpec.n_pairs_max)
    parser.add_argument("--lr-hidden", type=float, default=TemporalActivitySpec.lr_hidden)
    parser.add_argument("--lr-head", type=float, default=TemporalActivitySpec.lr_head)
    parser.add_argument("--spectral-target", type=float, default=TemporalActivitySpec.spectral_radius_target)
    parser.add_argument(
        "--credit-mode",
        choices=("loss_to_go", "sequence", "sampled_timestep"),
        default="loss_to_go",
    )
    parser.add_argument("--schedule-horizon", type=int, default=TemporalActivitySpec.schedule_horizon_epochs)
    parser.add_argument("--head-precond-damping", type=float, default=TemporalActivitySpec.head_precond_damping)
    parser.add_argument("--label-smoothing", type=float, default=TemporalActivitySpec.label_smoothing)
    parser.add_argument("--lr-final-frac", type=float, default=TemporalActivitySpec.lr_final_frac)
    parser.add_argument("--sigma-rel", type=float, default=TemporalActivitySpec.sigma_rel)
    parser.add_argument("--sigma-rel-final", type=float, default=TemporalActivitySpec.sigma_rel_final)
    parser.add_argument("--adam-lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=1523)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=48)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--beta1", type=float, default=TemporalActivitySpec.beta1)
    parser.add_argument("--beta2", type=float, default=TemporalActivitySpec.beta2)
    parser.add_argument("--curriculum", type=str, default=TemporalActivitySpec.curriculum_seq_lens)
    parser.add_argument("--resume-checkpoint", type=str, default=None)
    parser.add_argument("--resume-state", choices=("best_model", "final_model"), default="final_model")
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
        sample_len=300,
    )
    data = load_tiny_shakespeare(run, base)
    cfg = CharRNNConfig(data.vocab_size, hidden_dim=64)
    spec = TemporalActivitySpec(
        n_pairs_min=args.pairs,
        n_pairs_mid=args.pairs,
        n_pairs_max=args.pairs,
        pair_chunk=args.pairs,
        lr_hidden=args.lr_hidden,
        lr_head=args.lr_head,
        spectral_radius_target=args.spectral_target,
        credit_mode=args.credit_mode,
        schedule_horizon_epochs=args.schedule_horizon,
        head_precond_damping=args.head_precond_damping,
        label_smoothing=args.label_smoothing,
        lr_final_frac=args.lr_final_frac,
        sigma_rel=args.sigma_rel,
        sigma_rel_final=args.sigma_rel_final,
        beta1=args.beta1,
        beta2=args.beta2,
        curriculum_seq_lens=args.curriculum,
    )
    initial_model = make_model(cfg, torch.device(run.device), run.seed, requires_grad=False)
    initial_state = clone_cpu_state_dict(initial_model)
    if args.resume_checkpoint:
        checkpoint = torch.load(args.resume_checkpoint, map_location="cpu", weights_only=False)
        initial_state = checkpoint[args.resume_state]
        print(f"Resuming from {args.resume_checkpoint} [{args.resume_state}]")
    if args.mode == "adam":
        adam_spec = AdamWSpec(lr=args.adam_lr)
        result = train_matched_adamw(initial_state, cfg, data, run, spec, adam_spec)
        path = save_adam_result(result, run, cfg, spec, adam_spec, data, base)
    else:
        result = train_temporal_activity(initial_state, cfg, data, run, spec)
        path = save_result(result, run, cfg, spec, data, base)
    print(json.dumps({"summary": summarize(result), "result_path": str(path)}, indent=2))


if __name__ == "__main__":
    main()
