from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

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
    make_torch_generator,
    rademacher,
    resolve_experiment_dir,
    sequence_loss_per_sample,
    set_seed,
    sylvester_hadamard,
    train_adamw_char_rnn,
)


@dataclass(frozen=True)
class FastParamAlopexSpec:
    name: str = "ALOPEX-v55-fast-block-correlative-rnn"
    optimizer: str = "correlative_fast_block_forward_only"
    direction_mode: str = "block_structured_hadamard"
    block_schedule: str = "head,input,recurrent"
    warmup_epochs: int = 1
    n_pairs_min: int = 16
    n_pairs_mid: int = 32
    n_pairs_max: int = 64
    pair_chunk: int = 64
    coeff_mode: str = "center_rms"
    adaptive_k: bool = True
    amp_dtype: str = "bf16"
    metric_every: int = 10
    sigma_rel_head: float = 0.012
    sigma_rel_input: float = 0.010
    sigma_rel_recurrent: float = 0.006
    sigma_rel_final_frac: float = 0.35
    sigma_min: float = 1e-4
    sigma_mult_min: float = 0.35
    sigma_mult_max: float = 3.0
    snr_low: float = 0.35
    snr_high: float = 0.95
    lr_head: float = 2.4e-3
    lr_input: float = 1.6e-3
    lr_recurrent: float = 8e-4
    lr_final_frac: float = 0.25
    schedule_horizon_epochs: int = 6
    beta1: float = 0.80
    beta2: float = 0.995
    adam_eps: float = 1e-8
    label_smoothing: float = 0.02
    max_signal_rms: float = 50.0
    spectral_radius_target: float = 0.98
    recurrent_rms_max: float = 0.20
    spectral_power_iters: int = 3
    curriculum_seq_lens: str = "24,48,64"


PARAM_NAMES = ("W_ih", "W_hh", "b_h", "W_out", "b_out")
BLOCK_PARAMS = {
    "head": ("W_out", "b_out"),
    "input": ("W_ih",),
    "recurrent": ("W_hh", "b_h"),
}


class FastParamSlot:
    """Adam-style dynamics applied to a gradient-free correlative signal."""

    def __init__(self, like: torch.Tensor):
        self.m = torch.zeros_like(like)
        self.v = torch.zeros_like(like)
        self.t = 0

    @torch.no_grad()
    def step(self, param: torch.Tensor, signal: torch.Tensor, lr: float, spec: FastParamAlopexSpec) -> None:
        rms = signal.pow(2).mean().sqrt()
        if torch.isfinite(rms) and float(rms.item()) > spec.max_signal_rms:
            signal = signal * (spec.max_signal_rms / (rms + 1e-12))
        self.t += 1
        self.m.mul_(spec.beta1).add_(signal, alpha=1.0 - spec.beta1)
        self.v.mul_(spec.beta2).addcmul_(signal, signal, value=1.0 - spec.beta2)
        mhat = self.m / (1.0 - spec.beta1**self.t)
        vhat = self.v / (1.0 - spec.beta2**self.t)
        param.add_(lr * mhat / (vhat.sqrt() + spec.adam_eps))


class FastParamAlopexState:
    def __init__(self, model: CharRNN, spec: FastParamAlopexSpec, seed: int):
        self.spec = spec
        self.device = next(model.parameters()).device
        self.gen = make_torch_generator(str(self.device), seed)
        hidden = model.cfg.hidden_dim
        self.hadamard = sylvester_hadamard(hidden, self.device, torch.float32)
        self.slots = {
            "W_ih": FastParamSlot(model.W_ih),
            "W_hh": FastParamSlot(model.W_hh),
            "b_h": FastParamSlot(model.b_h),
            "W_out": FastParamSlot(model.W_out),
            "b_out": FastParamSlot(model.b_out),
        }
        self.sigma_mult = {block: 1.0 for block in BLOCK_PARAMS}
        self.last_snr = {block: 0.0 for block in BLOCK_PARAMS}
        self.last_success = {block: 0.5 for block in BLOCK_PARAMS}
        self.spectral_u = torch.randn(hidden, device=self.device)
        self.spectral_u.div_(self.spectral_u.norm() + 1e-12)
        self.progress = 0.0
        self.global_step = 0

    def schedules(self) -> Tuple[float, float]:
        clipped = min(max(self.progress, 0.0), 1.0)
        cosw = 0.5 * (1.0 + math.cos(math.pi * clipped))
        sigma_scale_t = self.spec.sigma_rel_final_frac + (1.0 - self.spec.sigma_rel_final_frac) * cosw
        lr_scale_t = self.spec.lr_final_frac + (1.0 - self.spec.lr_final_frac) * cosw
        return sigma_scale_t, lr_scale_t


def _blocks_from_spec(spec: FastParamAlopexSpec) -> List[str]:
    blocks = [b.strip() for b in spec.block_schedule.split(",") if b.strip()]
    for block in blocks:
        if block not in BLOCK_PARAMS:
            raise ValueError(f"Unknown Alopex block: {block}")
    return blocks or ["head", "input", "recurrent"]


def _block_for_step(spec: FastParamAlopexSpec, epoch: int, global_step: int) -> str:
    if epoch <= spec.warmup_epochs:
        return "head"
    blocks = _blocks_from_spec(spec)
    return blocks[global_step % len(blocks)]


def _lr_for_block(spec: FastParamAlopexSpec, block: str, lr_scale_t: float) -> float:
    if block == "head":
        return spec.lr_head * lr_scale_t
    if block == "input":
        return spec.lr_input * lr_scale_t
    if block == "recurrent":
        return spec.lr_recurrent * lr_scale_t
    raise ValueError(f"Unknown Alopex block: {block}")


def _sigma_rel_for_block(spec: FastParamAlopexSpec, block: str) -> float:
    if block == "head":
        return spec.sigma_rel_head
    if block == "input":
        return spec.sigma_rel_input
    if block == "recurrent":
        return spec.sigma_rel_recurrent
    raise ValueError(f"Unknown Alopex block: {block}")


def _n_pairs_for_block(state: FastParamAlopexState, block: str, spec: FastParamAlopexSpec, hidden: int) -> int:
    if not spec.adaptive_k:
        return min(spec.n_pairs_max, hidden)
    snr = state.last_snr.get(block, 0.0)
    if snr <= 0.0 or snr < spec.snr_low:
        k = spec.n_pairs_max
    elif snr > spec.snr_high:
        k = spec.n_pairs_min
    else:
        k = spec.n_pairs_mid
    return min(max(1, k), hidden)


@torch.no_grad()
def parameter_scales(
    model: CharRNN,
    state: FastParamAlopexState,
    spec: FastParamAlopexSpec,
    block: str,
    sigma_scale_t: float,
) -> Dict[str, float]:
    sigma_rel = _sigma_rel_for_block(spec, block) * sigma_scale_t * state.sigma_mult[block]
    scales: Dict[str, float] = {}
    for name in BLOCK_PARAMS[block]:
        param = getattr(model, name)
        rms = float(param.pow(2).mean().sqrt().item())
        scales[name] = max(spec.sigma_min, sigma_rel * max(rms, spec.sigma_min))
    return scales


@torch.no_grad()
def make_block_direction_batch(
    model: CharRNN,
    state: FastParamAlopexState,
    rows: torch.Tensor,
    block: str,
) -> Dict[str, torch.Tensor]:
    hidden = model.cfg.hidden_dim
    vocab = model.cfg.vocab_size
    dtype = model.W_ih.dtype
    device = state.device
    k = int(rows.numel())

    h_out = state.hadamard[rows % hidden].to(dtype=dtype)
    direction: Dict[str, torch.Tensor] = {}
    if block == "head":
        y_sign = rademacher((k, vocab), device, dtype, state.gen)
        direction["W_out"] = y_sign[:, :, None] * h_out[:, None, :]
        direction["b_out"] = y_sign
    elif block == "input":
        x_sign = rademacher((k, vocab), device, dtype, state.gen)
        direction["W_ih"] = h_out[:, :, None] * x_sign[:, None, :]
    elif block == "recurrent":
        h_in_rows = torch.randint(0, hidden, (k,), device=device, generator=state.gen)
        h_in = state.hadamard[h_in_rows].to(dtype=dtype)
        direction["W_hh"] = h_out[:, :, None] * h_in[:, None, :]
        direction["b_h"] = h_out
    else:
        raise ValueError(f"Unknown Alopex block: {block}")
    return direction


def _candidate_param(
    base: torch.Tensor,
    direction: Dict[str, torch.Tensor],
    scales: Dict[str, float],
    name: str,
    n_candidates: int,
) -> torch.Tensor:
    if name not in direction:
        return base.unsqueeze(0).expand(n_candidates, *base.shape)
    d = direction[name]
    d2 = torch.cat([d, -d], dim=0)
    return base.unsqueeze(0) + scales[name] * d2


def _amp_context(device: torch.device, spec: FastParamAlopexSpec):
    if device.type == "cuda" and spec.amp_dtype.lower() in {"bf16", "bfloat16"}:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if device.type == "cuda" and spec.amp_dtype.lower() in {"fp16", "float16"}:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


@torch.no_grad()
def fused_candidate_losses(
    model: CharRNN,
    x: torch.Tensor,
    y: torch.Tensor,
    direction: Dict[str, torch.Tensor],
    scales: Dict[str, float],
    spec: FastParamAlopexSpec,
) -> Tuple[torch.Tensor, torch.Tensor]:
    k = next(iter(direction.values())).shape[0]
    n_candidates = 2 * k
    batch, steps = x.shape
    hidden = model.cfg.hidden_dim

    W_ih = _candidate_param(model.W_ih, direction, scales, "W_ih", n_candidates)
    W_hh = _candidate_param(model.W_hh, direction, scales, "W_hh", n_candidates)
    b_h = _candidate_param(model.b_h, direction, scales, "b_h", n_candidates)
    W_out = _candidate_param(model.W_out, direction, scales, "W_out", n_candidates)
    b_out = _candidate_param(model.b_out, direction, scales, "b_out", n_candidates)

    with _amp_context(x.device, spec):
        h = torch.zeros(n_candidates, batch, hidden, device=x.device, dtype=model.W_ih.dtype)
        loss_sum = torch.zeros(n_candidates, batch, device=x.device, dtype=torch.float32)
        for t in range(steps):
            x_t = x[:, t]
            input_term = W_ih[:, :, x_t].permute(0, 2, 1)
            recur_term = torch.bmm(h, W_hh.transpose(1, 2))
            h = torch.tanh(input_term + recur_term + b_h[:, None, :])
            logits = torch.bmm(h, W_out.transpose(1, 2)) + b_out[:, None, :]
            logp = torch.log_softmax(logits.float(), dim=-1)
            target = y[:, t].unsqueeze(0).expand(n_candidates, -1)
            nll = -logp.gather(dim=-1, index=target.unsqueeze(-1)).squeeze(-1)
            if spec.label_smoothing > 0.0:
                smooth = -logp.mean(dim=-1)
                nll = (1.0 - spec.label_smoothing) * nll + spec.label_smoothing * smooth
            loss_sum.add_(nll)
    per_candidate = loss_sum.mean(dim=1) / max(1, steps)
    return per_candidate[:k], per_candidate[k:]


def _normalize_coeff(raw_coeff: torch.Tensor, spec: FastParamAlopexSpec) -> torch.Tensor:
    if spec.coeff_mode == "raw":
        return raw_coeff
    centered = raw_coeff - raw_coeff.mean()
    if spec.coeff_mode == "center":
        return centered
    if spec.coeff_mode == "center_rms":
        rms = centered.pow(2).mean().sqrt()
        if float(rms.item()) <= 1e-12:
            return centered
        return centered / (rms + 1e-12)
    raise ValueError(f"Unknown coeff_mode: {spec.coeff_mode}")


def _coeff_stats(raw_coeff: torch.Tensor, update_coeff: torch.Tensor) -> Dict[str, float]:
    raw = raw_coeff.detach().float()
    upd = update_coeff.detach().float()
    raw_mean = float(raw.mean().item())
    raw_var = float(torch.clamp((raw * raw).mean() - raw.mean() ** 2, min=0.0).item())
    raw_abs = float(raw.abs().mean().item())
    upd_abs = float(upd.abs().mean().item())
    return {
        "coeff_mean": raw_mean,
        "coeff_abs_mean": raw_abs,
        "coeff_snr": raw_abs / (math.sqrt(raw_var) + 1e-12),
        "update_coeff_abs_mean": upd_abs,
        "success_rate": float((raw > 0).float().mean().item()),
    }


@torch.no_grad()
def estimate_fast_block_signal(
    model: CharRNN,
    state: FastParamAlopexState,
    x: torch.Tensor,
    y: torch.Tensor,
    spec: FastParamAlopexSpec,
    block: str,
    scales: Dict[str, float],
) -> Dict[str, Any]:
    hidden = model.cfg.hidden_dim
    rows = torch.randperm(hidden, device=state.device, generator=state.gen)
    k_total = _n_pairs_for_block(state, block, spec, hidden)
    pair_chunk = max(1, min(int(spec.pair_chunk), k_total))
    signals = {name: torch.zeros_like(getattr(model, name)) for name in BLOCK_PARAMS[block]}
    raw_coeff_chunks: List[torch.Tensor] = []
    update_coeff_chunks: List[torch.Tensor] = []
    plus_loss_sum = 0.0
    minus_loss_sum = 0.0
    seen = 0

    for start in range(0, k_total, pair_chunk):
        chunk_rows = rows[start : start + pair_chunk]
        direction = make_block_direction_batch(model, state, chunk_rows, block)
        plus, minus = fused_candidate_losses(model, x, y, direction, scales, spec)
        raw_coeff = minus - plus
        update_coeff = _normalize_coeff(raw_coeff, spec)
        raw_coeff_chunks.append(raw_coeff.detach())
        update_coeff_chunks.append(update_coeff.detach())
        plus_loss_sum += float(plus.sum().item())
        minus_loss_sum += float(minus.sum().item())
        seen += int(raw_coeff.numel())

        for name in BLOCK_PARAMS[block]:
            view_shape = (update_coeff.shape[0],) + (1,) * (direction[name].ndim - 1)
            weighted = direction[name] * update_coeff.reshape(view_shape)
            signals[name].add_(weighted.sum(dim=0), alpha=1.0 / (2.0 * scales[name]))

    for name in signals:
        signals[name].div_(max(1, seen))

    raw_all = torch.cat(raw_coeff_chunks, dim=0)
    upd_all = torch.cat(update_coeff_chunks, dim=0)
    stats = _coeff_stats(raw_all, upd_all)
    return {
        "signals": signals,
        "effective_k": float(seen),
        "loss_plus_mean": plus_loss_sum / max(1, seen),
        "loss_minus_mean": minus_loss_sum / max(1, seen),
        **stats,
    }


@torch.no_grad()
def adapt_sigma(state: FastParamAlopexState, block: str, spec: FastParamAlopexSpec, snr: float, success_rate: float) -> None:
    mult = state.sigma_mult[block]
    if snr < spec.snr_low:
        mult *= 1.12
    elif snr > spec.snr_high and abs(success_rate - 0.5) > 0.08:
        mult *= 0.94
    state.sigma_mult[block] = float(min(spec.sigma_mult_max, max(spec.sigma_mult_min, mult)))
    state.last_snr[block] = float(snr)
    state.last_success[block] = float(success_rate)


@torch.no_grad()
def constrain_recurrent(model: CharRNN, state: FastParamAlopexState, spec: FastParamAlopexSpec) -> Dict[str, float]:
    W = model.W_hh
    rms = W.pow(2).mean().sqrt()
    if float(rms.item()) > spec.recurrent_rms_max:
        W.mul_(spec.recurrent_rms_max / (rms + 1e-12))
        rms = W.pow(2).mean().sqrt()

    u = state.spectral_u
    for _ in range(max(1, spec.spectral_power_iters)):
        v = W.T @ u
        v = v / (v.norm() + 1e-12)
        u = W @ v
        u = u / (u.norm() + 1e-12)
    sigma = torch.dot(u, W @ v).abs()
    if float(sigma.item()) > spec.spectral_radius_target:
        W.mul_(spec.spectral_radius_target / (sigma + 1e-12))
        sigma = torch.tensor(spec.spectral_radius_target, device=W.device)
    state.spectral_u = u.detach()
    return {
        "W_hh_rms": float(W.pow(2).mean().sqrt().item()),
        "W_hh_spectral_est": float(sigma.item()),
    }


@torch.no_grad()
def maybe_base_metrics(
    model: CharRNN,
    x: torch.Tensor,
    y: torch.Tensor,
    spec: FastParamAlopexSpec,
    compute: bool,
) -> Dict[str, float]:
    if not compute:
        return {"batch_hard_loss": float("nan"), "train_objective_loss": float("nan")}
    logits = model(x)
    return {
        "batch_hard_loss": float(sequence_loss_per_sample(logits, y, 0.0).mean().item()),
        "train_objective_loss": float(sequence_loss_per_sample(logits, y, spec.label_smoothing).mean().item()),
    }


@torch.no_grad()
def alopex_fast_train_step(
    model: CharRNN,
    state: FastParamAlopexState,
    x: torch.Tensor,
    y: torch.Tensor,
    spec: FastParamAlopexSpec,
    epoch: int,
    forced_block: Optional[str] = None,
) -> Dict[str, float]:
    model.eval()
    assert_alopex_gradient_free(model)
    block = forced_block or _block_for_step(spec, epoch, state.global_step)
    if block not in BLOCK_PARAMS:
        raise ValueError(f"Unknown Alopex block: {block}")
    state.global_step += 1
    sigma_scale_t, lr_scale_t = state.schedules()
    compute_base = state.global_step % max(1, spec.metric_every) == 0
    base = maybe_base_metrics(model, x, y, spec, compute_base)

    scales = parameter_scales(model, state, spec, block, sigma_scale_t)
    est = estimate_fast_block_signal(model, state, x, y, spec, block, scales)
    lr = _lr_for_block(spec, block, lr_scale_t)
    for name, signal in est["signals"].items():
        state.slots[name].step(getattr(model, name), signal, lr, spec)
    recurrent_stats = constrain_recurrent(model, state, spec)
    adapt_sigma(state, block, spec, est["coeff_snr"], est["success_rate"])
    assert_alopex_gradient_free(model)

    signal_rms = {
        f"signal_rms_{name}": float(signal.pow(2).mean().sqrt().item())
        for name, signal in est["signals"].items()
    }
    scale_metrics = {f"sigma_{name}": float(scales[name]) for name in scales}
    return {
        "block_id": float({"head": 0, "input": 1, "recurrent": 2}[block]),
        "effective_k": float(est["effective_k"]),
        "loss_plus_mean": float(est["loss_plus_mean"]),
        "loss_minus_mean": float(est["loss_minus_mean"]),
        "coeff_abs_mean": float(est["coeff_abs_mean"]),
        "coeff_snr": float(est["coeff_snr"]),
        "update_coeff_abs_mean": float(est["update_coeff_abs_mean"]),
        "success_rate": float(est["success_rate"]),
        "lr": float(lr),
        "lr_scale_t": float(lr_scale_t),
        "sigma_mult": float(state.sigma_mult[block]),
        **base,
        **scale_metrics,
        **signal_rms,
        **recurrent_stats,
    }


def curriculum_seq_len(run: RunConfig, spec: FastParamAlopexSpec, epoch: int) -> int:
    vals = [int(v.strip()) for v in spec.curriculum_seq_lens.split(",") if v.strip()]
    vals = [min(v, run.seq_len) for v in vals if v > 0]
    if not vals:
        return run.seq_len
    idx = min(len(vals) - 1, int((epoch - 1) * len(vals) / max(1, run.epochs)))
    return vals[idx]


def _eval_row(model: CharRNN, text_data: TextData, run: RunConfig, epoch: int) -> Dict[str, float]:
    train_ev = evaluate_lm(model, text_data.train_data, run, seed=run.seed + 1200 + epoch)
    val_ev = evaluate_lm(model, text_data.val_data, run, seed=run.seed + 2200 + epoch)
    return {
        "train_loss": train_ev["loss"],
        "train_bpc": train_ev["bpc"],
        "train_ppl": train_ev["ppl"],
        "val_loss": val_ev["loss"],
        "val_bpc": val_ev["bpc"],
        "val_ppl": val_ev["ppl"],
    }


def _base_history_row(method: str, optimizer: str, model: CharRNN, text_data: TextData, run: RunConfig) -> Dict[str, Any]:
    return {
        "method": method,
        "optimizer": optimizer,
        "epoch": 0,
        **_eval_row(model, text_data, run, 0),
        "elapsed_sec": 0.0,
        "initial_row": True,
    }


def make_common_initial_state(model_cfg: CharRNNConfig, run: RunConfig) -> Dict[str, torch.Tensor]:
    model = make_model(model_cfg, torch.device(run.device), run.seed, requires_grad=False)
    return clone_cpu_state_dict(model)


def _mean_metric(batch_metrics: List[Dict[str, float]], key: str) -> float:
    vals = [bm[key] for bm in batch_metrics if key in bm and math.isfinite(float(bm[key]))]
    return float(np.mean(vals)) if vals else float("nan")


def train_alopex_fast_char_rnn(
    initial_state: Dict[str, torch.Tensor],
    model_cfg: CharRNNConfig,
    text_data: TextData,
    run: RunConfig,
    spec: FastParamAlopexSpec,
) -> Dict[str, Any]:
    set_seed(run.seed)
    device = torch.device(run.device)
    model = make_model(model_cfg, device, run.seed, requires_grad=False, initial_state=initial_state)
    assert_alopex_gradient_free(model)
    state = FastParamAlopexState(model, spec, seed=run.seed)
    train_gen = torch.Generator().manual_seed(run.seed + 6100)
    history: List[Dict[str, Any]] = [
        _base_history_row(spec.name, spec.optimizer, model, text_data, run)
    ]
    best = {
        "epoch": 0,
        "val_loss": history[0]["val_loss"],
        "val_bpc": history[0]["val_bpc"],
        "state_dict": clone_cpu_state_dict(model),
    }
    t0 = time.time()

    for epoch in range(1, run.epochs + 1):
        epoch_t0 = time.time()
        horizon = max(1, int(spec.schedule_horizon_epochs) - 1)
        state.progress = min(1.0, (epoch - 1) / horizon)
        seq_len_t = curriculum_seq_len(run, spec, epoch)
        batch_metrics = []
        for _ in range(run.steps_per_epoch):
            x, y = make_batch(text_data.train_data, run.batch_size, seq_len_t, device, train_gen)
            batch_metrics.append(alopex_fast_train_step(model, state, x, y, spec, epoch))

        keys = sorted({k for bm in batch_metrics for k in bm})
        row: Dict[str, Any] = {
            "method": spec.name,
            "optimizer": spec.optimizer,
            "epoch": epoch,
            "seq_len_train": seq_len_t,
        }
        for key in keys:
            row[key] = _mean_metric(batch_metrics, key)

        if epoch % run.eval_every == 0 or epoch == run.epochs:
            ev = _eval_row(model, text_data, run, epoch)
            row.update(ev)
            if ev["val_loss"] < best["val_loss"]:
                best.update({
                    "epoch": epoch,
                    "val_loss": ev["val_loss"],
                    "val_bpc": ev["val_bpc"],
                    "state_dict": clone_cpu_state_dict(model),
                })
        row["epoch_runtime_sec"] = time.time() - epoch_t0
        row["elapsed_sec"] = time.time() - t0
        history.append(row)
        print(
            f"[{spec.name}] epoch={epoch:03d} seq={seq_len_t} "
            f"train_loss={row.get('train_loss', float('nan')):.4f} "
            f"val_bpc={row.get('val_bpc', float('nan')):.3f} "
            f"best={best['val_bpc']:.3f}@{best['epoch']} "
            f"K={row.get('effective_k', float('nan')):.0f}"
        )

    elapsed = time.time() - t0
    best_model = make_model(model_cfg, device, run.seed, requires_grad=False, initial_state=best["state_dict"])
    sample = generate_text(best_model, text_data.stoi, text_data.itos, "\n", run.sample_len)
    return {
        "method": spec.name,
        "optimizer": spec.optimizer,
        "history": history,
        "best": {k: v for k, v in best.items() if k != "state_dict"},
        "elapsed_sec": elapsed,
        "sample": sample,
        "model": model,
    }


def summarize_result(result: Dict[str, Any]) -> Dict[str, Any]:
    hist = result["history"]
    final = hist[-1]
    best = result["best"]
    return {
        "method": result["method"],
        "optimizer": result["optimizer"],
        "best_epoch": int(best["epoch"]),
        "best_val_loss": float(best["val_loss"]),
        "best_val_bpc": float(best["val_bpc"]),
        "final_train_loss": float(final.get("train_loss", float("nan"))),
        "final_train_bpc": float(final.get("train_bpc", float("nan"))),
        "final_val_loss": float(final.get("val_loss", float("nan"))),
        "final_val_bpc": float(final.get("val_bpc", float("nan"))),
        "elapsed_sec": float(result["elapsed_sec"]),
    }


def strip_model(result: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in result.items() if k != "model"}


def save_results(
    results: List[Dict[str, Any]],
    run: RunConfig,
    model_cfg: CharRNNConfig,
    alopex_spec: FastParamAlopexSpec,
    adamw_spec: AdamWSpec,
    text_data: TextData,
    experiment_dir: Optional[Path] = None,
) -> Path:
    base = experiment_dir or resolve_experiment_dir()
    results_dir = Path(run.results_dir)
    if not results_dir.is_absolute():
        results_dir = base / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    path = results_dir / f"alopex_v55_char_rnn_fast_correlative_{timestamp}.json"
    payload = {
        "timestamp": timestamp,
        "run_config": asdict(run),
        "model_config": asdict(model_cfg),
        "optimizer_specs": {
            alopex_spec.name: asdict(alopex_spec),
            adamw_spec.name: asdict(adamw_spec),
        },
        "vocab_size": text_data.vocab_size,
        "methods": [r["method"] for r in results],
        "summary_rows": [summarize_result(r) for r in results],
        "histories": [strip_model(r) for r in results],
    }
    path.write_text(json.dumps(json_ready(payload), indent=2), encoding="utf-8")
    return path


def run_short_comparison(
    text_data: TextData,
    run: Optional[RunConfig] = None,
    alopex_spec: Optional[FastParamAlopexSpec] = None,
    adamw_spec: Optional[AdamWSpec] = None,
    run_adamw_reference: bool = True,
) -> Dict[str, Any]:
    run = run or RunConfig(epochs=1, steps_per_epoch=4, eval_batches=2, batch_size=8, seq_len=24)
    alopex_spec = alopex_spec or FastParamAlopexSpec(n_pairs_max=16, n_pairs_mid=16, n_pairs_min=8, pair_chunk=16)
    adamw_spec = adamw_spec or AdamWSpec()
    model_cfg = CharRNNConfig(vocab_size=text_data.vocab_size, hidden_dim=32)
    initial_state = make_common_initial_state(model_cfg, run)
    results = [train_alopex_fast_char_rnn(initial_state, model_cfg, text_data, run, alopex_spec)]
    if run_adamw_reference:
        results.append(train_adamw_char_rnn(initial_state, model_cfg, text_data, run, adamw_spec))
    return {
        "model_config": model_cfg,
        "run_config": run,
        "results": results,
        "summary_rows": [summarize_result(r) for r in results],
    }


def run_tiny_alopex_overfit_check() -> Dict[str, Any]:
    synthetic = ("abc abc abc abc\n" * 256)
    text_data = build_text_data(synthetic, train_frac=0.80)
    run = RunConfig(
        seed=41,
        device="cuda" if torch.cuda.is_available() else "cpu",
        batch_size=8,
        seq_len=12,
        epochs=3,
        steps_per_epoch=20,
        eval_batches=8,
        sample_len=40,
    )
    spec = FastParamAlopexSpec(
        warmup_epochs=1,
        n_pairs_min=8,
        n_pairs_mid=16,
        n_pairs_max=16,
        pair_chunk=16,
        lr_head=2e-3,
        lr_input=1.5e-3,
        lr_recurrent=8e-4,
        sigma_rel_head=0.02,
        sigma_rel_input=0.02,
        sigma_rel_recurrent=0.01,
        curriculum_seq_lens="12",
    )
    model_cfg = CharRNNConfig(vocab_size=text_data.vocab_size, hidden_dim=16)
    initial_state = make_common_initial_state(model_cfg, run)
    result = train_alopex_fast_char_rnn(initial_state, model_cfg, text_data, run, spec)
    initial_train = float(result["history"][0]["train_loss"])
    final_train = float(result["history"][-1]["train_loss"])
    initial_val = float(result["history"][0]["val_loss"])
    final_val = float(result["history"][-1]["val_loss"])
    if not (final_train < initial_train and final_val < initial_val):
        raise AssertionError(
            "Tiny fast-Alopex overfit check did not improve: "
            f"train {initial_train:.4f}->{final_train:.4f}, "
            f"val {initial_val:.4f}->{final_val:.4f}"
        )
    return {
        "summary": summarize_result(result),
        "initial_train_loss": initial_train,
        "final_train_loss": final_train,
        "initial_val_loss": initial_val,
        "final_val_loss": final_val,
    }


def run_smoke_tests() -> Dict[str, Any]:
    synthetic = (
        "To be, or not to be, that is the question:\n"
        "Whether tis nobler in the mind to suffer\n"
    ) * 64
    text_data = build_text_data(synthetic, train_frac=0.80)
    run = RunConfig(
        seed=37,
        device="cuda" if torch.cuda.is_available() else "cpu",
        batch_size=4,
        seq_len=12,
        epochs=1,
        steps_per_epoch=1,
        eval_batches=2,
        sample_len=40,
    )
    spec = FastParamAlopexSpec(
        n_pairs_min=8,
        n_pairs_mid=8,
        n_pairs_max=8,
        pair_chunk=8,
        metric_every=1,
        curriculum_seq_lens="12",
    )
    model_cfg = CharRNNConfig(vocab_size=text_data.vocab_size, hidden_dim=16)
    initial_state = make_common_initial_state(model_cfg, run)
    device = torch.device(run.device)
    model = make_model(model_cfg, device, run.seed, requires_grad=False, initial_state=initial_state)
    state = FastParamAlopexState(model, spec, seed=run.seed)
    gen = torch.Generator().manual_seed(run.seed + 1)
    x, y = make_batch(text_data.train_data, run.batch_size, run.seq_len, device, gen)
    before = clone_cpu_state_dict(model)
    block_metrics = {}
    for block in ("head", "input", "recurrent"):
        block_metrics[block] = alopex_fast_train_step(model, state, x, y, spec, epoch=2, forced_block=block)
    after = clone_cpu_state_dict(model)
    changed = {name: not torch.allclose(before[name], after[name]) for name in before}
    if not all(changed.values()):
        raise AssertionError(f"Expected all Alopex tensors to change across block smoke steps, got {changed}")
    assert_alopex_gradient_free(model)
    for block, metrics in block_metrics.items():
        for key in ("coeff_abs_mean", "coeff_snr", "update_coeff_abs_mean", "success_rate"):
            val = metrics[key]
            if not math.isfinite(val):
                raise AssertionError(f"Expected finite {block}.{key}, got {val}")
        if metrics["update_coeff_abs_mean"] <= 0.0:
            raise AssertionError(f"Expected positive update coefficient for {block}")

    short = run_short_comparison(
        text_data,
        run=RunConfig(
            seed=39,
            device=run.device,
            batch_size=4,
            seq_len=12,
            epochs=1,
            steps_per_epoch=2,
            eval_batches=2,
            sample_len=40,
        ),
        alopex_spec=FastParamAlopexSpec(
            n_pairs_min=8,
            n_pairs_mid=8,
            n_pairs_max=8,
            pair_chunk=8,
            metric_every=1,
            curriculum_seq_lens="12",
        ),
        adamw_spec=AdamWSpec(lr=2e-3),
    )
    overfit = run_tiny_alopex_overfit_check()
    return {
        "block_metrics": block_metrics,
        "changed": changed,
        "short_summary_rows": short["summary_rows"],
        "overfit_check": overfit,
    }


if __name__ == "__main__":
    out = run_smoke_tests()
    print(json.dumps(json_ready(out), indent=2))
