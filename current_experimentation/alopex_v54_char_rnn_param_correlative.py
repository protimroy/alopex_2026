from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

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
    metrics_from_loss,
    rademacher,
    resolve_experiment_dir,
    sequence_loss_per_sample,
    set_seed,
    sylvester_hadamard,
    train_adamw_char_rnn,
)


@dataclass(frozen=True)
class ParamAlopexSpec:
    name: str = "ALOPEX-v54-param-hadamard-rnn-forward-only"
    optimizer: str = "correlative_parameter_hadamard_forward_only"
    direction_mode: str = "structured_hadamard"
    n_pairs: int = 128
    pair_chunk: int = 16
    sigma_rel: float = 0.01
    sigma_rel_final: float = 0.003
    sigma_min: float = 1e-4
    schedule_horizon_epochs: int = 15
    lr_recurrent: float = 5e-4
    lr_head: float = 5e-4
    lr_final_frac: float = 0.10
    beta1: float = 0.80
    beta2: float = 0.995
    adam_eps: float = 1e-8
    label_smoothing: float = 0.02
    max_signal_rms: float = 50.0


class ParamSlot:
    """Adam-style dynamics applied to a direct parameter-space correlative signal."""

    def __init__(self, like: torch.Tensor):
        self.m = torch.zeros_like(like)
        self.v = torch.zeros_like(like)
        self.t = 0

    @torch.no_grad()
    def step(self, param: torch.Tensor, signal: torch.Tensor, lr: float, spec: ParamAlopexSpec) -> None:
        rms = signal.pow(2).mean().sqrt()
        if torch.isfinite(rms) and float(rms.item()) > spec.max_signal_rms:
            signal = signal * (spec.max_signal_rms / (rms + 1e-12))
        self.t += 1
        self.m.mul_(spec.beta1).add_(signal, alpha=1.0 - spec.beta1)
        self.v.mul_(spec.beta2).addcmul_(signal, signal, value=1.0 - spec.beta2)
        mhat = self.m / (1.0 - spec.beta1**self.t)
        vhat = self.v / (1.0 - spec.beta2**self.t)
        param.add_(lr * mhat / (vhat.sqrt() + spec.adam_eps))


class ParamAlopexState:
    def __init__(self, model: CharRNN, spec: ParamAlopexSpec, seed: int):
        self.spec = spec
        self.device = next(model.parameters()).device
        self.gen = make_torch_generator(str(self.device), seed)
        hidden = model.cfg.hidden_dim
        self.hadamard = sylvester_hadamard(hidden, self.device, torch.float32)
        self.slots = {
            "W_ih": ParamSlot(model.W_ih),
            "W_hh": ParamSlot(model.W_hh),
            "b_h": ParamSlot(model.b_h),
            "W_out": ParamSlot(model.W_out),
            "b_out": ParamSlot(model.b_out),
        }
        self.progress = 0.0
        self.global_step = 0

    def schedules(self) -> Tuple[float, float]:
        clipped = min(max(self.progress, 0.0), 1.0)
        cosw = 0.5 * (1.0 + math.cos(math.pi * clipped))
        sigma_rel_t = self.spec.sigma_rel_final + (
            self.spec.sigma_rel - self.spec.sigma_rel_final
        ) * cosw
        lr_scale_t = self.spec.lr_final_frac + (1.0 - self.spec.lr_final_frac) * cosw
        return sigma_rel_t, lr_scale_t


PARAM_NAMES = ("W_ih", "W_hh", "b_h", "W_out", "b_out")


def _param_dict(model: CharRNN) -> Dict[str, torch.Tensor]:
    return {name: getattr(model, name) for name in PARAM_NAMES}


@torch.no_grad()
def parameter_scales(model: CharRNN, spec: ParamAlopexSpec, sigma_rel_t: float) -> Dict[str, float]:
    scales: Dict[str, float] = {}
    for name, param in _param_dict(model).items():
        rms = float(param.pow(2).mean().sqrt().item())
        scales[name] = max(spec.sigma_min, sigma_rel_t * max(rms, spec.sigma_min))
    return scales


@torch.no_grad()
def make_structured_parameter_direction(
    model: CharRNN,
    state: ParamAlopexState,
    row_idx: int,
) -> Dict[str, torch.Tensor]:
    hidden = model.cfg.hidden_dim
    vocab = model.cfg.vocab_size
    dtype = model.W_ih.dtype
    device = state.device

    h_out = state.hadamard[row_idx % hidden].to(dtype=dtype)
    h_in_idx = int(torch.randint(0, hidden, (1,), device=device, generator=state.gen).item())
    h_in = state.hadamard[h_in_idx].to(dtype=dtype)
    x_sign = rademacher((vocab,), device, dtype, state.gen)
    y_sign = rademacher((vocab,), device, dtype, state.gen)

    return {
        "W_ih": h_out[:, None] * x_sign[None, :],
        "W_hh": h_out[:, None] * h_in[None, :],
        "b_h": h_out,
        "W_out": y_sign[:, None] * h_out[None, :],
        "b_out": y_sign,
    }


@torch.no_grad()
def make_structured_parameter_direction_batch(
    model: CharRNN,
    state: ParamAlopexState,
    rows: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    hidden = model.cfg.hidden_dim
    vocab = model.cfg.vocab_size
    dtype = model.W_ih.dtype
    device = state.device
    k = int(rows.numel())

    h_out = state.hadamard[rows % hidden].to(dtype=dtype)
    h_in_rows = torch.randint(0, hidden, (k,), device=device, generator=state.gen)
    h_in = state.hadamard[h_in_rows].to(dtype=dtype)
    x_sign = rademacher((k, vocab), device, dtype, state.gen)
    y_sign = rademacher((k, vocab), device, dtype, state.gen)

    return {
        "W_ih": h_out[:, :, None] * x_sign[:, None, :],
        "W_hh": h_out[:, :, None] * h_in[:, None, :],
        "b_h": h_out,
        "W_out": y_sign[:, :, None] * h_out[:, None, :],
        "b_out": y_sign,
    }


@torch.no_grad()
def apply_parameter_direction(
    model: CharRNN,
    direction: Dict[str, torch.Tensor],
    scales: Dict[str, float],
    alpha: float,
) -> None:
    for name in PARAM_NAMES:
        getattr(model, name).add_(direction[name], alpha=alpha * scales[name])


@torch.no_grad()
def batch_objective_loss(
    model: CharRNN,
    x: torch.Tensor,
    y: torch.Tensor,
    spec: ParamAlopexSpec,
) -> float:
    logits = model(x)
    return float(sequence_loss_per_sample(logits, y, spec.label_smoothing).mean().item())


@torch.no_grad()
def sequence_loss_per_sample_batched(
    logits: torch.Tensor,
    targets: torch.Tensor,
    label_smoothing: float,
) -> torch.Tensor:
    logp = torch.log_softmax(logits, dim=-1)
    target = targets.unsqueeze(0).expand(logits.shape[0], -1, -1)
    nll = -logp.gather(dim=-1, index=target.unsqueeze(-1)).squeeze(-1)
    if label_smoothing > 0.0:
        smooth = -logp.mean(dim=-1)
        nll = (1.0 - label_smoothing) * nll + label_smoothing * smooth
    return nll.mean(dim=2)


@torch.no_grad()
def batched_parameter_objective_losses(
    model: CharRNN,
    x: torch.Tensor,
    y: torch.Tensor,
    direction: Dict[str, torch.Tensor],
    scales: Dict[str, float],
    sign: float,
    spec: ParamAlopexSpec,
) -> torch.Tensor:
    k = direction["b_h"].shape[0]
    batch, steps = x.shape
    hidden = model.cfg.hidden_dim
    vocab = model.cfg.vocab_size
    dtype = model.W_ih.dtype

    W_ih = model.W_ih.unsqueeze(0) + sign * scales["W_ih"] * direction["W_ih"]
    W_hh = model.W_hh.unsqueeze(0) + sign * scales["W_hh"] * direction["W_hh"]
    b_h = model.b_h.unsqueeze(0) + sign * scales["b_h"] * direction["b_h"]
    W_out = model.W_out.unsqueeze(0) + sign * scales["W_out"] * direction["W_out"]
    b_out = model.b_out.unsqueeze(0) + sign * scales["b_out"] * direction["b_out"]

    x_onehot = torch.nn.functional.one_hot(x, vocab).to(dtype=dtype)
    h = torch.zeros(k, batch, hidden, device=x.device, dtype=dtype)
    logits_steps: List[torch.Tensor] = []
    for t in range(steps):
        a = (
            torch.einsum("bv,khv->kbh", x_onehot[:, t, :], W_ih)
            + torch.einsum("kbi,khi->kbh", h, W_hh)
            + b_h[:, None, :]
        )
        h = torch.tanh(a)
        logits_steps.append(torch.einsum("kbh,kvh->kbv", h, W_out) + b_out[:, None, :])
    logits = torch.stack(logits_steps, dim=2)
    return sequence_loss_per_sample_batched(logits, y, spec.label_smoothing).mean(dim=1)


def _coeff_stats(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean()) if arr.size else 0.0
    var = float(max(0.0, np.mean(arr * arr) - mean * mean)) if arr.size else 0.0
    abs_mean = float(np.mean(np.abs(arr))) if arr.size else 0.0
    return {
        "coeff_mean": mean,
        "coeff_abs_mean": abs_mean,
        "coeff_snr": abs_mean / (math.sqrt(var) + 1e-12),
    }


@torch.no_grad()
def estimate_parameter_signal(
    model: CharRNN,
    state: ParamAlopexState,
    x: torch.Tensor,
    y: torch.Tensor,
    spec: ParamAlopexSpec,
    scales: Dict[str, float],
) -> Dict[str, Any]:
    signals = {name: torch.zeros_like(param) for name, param in _param_dict(model).items()}
    coeff_values: List[float] = []
    plus_losses: List[float] = []
    minus_losses: List[float] = []
    hidden = model.cfg.hidden_dim
    rows = torch.randperm(hidden, device=state.device, generator=state.gen)
    k_total = min(int(spec.n_pairs), hidden)
    pair_chunk = max(1, int(spec.pair_chunk))

    for start in range(0, k_total, pair_chunk):
        chunk_rows = rows[start : start + pair_chunk]
        direction = make_structured_parameter_direction_batch(model, state, chunk_rows)
        plus = batched_parameter_objective_losses(model, x, y, direction, scales, 1.0, spec)
        minus = batched_parameter_objective_losses(model, x, y, direction, scales, -1.0, spec)
        coeff = minus - plus

        coeff_values.extend([float(v) for v in coeff.detach().cpu()])
        plus_losses.extend([float(v) for v in plus.detach().cpu()])
        minus_losses.extend([float(v) for v in minus.detach().cpu()])
        for name in PARAM_NAMES:
            view_shape = (coeff.shape[0],) + (1,) * (direction[name].ndim - 1)
            weighted = direction[name] * coeff.reshape(view_shape)
            signals[name].add_(weighted.sum(dim=0), alpha=1.0 / (2.0 * scales[name]))

    for name in PARAM_NAMES:
        signals[name].div_(max(1, k_total))

    stats = _coeff_stats(coeff_values)
    return {
        "signals": signals,
        "effective_k": float(k_total),
        "loss_plus_mean": float(np.mean(plus_losses)),
        "loss_minus_mean": float(np.mean(minus_losses)),
        "coeff_mean": stats["coeff_mean"],
        "coeff_abs_mean": stats["coeff_abs_mean"],
        "coeff_snr": stats["coeff_snr"],
        "signal_rms_W_ih": float(signals["W_ih"].pow(2).mean().sqrt().item()),
        "signal_rms_W_hh": float(signals["W_hh"].pow(2).mean().sqrt().item()),
        "signal_rms_W_out": float(signals["W_out"].pow(2).mean().sqrt().item()),
    }


@torch.no_grad()
def alopex_param_train_step(
    model: CharRNN,
    state: ParamAlopexState,
    x: torch.Tensor,
    y: torch.Tensor,
    spec: ParamAlopexSpec,
) -> Dict[str, float]:
    model.eval()
    assert_alopex_gradient_free(model)
    state.global_step += 1
    sigma_rel_t, lr_scale_t = state.schedules()
    lr_recurrent = spec.lr_recurrent * lr_scale_t
    lr_head = spec.lr_head * lr_scale_t
    base_logits = model(x)
    hard_loss = float(sequence_loss_per_sample(base_logits, y, 0.0).mean().item())
    objective_loss = float(sequence_loss_per_sample(base_logits, y, spec.label_smoothing).mean().item())

    scales = parameter_scales(model, spec, sigma_rel_t)
    est = estimate_parameter_signal(model, state, x, y, spec, scales)
    signals = est["signals"]

    state.slots["W_ih"].step(model.W_ih, signals["W_ih"], lr_recurrent, spec)
    state.slots["W_hh"].step(model.W_hh, signals["W_hh"], lr_recurrent, spec)
    state.slots["b_h"].step(model.b_h, signals["b_h"], lr_recurrent, spec)
    state.slots["W_out"].step(model.W_out, signals["W_out"], lr_head, spec)
    state.slots["b_out"].step(model.b_out, signals["b_out"], lr_head, spec)
    assert_alopex_gradient_free(model)

    return {
        "batch_hard_loss": hard_loss,
        "train_objective_loss": objective_loss,
        "effective_k": float(est["effective_k"]),
        "loss_plus_mean": float(est["loss_plus_mean"]),
        "loss_minus_mean": float(est["loss_minus_mean"]),
        "coeff_abs_mean": float(est["coeff_abs_mean"]),
        "coeff_snr": float(est["coeff_snr"]),
        "lr_scale_t": float(lr_scale_t),
        "sigma_W_ih": float(scales["W_ih"]),
        "sigma_W_hh": float(scales["W_hh"]),
        "sigma_b_h": float(scales["b_h"]),
        "sigma_W_out": float(scales["W_out"]),
        "sigma_b_out": float(scales["b_out"]),
        "signal_rms_W_ih": float(est["signal_rms_W_ih"]),
        "signal_rms_W_hh": float(est["signal_rms_W_hh"]),
        "signal_rms_W_out": float(est["signal_rms_W_out"]),
        "W_hh_rms": float(model.W_hh.pow(2).mean().sqrt().item()),
        "W_out_rms": float(model.W_out.pow(2).mean().sqrt().item()),
    }


def train_alopex_param_char_rnn(
    initial_state: Dict[str, torch.Tensor],
    model_cfg: CharRNNConfig,
    text_data: TextData,
    run: RunConfig,
    spec: ParamAlopexSpec,
) -> Dict[str, Any]:
    set_seed(run.seed)
    device = torch.device(run.device)
    model = make_model(model_cfg, device, run.seed, requires_grad=False, initial_state=initial_state)
    assert_alopex_gradient_free(model)
    state = ParamAlopexState(model, spec, seed=run.seed)
    train_gen = torch.Generator().manual_seed(run.seed + 5100)
    history: List[Dict[str, Any]] = [
        _base_history_row(spec.name, spec.optimizer, model, text_data, run, epoch=0)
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
        batch_metrics = []
        for _ in range(run.steps_per_epoch):
            x, y = make_batch(text_data.train_data, run.batch_size, run.seq_len, device, train_gen)
            batch_metrics.append(alopex_param_train_step(model, state, x, y, spec))

        row: Dict[str, Any] = {"method": spec.name, "optimizer": spec.optimizer, "epoch": epoch}
        for key in batch_metrics[0]:
            row[key] = float(np.mean([bm[key] for bm in batch_metrics]))
        if epoch % run.eval_every == 0 or epoch == run.epochs:
            train_ev = evaluate_lm(model, text_data.train_data, run, seed=run.seed + 1200 + epoch)
            val_ev = evaluate_lm(model, text_data.val_data, run, seed=run.seed + 2200 + epoch)
            row.update({
                "train_loss": train_ev["loss"],
                "train_bpc": train_ev["bpc"],
                "train_ppl": train_ev["ppl"],
                "val_loss": val_ev["loss"],
                "val_bpc": val_ev["bpc"],
                "val_ppl": val_ev["ppl"],
            })
            if val_ev["loss"] < best["val_loss"]:
                best.update({
                    "epoch": epoch,
                    "val_loss": val_ev["loss"],
                    "val_bpc": val_ev["bpc"],
                    "state_dict": clone_cpu_state_dict(model),
                })
        row["epoch_runtime_sec"] = time.time() - epoch_t0
        row["elapsed_sec"] = time.time() - t0
        history.append(row)
        print(
            f"[{spec.name}] epoch={epoch:03d} "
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


def _base_history_row(
    method: str,
    optimizer: str,
    model: CharRNN,
    text_data: TextData,
    run: RunConfig,
    epoch: int = 0,
) -> Dict[str, Any]:
    train_ev = evaluate_lm(model, text_data.train_data, run, seed=run.seed + 1200 + epoch)
    val_ev = evaluate_lm(model, text_data.val_data, run, seed=run.seed + 2200 + epoch)
    return {
        "method": method,
        "optimizer": optimizer,
        "epoch": epoch,
        "train_loss": train_ev["loss"],
        "train_bpc": train_ev["bpc"],
        "train_ppl": train_ev["ppl"],
        "val_loss": val_ev["loss"],
        "val_bpc": val_ev["bpc"],
        "val_ppl": val_ev["ppl"],
        "elapsed_sec": 0.0,
        "initial_row": epoch == 0,
    }


def make_common_initial_state(model_cfg: CharRNNConfig, run: RunConfig) -> Dict[str, torch.Tensor]:
    model = make_model(model_cfg, torch.device(run.device), run.seed, requires_grad=False)
    return clone_cpu_state_dict(model)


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
    alopex_spec: ParamAlopexSpec,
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
    path = results_dir / f"alopex_v54_char_rnn_param_correlative_{timestamp}.json"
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
    alopex_spec: Optional[ParamAlopexSpec] = None,
    adamw_spec: Optional[AdamWSpec] = None,
) -> Dict[str, Any]:
    run = run or RunConfig(epochs=1, steps_per_epoch=4, eval_batches=2, batch_size=8, seq_len=24)
    alopex_spec = alopex_spec or ParamAlopexSpec(n_pairs=16)
    adamw_spec = adamw_spec or AdamWSpec()
    model_cfg = CharRNNConfig(vocab_size=text_data.vocab_size, hidden_dim=32)
    initial_state = make_common_initial_state(model_cfg, run)
    alopex = train_alopex_param_char_rnn(initial_state, model_cfg, text_data, run, alopex_spec)
    adamw = train_adamw_char_rnn(initial_state, model_cfg, text_data, run, adamw_spec)
    return {
        "model_config": model_cfg,
        "run_config": run,
        "results": [alopex, adamw],
        "summary_rows": [summarize_result(alopex), summarize_result(adamw)],
    }


def run_tiny_alopex_overfit_check() -> Dict[str, Any]:
    synthetic = ("abc abc abc abc\n" * 256)
    text_data = build_text_data(synthetic, train_frac=0.80)
    run = RunConfig(
        seed=31,
        device="cuda" if torch.cuda.is_available() else "cpu",
        batch_size=8,
        seq_len=12,
        epochs=3,
        steps_per_epoch=20,
        eval_batches=8,
        sample_len=40,
    )
    spec = ParamAlopexSpec(
        n_pairs=16,
        lr_recurrent=2e-3,
        lr_head=2e-3,
        sigma_rel=0.02,
        sigma_rel_final=0.005,
        schedule_horizon_epochs=3,
    )
    model_cfg = CharRNNConfig(vocab_size=text_data.vocab_size, hidden_dim=16)
    initial_state = make_common_initial_state(model_cfg, run)
    result = train_alopex_param_char_rnn(initial_state, model_cfg, text_data, run, spec)
    initial_train = float(result["history"][0]["train_loss"])
    final_train = float(result["history"][-1]["train_loss"])
    initial_val = float(result["history"][0]["val_loss"])
    final_val = float(result["history"][-1]["val_loss"])
    if not (final_train < initial_train and final_val < initial_val):
        raise AssertionError(
            "Tiny parameter-Alopex overfit check did not improve: "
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
        seed=17,
        device="cuda" if torch.cuda.is_available() else "cpu",
        batch_size=4,
        seq_len=12,
        epochs=1,
        steps_per_epoch=1,
        eval_batches=2,
        sample_len=40,
    )
    spec = ParamAlopexSpec(n_pairs=8, lr_recurrent=2e-3, lr_head=2e-3)
    model_cfg = CharRNNConfig(vocab_size=text_data.vocab_size, hidden_dim=16)
    initial_state = make_common_initial_state(model_cfg, run)
    device = torch.device(run.device)
    model = make_model(model_cfg, device, run.seed, requires_grad=False, initial_state=initial_state)
    state = ParamAlopexState(model, spec, seed=run.seed)
    gen = torch.Generator().manual_seed(run.seed + 1)
    x, y = make_batch(text_data.train_data, run.batch_size, run.seq_len, device, gen)
    before = clone_cpu_state_dict(model)
    metrics = alopex_param_train_step(model, state, x, y, spec)
    after = clone_cpu_state_dict(model)
    changed = {name: not torch.allclose(before[name], after[name]) for name in before}
    if not all(changed.values()):
        raise AssertionError(f"Expected all Alopex tensors to change, got {changed}")
    assert_alopex_gradient_free(model)
    for key in ("coeff_abs_mean", "coeff_snr", "signal_rms_W_ih", "signal_rms_W_hh", "signal_rms_W_out"):
        val = metrics[key]
        if not math.isfinite(val) or val <= 0.0:
            raise AssertionError(f"Expected positive finite {key}, got {val}")

    short = run_short_comparison(
        text_data,
        run=RunConfig(
            seed=19,
            device=run.device,
            batch_size=4,
            seq_len=12,
            epochs=1,
            steps_per_epoch=2,
            eval_batches=2,
            sample_len=40,
        ),
        alopex_spec=ParamAlopexSpec(n_pairs=8, lr_recurrent=2e-3, lr_head=2e-3),
        adamw_spec=AdamWSpec(lr=2e-3),
    )
    overfit = run_tiny_alopex_overfit_check()
    return {
        "one_step_metrics": metrics,
        "changed": changed,
        "short_summary_rows": short["summary_rows"],
        "overfit_check": overfit,
    }


if __name__ == "__main__":
    out = run_smoke_tests()
    print(json.dumps(json_ready(out), indent=2))
