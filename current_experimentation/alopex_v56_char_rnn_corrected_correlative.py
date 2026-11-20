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
from alopex_v55_char_rnn_fast_correlative import (
    BLOCK_PARAMS,
    FastParamAlopexSpec,
    FastParamAlopexState,
    _block_for_step,
    _lr_for_block,
    _sigma_rel_for_block,
    curriculum_seq_len,
    fused_candidate_losses,
)


@dataclass(frozen=True)
class CorrectedParamAlopexSpec(FastParamAlopexSpec):
    """v55 with a coherent SPSA estimator and measured short-run defaults."""

    name: str = "ALOPEX-v56-corrected-block-correlative-rnn"
    optimizer: str = "correlative_corrected_block_forward_only"
    adaptive_k: bool = False
    coeff_mode: str = "raw"
    n_pairs_min: int = 64
    n_pairs_mid: int = 64
    n_pairs_max: int = 64
    pair_chunk: int = 64
    # Six-epoch v55 runs were still improving when the old schedule had already
    # reduced LR by 4x.  This is effectively constant over the short benchmark.
    schedule_horizon_epochs: int = 1000
    curriculum_seq_lens: str = "24,48"
    # Head/input benefit from 16x the v55 rates, while recurrent learning is
    # already constraint-bound at 12x.  This split beat all-12x at every epoch.
    lr_head: float = 3.84e-2
    lr_input: float = 2.56e-2
    lr_recurrent: float = 9.6e-3


class CorrectedParamAlopexState(FastParamAlopexState):
    def __init__(self, model: CharRNN, spec: CorrectedParamAlopexSpec, seed: int):
        super().__init__(model, spec, seed)
        self.recurrent_projection_steps = 0
        self.recurrent_clip_steps = 0
        self.recurrent_log_scale_sum = 0.0


@torch.no_grad()
def activation_vector_norms(model: CharRNN, x: torch.Tensor) -> Tuple[float, float]:
    """Typical vector norms used to match bias and matrix effects in function space."""

    batch, steps = x.shape
    h = torch.zeros(batch, model.cfg.hidden_dim, device=x.device, dtype=model.W_ih.dtype)
    h_values: List[torch.Tensor] = []
    h_prev_values: List[torch.Tensor] = []
    for t in range(steps):
        h_prev_values.append(h)
        input_term = model.W_ih[:, x[:, t]].T
        h = torch.tanh(input_term + h @ model.W_hh.T + model.b_h)
        h_values.append(h)
    h_seq = torch.stack(h_values, dim=1).float()
    h_prev_seq = torch.stack(h_prev_values, dim=1).float()
    return (
        float(h_seq.square().sum(dim=-1).mean().sqrt().item()),
        float(h_prev_seq.square().sum(dim=-1).mean().sqrt().item()),
    )


@torch.no_grad()
def corrected_parameter_scales(
    model: CharRNN,
    state: CorrectedParamAlopexState,
    spec: CorrectedParamAlopexSpec,
    block: str,
    sigma_scale_t: float,
    x: torch.Tensor,
) -> Dict[str, float]:
    sigma_rel = _sigma_rel_for_block(spec, block) * sigma_scale_t
    matrix_name = {"head": "W_out", "input": "W_ih", "recurrent": "W_hh"}[block]
    matrix = getattr(model, matrix_name)
    matrix_rms = float(matrix.float().square().mean().sqrt().item())
    matrix_scale = max(spec.sigma_min, sigma_rel * max(matrix_rms, spec.sigma_min))
    scales = {matrix_name: matrix_scale}

    if block in {"head", "recurrent"}:
        h_norm, h_prev_norm = activation_vector_norms(model, x)
        vector_norm = h_norm if block == "head" else h_prev_norm
        bias_name = "b_out" if block == "head" else "b_h"
        # A rank-1 matrix perturbation changes its output by sigma * <d, h>.
        # Matching the independent bias perturbation to RMS(||h||) prevents a
        # tiny bias sigma from amplifying matrix cross-terms by sigma_W/sigma_b.
        scales[bias_name] = max(spec.sigma_min, matrix_scale * max(1.0, vector_norm))
    return scales


@torch.no_grad()
def make_corrected_block_direction_batch(
    model: CharRNN,
    state: CorrectedParamAlopexState,
    rows: torch.Tensor,
    block: str,
) -> Dict[str, torch.Tensor]:
    hidden = model.cfg.hidden_dim
    vocab = model.cfg.vocab_size
    dtype = model.W_ih.dtype
    device = state.device
    k = int(rows.numel())
    h_out = state.hadamard[rows % hidden].to(dtype=dtype)

    # Joint independent probes maximize measured full-block cosine per pair.
    # A disjoint matrix/bias allocation gives cleaner bias credit but spends
    # part of K on the low-dimensional bias; keep that as a separate arm.
    if block == "head":
        weight_sign = rademacher((k, vocab), device, dtype, state.gen)
        return {
            "W_out": weight_sign[:, :, None] * h_out[:, None, :],
            # This must not reuse weight_sign: Hadamard column zero is all +1.
            "b_out": rademacher((k, vocab), device, dtype, state.gen),
        }
    if block == "input":
        x_sign = rademacher((k, vocab), device, dtype, state.gen)
        return {"W_ih": h_out[:, :, None] * x_sign[:, None, :]}
    if block == "recurrent":
        h_in_rows = torch.randint(0, hidden, (k,), device=device, generator=state.gen)
        h_in = state.hadamard[h_in_rows].to(dtype=dtype)
        # A scalar sign removes the deterministic DC mean of the outer product.
        outer_sign = rademacher((k, 1, 1), device, dtype, state.gen)
        return {
            "W_hh": outer_sign * h_out[:, :, None] * h_in[:, None, :],
            "b_h": rademacher((k, hidden), device, dtype, state.gen),
        }
    raise ValueError(f"Unknown Alopex block: {block}")


def _coefficient_stats(coeff: torch.Tensor) -> Dict[str, float]:
    coeff = coeff.detach().float()
    std = coeff.std(unbiased=False)
    return {
        "coeff_mean": float(coeff.mean().item()),
        "coeff_abs_mean": float(coeff.abs().mean().item()),
        # This describes coefficient shape; it is deliberately not called SNR.
        "coeff_abs_to_std": float((coeff.abs().mean() / (std + 1e-12)).item()),
        "positive_fraction": float((coeff > 0).float().mean().item()),
    }


@torch.no_grad()
def estimate_corrected_block_signal(
    model: CharRNN,
    state: CorrectedParamAlopexState,
    x: torch.Tensor,
    y: torch.Tensor,
    spec: CorrectedParamAlopexSpec,
    block: str,
    scales: Dict[str, float],
) -> Dict[str, Any]:
    if spec.coeff_mode != "raw":
        raise ValueError("v56 uses raw central differences; normalized modes need a separate LR tuning")

    hidden = model.cfg.hidden_dim
    requested_k = int(spec.n_pairs_max)
    k_total = min(requested_k, hidden)
    pair_chunk = max(1, min(int(spec.pair_chunk), k_total))
    rows = torch.randperm(hidden, device=state.device, generator=state.gen)[:k_total]
    directions = make_corrected_block_direction_batch(model, state, rows, block)
    signals = {name: torch.zeros_like(getattr(model, name)) for name in BLOCK_PARAMS[block]}
    coeff_chunks: List[torch.Tensor] = []
    plus_loss_sum = 0.0
    minus_loss_sum = 0.0

    for start in range(0, k_total, pair_chunk):
        stop = min(k_total, start + pair_chunk)
        direction_chunk = {name: value[start:stop] for name, value in directions.items()}
        plus, minus = fused_candidate_losses(model, x, y, direction_chunk, scales, spec)
        coeff = minus - plus
        coeff_chunks.append(coeff.detach())
        plus_loss_sum += float(plus.sum().item())
        minus_loss_sum += float(minus.sum().item())
        for name, direction in direction_chunk.items():
            view = (coeff.shape[0],) + (1,) * (direction.ndim - 1)
            signals[name].add_((direction * coeff.reshape(view)).sum(dim=0))

    # Raw antithetic SPSA descent signal: (L_minus - L_plus) d / (2 sigma K).
    for name in signals:
        signals[name].div_(2.0 * scales[name] * max(1, k_total))

    coeff_all = torch.cat(coeff_chunks)
    return {
        "signals": signals,
        "requested_k": float(requested_k),
        "effective_k": float(k_total),
        "loss_plus_mean": plus_loss_sum / max(1, k_total),
        "loss_minus_mean": minus_loss_sum / max(1, k_total),
        **_coefficient_stats(coeff_all),
    }


@torch.no_grad()
def constrain_recurrent_with_state(
    model: CharRNN,
    state: CorrectedParamAlopexState,
    spec: CorrectedParamAlopexSpec,
) -> Dict[str, float]:
    """Project W_hh and expose recurrent-only constraint diagnostics."""

    weight = model.W_hh
    projection_scale = 1.0
    rms = weight.float().square().mean().sqrt()
    if float(rms.item()) > spec.recurrent_rms_max:
        scale = float((spec.recurrent_rms_max / (rms + 1e-12)).item())
        weight.mul_(scale)
        projection_scale *= scale

    u = state.spectral_u
    for _ in range(max(1, spec.spectral_power_iters)):
        v = weight.T @ u
        v.div_(v.norm() + 1e-12)
        u = weight @ v
        u.div_(u.norm() + 1e-12)
    sigma = torch.dot(u, weight @ v).abs()
    if float(sigma.item()) > spec.spectral_radius_target:
        scale = float((spec.spectral_radius_target / (sigma + 1e-12)).item())
        weight.mul_(scale)
        projection_scale *= scale
        sigma = torch.tensor(spec.spectral_radius_target, device=weight.device)
    state.spectral_u = u.detach()

    state.recurrent_projection_steps += 1
    if projection_scale < 1.0:
        state.recurrent_clip_steps += 1
    state.recurrent_log_scale_sum += math.log(max(projection_scale, 1e-30))
    return {
        "W_hh_rms": float(weight.float().square().mean().sqrt().item()),
        "W_hh_spectral_est": float(sigma.item()),
        "recurrent_projection_scale": float(projection_scale),
        "recurrent_clip_fraction": float(state.recurrent_clip_steps / state.recurrent_projection_steps),
        "recurrent_projection_geomean": float(math.exp(state.recurrent_log_scale_sum / state.recurrent_projection_steps)),
    }


@torch.no_grad()
def corrected_train_step(
    model: CharRNN,
    state: CorrectedParamAlopexState,
    x: torch.Tensor,
    y: torch.Tensor,
    spec: CorrectedParamAlopexSpec,
    epoch: int,
    forced_block: Optional[str] = None,
) -> Dict[str, float]:
    model.eval()
    assert_alopex_gradient_free(model)
    block = forced_block or _block_for_step(spec, epoch, state.global_step)
    state.global_step += 1
    sigma_scale_t, lr_scale_t = state.schedules()
    scales = corrected_parameter_scales(model, state, spec, block, sigma_scale_t, x)
    estimate = estimate_corrected_block_signal(model, state, x, y, spec, block, scales)
    lr = _lr_for_block(spec, block, lr_scale_t)
    for name, signal in estimate["signals"].items():
        state.slots[name].step(getattr(model, name), signal, lr, spec)

    recurrent_stats = {
        "W_hh_rms": float(model.W_hh.float().square().mean().sqrt().item()),
        "W_hh_spectral_est": float("nan"),
        "recurrent_projection_scale": float("nan"),
        "recurrent_clip_fraction": float("nan"),
        "recurrent_projection_geomean": float("nan"),
    }
    if block == "recurrent":
        recurrent_stats = constrain_recurrent_with_state(model, state, spec)
    assert_alopex_gradient_free(model)
    return {
        "block_id": float({"head": 0, "input": 1, "recurrent": 2}[block]),
        "requested_k": estimate["requested_k"],
        "effective_k": estimate["effective_k"],
        "loss_plus_mean": estimate["loss_plus_mean"],
        "loss_minus_mean": estimate["loss_minus_mean"],
        "coeff_mean": estimate["coeff_mean"],
        "coeff_abs_mean": estimate["coeff_abs_mean"],
        "coeff_abs_to_std": estimate["coeff_abs_to_std"],
        "positive_fraction": estimate["positive_fraction"],
        "lr": float(lr),
        "lr_scale_t": float(lr_scale_t),
        # Head/recurrent function-space scaling performs one additional base
        # recurrence.  Count it even though it omits the output projection.
        "logical_forward_evals": float(2 * int(estimate["effective_k"]) + (block != "input")),
        **{f"sigma_{name}": float(scale) for name, scale in scales.items()},
        **{
            f"signal_rms_{name}": float(signal.float().square().mean().sqrt().item())
            for name, signal in estimate["signals"].items()
        },
        **recurrent_stats,
    }


def _fixed_eval_row(model: CharRNN, data: TextData, run: RunConfig) -> Dict[str, float]:
    train = evaluate_lm(model, data.train_data, run, seed=run.seed + 1200)
    val = evaluate_lm(model, data.val_data, run, seed=run.seed + 2200)
    return {
        "train_loss": train["loss"],
        "train_bpc": train["bpc"],
        "train_ppl": train["ppl"],
        "val_loss": val["loss"],
        "val_bpc": val["bpc"],
        "val_ppl": val["ppl"],
    }


def _mean_metric(rows: List[Dict[str, float]], key: str) -> float:
    values = [float(row[key]) for row in rows if key in row and math.isfinite(float(row[key]))]
    return float(np.mean(values)) if values else float("nan")


def train_corrected_alopex(
    initial_state: Dict[str, torch.Tensor],
    model_cfg: CharRNNConfig,
    data: TextData,
    run: RunConfig,
    spec: CorrectedParamAlopexSpec,
) -> Dict[str, Any]:
    set_seed(run.seed)
    device = torch.device(run.device)
    model = make_model(model_cfg, device, run.seed, requires_grad=False, initial_state=initial_state)
    state = CorrectedParamAlopexState(model, spec, run.seed)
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
    t0 = time.time()
    cumulative_forward_evals = 0.0
    cumulative_candidate_tokens = 0.0

    for epoch in range(1, run.epochs + 1):
        epoch_t0 = time.time()
        horizon = max(1, int(spec.schedule_horizon_epochs) - 1)
        state.progress = min(1.0, (epoch - 1) / horizon)
        seq_len_t = curriculum_seq_len(run, spec, epoch)
        batch_metrics = []
        for _ in range(run.steps_per_epoch):
            x, y = make_batch(data.train_data, run.batch_size, seq_len_t, device, train_gen)
            batch_metrics.append(corrected_train_step(model, state, x, y, spec, epoch))
        row: Dict[str, Any] = {
            "method": spec.name,
            "optimizer": spec.optimizer,
            "epoch": epoch,
            "seq_len_train": seq_len_t,
        }
        for key in sorted({key for batch in batch_metrics for key in batch}):
            row[key] = _mean_metric(batch_metrics, key)
        row.update(_fixed_eval_row(model, data, run))
        if row["val_loss"] < best["val_loss"]:
            best.update({"epoch": epoch, "val_loss": row["val_loss"], "val_bpc": row["val_bpc"], "state_dict": clone_cpu_state_dict(model)})
        epoch_forward_evals = float(run.steps_per_epoch * row["logical_forward_evals"])
        epoch_candidate_tokens = float(epoch_forward_evals * run.batch_size * seq_len_t)
        cumulative_forward_evals += epoch_forward_evals
        cumulative_candidate_tokens += epoch_candidate_tokens
        row["logical_forward_evals_epoch"] = epoch_forward_evals
        row["logical_forward_evals_cumulative"] = cumulative_forward_evals
        row["logical_candidate_tokens_epoch"] = epoch_candidate_tokens
        row["logical_candidate_tokens_cumulative"] = cumulative_candidate_tokens
        row["epoch_runtime_sec"] = time.time() - epoch_t0
        row["elapsed_sec"] = time.time() - t0
        history.append(row)
        print(f"[{spec.name}] epoch={epoch:03d} seq={seq_len_t} val_bpc={row['val_bpc']:.3f} best={best['val_bpc']:.3f}@{best['epoch']} K={row['effective_k']:.0f}")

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


def save_result(
    result: Dict[str, Any],
    run: RunConfig,
    model_cfg: CharRNNConfig,
    spec: CorrectedParamAlopexSpec,
    data: TextData,
    base: Path,
) -> Path:
    results_dir = Path(run.results_dir)
    if not results_dir.is_absolute():
        results_dir = base / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    path = results_dir / f"alopex_v56_char_rnn_corrected_correlative_{timestamp}.json"
    stripped = {key: value for key, value in result.items() if key not in {"model", "final_model"}}
    payload = {
        "timestamp": timestamp,
        "run_config": asdict(run),
        "model_config": asdict(model_cfg),
        "optimizer_spec": asdict(spec),
        "vocab_size": data.vocab_size,
        "summary_rows": [summarize(result)],
        "histories": [stripped],
    }
    path.write_text(json.dumps(json_ready(payload), indent=2), encoding="utf-8")
    return path


def gradient_alignment_report(device: str) -> Dict[str, Dict[str, float]]:
    text = ("abc cab bca\n" * 512)
    data = build_text_data(text, train_frac=0.8)
    cfg = CharRNNConfig(data.vocab_size, hidden_dim=16)
    model = make_model(cfg, torch.device(device), seed=71, requires_grad=True)
    gen = torch.Generator().manual_seed(72)
    x, y = make_batch(data.train_data, 64, 12, torch.device(device), gen)
    loss = sequence_loss_per_sample(model(x), y, 0.02).mean()
    loss.backward()
    descent = {name: -param.grad.detach().clone() for name, param in model.named_parameters()}
    for param in model.parameters():
        param.grad = None
    model.set_requires_grad(False)
    assert_alopex_gradient_free(model)
    spec = CorrectedParamAlopexSpec(n_pairs_min=16, n_pairs_mid=16, n_pairs_max=16, pair_chunk=1)
    report: Dict[str, Dict[str, float]] = {}
    for block in ("head", "input", "recurrent"):
        mean_signals = {name: torch.zeros_like(descent[name]) for name in BLOCK_PARAMS[block]}
        for seed in range(8):
            state = CorrectedParamAlopexState(model, spec, 900 + seed)
            scales = corrected_parameter_scales(model, state, spec, block, 1.0, x)
            estimate = estimate_corrected_block_signal(model, state, x, y, spec, block, scales)
            for name, signal in estimate["signals"].items():
                mean_signals[name].add_(signal, alpha=1.0 / 8.0)
        block_report: Dict[str, float] = {}
        for name, signal in mean_signals.items():
            target = descent[name]
            cosine = torch.nn.functional.cosine_similarity(signal.flatten(), target.flatten(), dim=0)
            gain = (signal * target).sum() / (target.square().sum() + 1e-12)
            relative_error = (signal - target).norm() / (target.norm() + 1e-12)
            block_report[f"{name}_cosine"] = float(cosine.item())
            block_report[f"{name}_gain"] = float(gain.item())
            block_report[f"{name}_relative_error"] = float(relative_error.item())
        report[block] = block_report
    return report


def run_smoke_tests() -> Dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    alignment = gradient_alignment_report(device)
    for block, values in alignment.items():
        cosines = [value for key, value in values.items() if key.endswith("_cosine")]
        gains = [value for key, value in values.items() if key.endswith("_gain")]
        if not all(math.isfinite(value) and value > 0.40 for value in cosines):
            raise AssertionError(f"Expected aggregate cosine > 0.40 for {block}, got {values}")
        if not all(math.isfinite(value) and 0.50 < value < 1.50 for value in gains):
            raise AssertionError(f"Expected estimator gain near one for {block}, got {values}")

    text = ("abc abc cab bca\n" * 256)
    data = build_text_data(text, train_frac=0.8)
    run = RunConfig(seed=81, device=device, batch_size=8, seq_len=12, epochs=2, steps_per_epoch=12, eval_batches=4, sample_len=32)
    cfg = CharRNNConfig(data.vocab_size, hidden_dim=16)
    initial_model = make_model(cfg, torch.device(device), run.seed, requires_grad=False)
    initial = clone_cpu_state_dict(initial_model)
    spec = CorrectedParamAlopexSpec(
        n_pairs_min=16,
        n_pairs_mid=16,
        n_pairs_max=16,
        pair_chunk=4,
        curriculum_seq_lens="12",
        lr_head=4e-3,
        lr_input=3e-3,
        lr_recurrent=1.5e-3,
    )
    result = train_corrected_alopex(initial, cfg, data, run, spec)
    if result["history"][-1]["val_loss"] >= result["history"][0]["val_loss"]:
        raise AssertionError("v56 synthetic training did not improve fixed-window validation loss")
    return {"alignment": alignment, "summary": summarize(result)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Corrected forward-only correlative char-RNN experiment")
    parser.add_argument("--mode", choices=("smoke", "benchmark"), default="smoke")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--steps-per-epoch", type=int, default=80)
    parser.add_argument("--lr-multiplier", type=float, default=1.0, help="Multiplier on v56's tuned blockwise base rates")
    parser.add_argument("--head-lr-multiplier", type=float, default=1.0)
    parser.add_argument("--input-lr-multiplier", type=float, default=1.0)
    parser.add_argument("--recurrent-lr-multiplier", type=float, default=1.0)
    args = parser.parse_args()
    if args.mode == "smoke":
        print(json.dumps(json_ready(run_smoke_tests()), indent=2))
        return

    base = Path(__file__).resolve().parent
    run = RunConfig(seed=1523, device="cuda" if torch.cuda.is_available() else "cpu", batch_size=32, seq_len=48, epochs=args.epochs, steps_per_epoch=args.steps_per_epoch, eval_batches=16, sample_len=300)
    data = load_tiny_shakespeare(run, base)
    cfg = CharRNNConfig(data.vocab_size, hidden_dim=64)
    multiplier = args.lr_multiplier
    spec = CorrectedParamAlopexSpec(
        lr_head=CorrectedParamAlopexSpec.lr_head * multiplier * args.head_lr_multiplier,
        lr_input=CorrectedParamAlopexSpec.lr_input * multiplier * args.input_lr_multiplier,
        lr_recurrent=CorrectedParamAlopexSpec.lr_recurrent * multiplier * args.recurrent_lr_multiplier,
    )
    initial_model = make_model(cfg, torch.device(run.device), run.seed, requires_grad=False)
    result = train_corrected_alopex(clone_cpu_state_dict(initial_model), cfg, data, run, spec)
    path = save_result(result, run, cfg, spec, data, base)
    print(json.dumps({"summary": summarize(result), "result_path": str(path)}, indent=2))


if __name__ == "__main__":
    main()
