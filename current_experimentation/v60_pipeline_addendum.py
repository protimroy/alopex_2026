"""Self-contained v60 experiment orchestration and vectorized BlockRTRL utilities.

This file is designed to be pasted into the v60 standalone notebook after the
model/credit-engine cells.  It intentionally imports no previous experiment
module.  The training pipeline owns the epoch boundary, so every arm is saved
atomically before another epoch or arm is started.

The small :class:`EpochRunner` protocol is the only integration boundary.  A
runner owns one model, its optimizer/forward-credit state and all RNG state.
Its ``state_dict`` must therefore be sufficient for bitwise trajectory resume.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import os
import re
import tempfile
import time
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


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
def project_block_spectral_batched_(model: torch.nn.Module, cap: float = 1.0) -> Dict[str, float]:
    """Project all recurrent blocks in one batched SVD operation."""

    if cap <= 0:
        raise ValueError("spectral cap must be positive")
    singular_max = torch.linalg.svdvals(model.W_rec.float())[..., 0]
    scale = torch.clamp(cap / singular_max.clamp_min(1e-12), max=1.0)
    model.W_rec.mul_(scale[:, None, None].to(model.W_rec))
    projected = (scale < 1.0).sum()
    # One synchronization after the batched operation, never inside time/block loops.
    return {
        "block_spectral_max_before": float(singular_max.max().cpu()),
        "block_spectral_projected": float(projected.cpu()),
    }


@torch.no_grad()
def vectorized_block_rtrl_signals(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    label_smoothing: float = 0.0,
    leaks: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float], torch.Tensor]:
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
        "batch_hard_loss": float(loss.cpu()),
        "eligibility_rms": float(torch.sqrt(trace_sq_sum / max(1, steps * parameter_count)).cpu()),
        "eligibility_abs_max": float(trace_max.cpu()),
        "eligibility_nonfinite": float(
            (~torch.isfinite(E_in)).sum().cpu()
            + (~torch.isfinite(E_rec)).sum().cpu()
            + (~torch.isfinite(E_bias)).sum().cpu()
        ),
        "backward_calls": 0.0,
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
    for row in rows:
        name = str(row.get("name", row.get("arm_uid", "")))
        match = re.search(r"temporal-dct-k(64|128|256|512)", name)
        if match and row.get("best_metric") is not None:
            points.append((int(match.group(1)), float(row["best_metric"])))
    points.sort()
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot([point[0] for point in points], [point[1] for point in points], "o-")
    axis.set(xscale="log", xlabel="Temporal decoder K", ylabel="Best validation BPC", title="Local-only control versus temporal credit K")
    axis.set_xticks((64, 128, 256, 512), labels=("64", "128", "256", "512"))
    axis.grid(alpha=0.25)
    figure.tight_layout()
    return figure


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
]
