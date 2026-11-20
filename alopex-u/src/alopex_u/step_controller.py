"""End-to-end experiment controller used by scripts and mirrored into notebooks."""

from __future__ import annotations

import time
from collections.abc import Iterable

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from .base_direction import AdamWDirection, MuonDirection
from .correlation_memory import CoefficientMemory, memoryless_normalize
from .experiment_support import FlatFunctionalModel, HiddenObjective, TinyMLP, load_mnist_tensors, resolve_device
from .gap_geometry import cosine, decompose_gap
from .probe_basis import structured_probe_basis, unit
from .protocol import ExperimentConfig, METHODS
from .residual_estimator import paired_residual_coefficients, reconstruct_gap, total_directional_coefficients
from .verifier_gate import verifier_gate


def _batch_indices(size: int, batch_size: int, generator: torch.Generator) -> Tensor:
    return torch.randint(0, size, (batch_size,), generator=generator, device="cpu")


def _optimizer(config: ExperimentConfig, adapter: FlatFunctionalModel, device: torch.device):
    dtype = next(adapter.model.parameters()).dtype
    if config.optimizer == "adamw":
        return AdamWDirection(
            sum(adapter.sizes), lr=config.lr, weight_decay=config.weight_decay, device=device, dtype=dtype
        )
    if config.optimizer == "muon":
        return MuonDirection(
            adapter.shapes, lr=config.lr, weight_decay=config.weight_decay, device=device, dtype=dtype
        )
    raise ValueError(f"Unknown base optimizer: {config.optimizer}")


def _scaled_gap(raw: Tensor, base_delta: Tensor, ratio: float) -> Tensor:
    if raw.norm() <= 1e-12 or base_delta.norm() <= 1e-12:
        return torch.zeros_like(raw)
    return raw / raw.norm() * (ratio * base_delta.norm())


def _waste_forward_budget(
    hidden: HiddenObjective,
    theta: Tensor,
    inputs: Tensor,
    labels: Tensor,
    count: int,
) -> None:
    with torch.no_grad():
        for _ in range(count):
            hidden.components(theta, inputs, labels, observed=True)


def run_method(
    method: str,
    seed: int,
    config: ExperimentConfig,
    data: tuple[Tensor, ...],
) -> pd.DataFrame:
    """Run one method from a common initialization and batch schedule."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}")
    if method == "adamw_full" and config.regime == "nondifferentiable":
        return pd.DataFrame()

    device = data[0].device
    torch.manual_seed(seed)
    model = TinyMLP(config.hidden_width).to(device)
    adapter = FlatFunctionalModel(model)
    theta = adapter.flatten().to(device)
    schedule = torch.Generator().manual_seed(seed + 1_337)
    probe_generator = torch.Generator().manual_seed(seed + 8_111)
    calibration_ids = _batch_indices(len(data[0]), min(512, len(data[0])), schedule)
    calibration_x, calibration_y = data[0][calibration_ids], data[1][calibration_ids]
    calibration_theta = theta.detach().requires_grad_(True)
    calibration_logits, _ = adapter.forward(calibration_theta, calibration_x)
    calibration_loss = torch.nn.functional.cross_entropy(calibration_logits, calibration_y)
    known_at_start = torch.autograd.grad(calibration_loss, calibration_theta)[0].detach()
    hidden = HiddenObjective(
        adapter, theta, calibration_x, calibration_y, known_at_start, config, seed
    )
    base_optimizer = _optimizer(config, adapter, device)
    memory = CoefficientMemory(
        config.probes,
        rho=config.memory_rho,
        beta=config.uncertainty_beta,
        delta=config.memory_delta,
        device=device,
        dtype=theta.dtype,
    )
    recent_successes: list[Tensor] = []
    active_mask = torch.ones_like(theta)
    if config.optimizer == "muon":
        active_mask.zero_()
        start = 0
        for shape, size in zip(adapter.shapes, adapter.sizes):
            if len(shape) == 2:
                active_mask[start : start + size] = 1.0
            start += size
    rows: list[dict[str, float | int | str | bool]] = []
    algorithm_forwards = 0
    diagnostic_forwards = 0
    accepted_count = 0
    start_time = time.perf_counter()
    display_method = (
        method.replace("adamw_", "muon_", 1)
        if config.optimizer == "muon" and method.startswith("adamw_")
        else method
    )

    for step in range(config.steps):
        train_ids = _batch_indices(len(data[0]), config.batch_size, schedule)
        verify_ids = _batch_indices(len(data[0]), config.verify_batch_size, schedule)
        batch_x, batch_y = data[0][train_ids], data[1][train_ids]
        verify_x, verify_y = data[0][verify_ids], data[1][verify_ids]
        known_gradient, _ = hidden.known_gradient(theta, batch_x, batch_y)
        algorithm_forwards += 1
        exact_gap = hidden.exact_gap_gradient(theta, batch_x, batch_y)
        if exact_gap is not None:
            gap_forward = int(config.regime != "null")
            if method == "adamw_full":
                algorithm_forwards += gap_forward
            else:
                diagnostic_forwards += gap_forward

        if method == "adamw_full":
            assert exact_gap is not None
            base_delta = base_optimizer.propose(theta, known_gradient + exact_gap)
        else:
            base_delta = base_optimizer.propose(theta, known_gradient)
        base_theta = theta + base_delta
        chosen_theta = base_theta
        accepted = False
        observed_improvement = float("nan")
        known_damage = float("nan")
        gap_estimate = torch.zeros_like(theta)
        gap_delta = torch.zeros_like(theta)
        residual_snr = float("nan")
        predicted_improvement = float("nan")

        is_u = method in {"adamw_memoryless_gap", "adamw_u_no_gate", "adamw_u"}
        if is_u or method == "pure_bia":
            basis = structured_probe_basis(
                known_gradient,
                base_optimizer.m if hasattr(base_optimizer, "m") else known_gradient,
                config.probes,
                probe_generator,
                recent_successes,
                active_mask,
            )

            def paired_evaluator(candidate: Tensor) -> tuple[Tensor, Tensor]:
                known, _, complete = hidden.components(candidate, batch_x, batch_y, observed=True)
                return complete, known

            if method == "pure_bia":
                coefficients, used = total_directional_coefficients(
                    theta,
                    basis,
                    config.epsilon,
                    lambda candidate: hidden.components(
                        candidate, batch_x, batch_y, observed=True
                    )[2],
                )
                normalized = memory.update(coefficients)
                gap_estimate = reconstruct_gap(basis, coefficients) * active_mask
                gap_delta = _scaled_gap(-(basis @ normalized), base_delta, 1.0)
                chosen_theta = theta + gap_delta
                accepted = True
            else:
                coefficients, used = paired_residual_coefficients(
                    theta, basis, config.epsilon, paired_evaluator
                )
                gap_estimate = reconstruct_gap(basis, coefficients) * active_mask
                normalized = (
                    memoryless_normalize(coefficients, config.memory_delta)
                    if method == "adamw_memoryless_gap"
                    else memory.update(coefficients)
                )
                gap_delta = _scaled_gap(
                    -(basis @ normalized), base_delta, config.max_gap_base_ratio
                )
                candidate_theta = base_theta + config.gap_alpha * gap_delta
                predicted_improvement = float(
                    (-torch.dot(gap_estimate, config.gap_alpha * gap_delta)).item()
                )
                with torch.no_grad():
                    base_known, _, base_complete = hidden.components(
                        base_theta, verify_x, verify_y, observed=True
                    )
                    candidate_known, _, candidate_complete = hidden.components(
                        candidate_theta, verify_x, verify_y, observed=True
                    )
                used += 2
                decision = verifier_gate(
                    float(candidate_complete.item()),
                    float(base_complete.item()),
                    float(candidate_known.item()),
                    float(base_known.item()),
                    margin=config.gate_margin,
                    known_tolerance=config.known_tolerance,
                )
                accepted = True if method == "adamw_u_no_gate" else decision.accepted
                observed_improvement = decision.complete_improvement
                known_damage = decision.known_damage
                chosen_theta = candidate_theta if accepted else base_theta
            algorithm_forwards += used
            residual_snr = float(
                (coefficients.abs().mean() / (coefficients.std(unbiased=False) + 1e-12)).item()
            )
        elif method == "adamw_random":
            random_direction = (
                torch.randn(theta.shape, generator=probe_generator).to(device) * active_mask
            )
            gap_delta = _scaled_gap(-random_direction, base_delta, config.max_gap_base_ratio)
            chosen_theta = base_theta + config.gap_alpha * gap_delta
            _waste_forward_budget(
                hidden, theta, batch_x, batch_y, 2 * config.probes + 2
            )
            algorithm_forwards += 2 * config.probes + 2
        elif method == "adamw_extra_forwards":
            _waste_forward_budget(
                hidden, theta, batch_x, batch_y, 2 * config.probes + 2
            )
            algorithm_forwards += 2 * config.probes + 2

        theta = chosen_theta.detach()
        if accepted:
            accepted_count += 1
            if gap_delta.norm() > 1e-12:
                recent_successes.append(unit(gap_delta.detach()))
                recent_successes = recent_successes[-max(1, config.probes // 2 - 2) :]

        if step % config.log_every == 0 or step == config.steps - 1:
            validation = hidden.evaluate(theta, data[2], data[3])
            algorithm_forwards += 1
            diagnostics = decompose_gap(base_delta, config.gap_alpha * gap_delta)
            gap_cosine = (
                cosine(gap_estimate, exact_gap * active_mask)
                if exact_gap is not None and exact_gap.norm() > 1e-12
                else float("nan")
            )
            oracle = (
                -(known_gradient + exact_gap)
                if exact_gap is not None
                else torch.full_like(theta, float("nan"))
            )
            actual_delta = theta - (base_theta - base_delta)
            rows.append(
                {
                    "regime": config.regime,
                    "optimizer": config.optimizer,
                    "method": display_method,
                    "seed": seed,
                    "step": step + 1,
                    **validation,
                    **diagnostics,
                    "gap_cosine": gap_cosine,
                    "candidate_oracle_cosine": cosine(actual_delta, oracle),
                    "accepted": accepted,
                    "acceptance_rate": accepted_count / (step + 1),
                    "false_accept": bool(config.regime == "null" and accepted),
                    "predicted_improvement": predicted_improvement,
                    "observed_improvement": observed_improvement,
                    "known_damage": known_damage,
                    "residual_snr": residual_snr,
                    "algorithm_forward_equiv": algorithm_forwards,
                    "diagnostic_forward_equiv": diagnostic_forwards,
                    "wall_seconds": time.perf_counter() - start_time,
                }
            )
    return pd.DataFrame(rows)


def run_experiment(
    config: ExperimentConfig,
    methods: Iterable[str] = METHODS,
    progress: bool = True,
) -> pd.DataFrame:
    device = resolve_device(config.device)
    data = load_mnist_tensors(config, device)
    frames: list[pd.DataFrame] = []
    methods = tuple(methods)
    for seed in config.seeds:
        for method in methods:
            if progress:
                print(f"[{config.regime}/{config.optimizer}] seed={seed} method={method}")
            frame = run_method(method, seed, config, data)
            if not frame.empty:
                frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
