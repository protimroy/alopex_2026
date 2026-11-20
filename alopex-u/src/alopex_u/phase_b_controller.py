"""End-to-end controller for the Phase-B compute-matched protocol.

The implementation deliberately keeps the Phase-A controller untouched.  A
Phase-B run precomputes data schedules once per seed, reconstructs a fresh
residual only at the declared probe steps, and accounts for work in examples.
Validation and exact-gradient diagnostics are measured in separate ledger
splits and therefore never move an algorithm compute checkpoint.
"""

from __future__ import annotations

import json
import platform
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd
import torch
from torch import Tensor

from .base_direction import AdamWDirection, MuonDirection
from .experiment_support import FlatFunctionalModel, resolve_device
from .gap_geometry import cosine, decompose_gap
from .phase_b_analytics import (
    PhaseBResult,
    build_inference_summary,
    materialize_budget_checkpoints,
    seed_level_summary,
)
from .phase_b_compute import (
    ComputeLedger,
    expected_baseline_compute,
    expected_overlay_compute,
)
from .phase_b_gate import ConfidenceGateDecision, confidence_gate
from .phase_b_memory import ParameterSpaceMemory
from .phase_b_protocol import (
    PHASE_B_METHODS,
    PHASE_B_PROTOCOL_ID,
    PHASE_B_SCHEMA_ID,
    PhaseBConfig,
)
from .phase_b_support import (
    DATA_PARTITION_STREAM_IDS,
    NoiseKey,
    PhaseBData,
    PhaseBObjective,
    PhaseBSchedule,
    build_phase_b_model,
    load_phase_b_mnist,
    precompute_phase_b_schedule,
)
from .probe_basis import structured_probe_basis, unit
from .residual_estimator import paired_residual_coefficients, reconstruct_gap


_OVERLAY_METHODS = {
    "alopex_u",
    "memoryless_residual",
    "alopex_u_ungated",
    "random_control",
    "shuffled_residual",
}


def phase_b_method_name(method: str, optimizer: str) -> str:
    """Return the stable persisted name for an optimizer-neutral method ID."""

    suffixes = {
        "known": "known",
        "full_gradient": "full",
        "alopex_u": "u",
        "memoryless_residual": "memoryless",
        "alopex_u_ungated": "u_ungated",
        "random_control": "random",
        "shuffled_residual": "shuffled",
    }
    try:
        suffix = suffixes[method]
    except KeyError as error:
        raise ValueError(f"Unknown Phase-B method {method!r}") from error
    return f"{optimizer}_{suffix}"


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _timed(device: torch.device, operation):
    _synchronize(device)
    started = time.perf_counter()
    value = operation()
    _synchronize(device)
    return value, time.perf_counter() - started


def _base_optimizer(
    config: PhaseBConfig,
    adapter: FlatFunctionalModel,
    device: torch.device,
    dtype: torch.dtype,
) -> AdamWDirection | MuonDirection:
    if config.optimizer == "adamw":
        return AdamWDirection(
            sum(adapter.sizes),
            lr=config.lr,
            weight_decay=config.weight_decay,
            device=device,
            dtype=dtype,
        )
    if config.optimizer == "muon":
        return MuonDirection(
            adapter.shapes,
            lr=config.lr,
            weight_decay=config.weight_decay,
            device=device,
            dtype=dtype,
        )
    raise ValueError(f"Unknown base optimizer {config.optimizer!r}")


def _optimizer_momentum(
    optimizer: AdamWDirection | MuonDirection,
    reference: Tensor,
) -> Tensor:
    if isinstance(optimizer, AdamWDirection):
        return optimizer.m
    if isinstance(optimizer, MuonDirection):
        return torch.cat([buffer.reshape(-1) for buffer in optimizer.buffers]).to(
            device=reference.device, dtype=reference.dtype
        )
    return torch.zeros_like(reference)


def _bounded_gap_correction(
    direction: Tensor,
    base_delta: Tensor,
    alpha: float,
    maximum_ratio: float,
) -> Tensor:
    """Apply the residual gain, then clip without amplifying small proposals."""

    base_norm = base_delta.norm()
    proposal = alpha * direction
    proposal_norm = proposal.norm()
    if proposal_norm <= 1e-12 or base_norm <= 1e-12:
        return torch.zeros_like(direction)
    maximum_norm = maximum_ratio * base_norm
    if proposal_norm <= maximum_norm:
        return proposal
    return proposal / proposal_norm * maximum_norm


def _nonidentity_permutation(size: int, generator: torch.Generator) -> Tensor:
    if size < 2:
        raise ValueError("a shuffled-residual control requires at least two probes")
    permutation = torch.randperm(size, generator=generator, device="cpu")
    identity = torch.arange(size)
    if torch.equal(permutation, identity):
        permutation = torch.roll(permutation, shifts=1)
    return permutation


def _json_mapping(values: Mapping[str, Any]) -> str:
    return json.dumps(dict(values), sort_keys=True, default=str)


@dataclass
class _Snapshot:
    base_step: int
    pass_equiv: float
    forward_examples: int
    backward_examples: int
    algorithm_wall_seconds: float
    probe_count: int
    gate_pass_count: int
    correction_applied_count: int
    theta: Tensor


@dataclass
class _MethodTables:
    run: dict[str, Any]
    events: list[dict[str, Any]]
    trajectory: list[dict[str, Any]]


def _paired_probe_coefficients(
    objective: PhaseBObjective,
    theta: Tensor,
    basis: Tensor,
    batch_x: Tensor,
    batch_y: Tensor,
    batch_ids: Tensor,
    *,
    seed: int,
    step: int,
    event_index: int,
    epsilon: float,
) -> tuple[Tensor, int]:
    """Use the shared estimator while assigning every noisy call a fixed key."""

    call_index = 0

    def evaluate(candidate: Tensor) -> tuple[Tensor, Tensor]:
        nonlocal call_index
        direction_index, side_index = divmod(call_index, 2)
        call_index += 1
        side = "plus" if side_index == 0 else "minus"
        losses = objective.per_example(
            candidate,
            batch_x,
            batch_y,
            observed=True,
            sample_ids=batch_ids,
            noise_key=NoiseKey(
                seed=seed,
                step=step,
                event=f"probe-{event_index}-direction-{direction_index}",
                side=side,
            ),
        )
        return losses.complete.mean(), losses.known.mean()

    coefficients, calls = paired_residual_coefficients(
        theta, basis, epsilon, evaluate
    )
    if call_index != calls:
        raise RuntimeError("paired probe evaluator call count drifted from the compute ledger")
    return coefficients, calls


def _gate_candidate(
    objective: PhaseBObjective,
    base_theta: Tensor,
    candidate_theta: Tensor,
    verify_x: Tensor,
    verify_y: Tensor,
    verify_ids: Tensor,
    *,
    seed: int,
    step: int,
    event_index: int,
    config: PhaseBConfig,
) -> ConfidenceGateDecision:
    base = objective.per_example(
        base_theta,
        verify_x,
        verify_y,
        observed=True,
        sample_ids=verify_ids,
        noise_key=NoiseKey(seed, step, f"gate-{event_index}", "base"),
    )
    candidate = objective.per_example(
        candidate_theta,
        verify_x,
        verify_y,
        observed=True,
        sample_ids=verify_ids,
        noise_key=NoiseKey(seed, step, f"gate-{event_index}", "candidate"),
    )

    # The observed call already computed the noiseless components.  Rebuilding
    # complete from them provides fresh-batch truth without a third or fourth
    # model forward, preserving the exact two-verifier-forward event budget.
    base_truth_complete = base.known + base.weighted_hidden
    candidate_truth_complete = candidate.known + candidate.weighted_hidden
    return confidence_gate(
        candidate.complete,
        base.complete,
        candidate.known,
        base.known,
        noiseless_candidate_complete=candidate_truth_complete,
        noiseless_base_complete=base_truth_complete,
        noiseless_candidate_known=candidate.known,
        noiseless_base_known=base.known,
        z=config.gate_z,
        known_tolerance=config.known_tolerance,
    )


def _event_row(
    *,
    run_id: str,
    display_method: str,
    method: str,
    seed: int,
    config: PhaseBConfig,
    event_index: int,
    step: int,
    ledger: ComputeLedger,
    coefficients: Tensor,
    estimate: Tensor,
    exact_gap: Tensor | None,
    active_mask: Tensor,
    known_gradient: Tensor,
    base_delta: Tensor,
    proposed_correction: Tensor,
    applied_correction: Tensor,
    decision: ConfidenceGateDecision,
    correction_applied: bool,
    permutation: Tensor | None,
) -> dict[str, Any]:
    full_descent = (
        None if exact_gap is None else -(known_gradient + exact_gap)
    )
    if full_descent is None:
        estimator_cosine = float("nan")
        correction_cosine = float("nan")
        proposed_total_cosine = float("nan")
        applied_total_cosine = float("nan")
        base_total_cosine = float("nan")
        oracle_useful: bool | None = None
        exact_gap_norm = float("nan")
    else:
        assert exact_gap is not None
        exact_active = exact_gap * active_mask
        estimator_cosine = cosine(estimate, exact_active)
        correction_cosine = cosine(proposed_correction, -exact_active)
        proposed_total_cosine = cosine(base_delta + proposed_correction, full_descent)
        applied_total_cosine = cosine(base_delta + applied_correction, full_descent)
        base_total_cosine = cosine(base_delta, full_descent)
        exact_gap_norm = float(exact_gap.norm().item())
        active_exact_gap_norm = float(exact_active.norm().item())
        if exact_active.norm() <= 1e-12 or proposed_correction.norm() <= 1e-12:
            oracle_useful = None
        else:
            oracle_useful = bool(torch.dot(proposed_correction, -exact_active).item() > 0)

    geometry = decompose_gap(base_delta, proposed_correction)
    truth_improvement = bool(decision.truth_passed) if decision.truth_passed is not None else False
    return {
        "schema_version": PHASE_B_SCHEMA_ID,
        "protocol_id": PHASE_B_PROTOCOL_ID,
        "run_id": run_id,
        "regime": config.regime,
        "optimizer": config.optimizer,
        "method": display_method,
        "method_id": method,
        "seed": seed,
        "event_index": event_index,
        "base_step": step,
        "pass_equiv": ledger.pe,
        "probe_performed": True,
        "gate_passed": decision.gate_passed,
        "complete_gate_passed": decision.complete_passed,
        "known_gate_passed": decision.known_passed,
        "correction_applied": correction_applied,
        "oracle_useful": oracle_useful,
        "truth_passed": decision.truth_passed,
        "true_improvement": truth_improvement,
        "true_improvement_applied": bool(truth_improvement and correction_applied),
        "false_accept": decision.false_acceptance,
        "false_reject": decision.false_rejection,
        "observed_complete_delta": decision.observed_complete.mean,
        "observed_complete_se": decision.observed_complete.standard_error,
        "observed_complete_upper": decision.observed_complete.upper_bound,
        "observed_known_delta": decision.observed_known.mean,
        "observed_known_se": decision.observed_known.standard_error,
        "observed_known_upper": decision.observed_known.upper_bound,
        "truth_complete_delta": (
            decision.noiseless_complete.mean
            if decision.noiseless_complete is not None
            else float("nan")
        ),
        "truth_known_delta": (
            decision.noiseless_known.mean
            if decision.noiseless_known is not None
            else float("nan")
        ),
        "coefficient_mean": float(coefficients.mean().item()),
        "coefficient_rms": float(coefficients.square().mean().sqrt().item()),
        "coefficient_std": float(coefficients.std(unbiased=False).item()),
        "estimator_norm": float(estimate.norm().item()),
        "exact_gap_norm": exact_gap_norm,
        "active_exact_gap_norm": (
            active_exact_gap_norm if exact_gap is not None else float("nan")
        ),
        "estimator_gap_cosine": estimator_cosine,
        "correction_negative_gap_cosine": correction_cosine,
        "proposed_total_full_gradient_cosine": proposed_total_cosine,
        "applied_total_full_gradient_cosine": applied_total_cosine,
        "base_total_full_gradient_cosine": base_total_cosine,
        "proposed_correction_norm": float(proposed_correction.norm().item()),
        "applied_correction_norm": float(applied_correction.norm().item()),
        "predicted_gap_improvement": float(
            (-torch.dot(estimate, proposed_correction)).item()
        ),
        "permutation": (
            json.dumps(permutation.tolist()) if permutation is not None else None
        ),
        "algorithm_forward_examples": ledger.algorithm.forward_examples,
        "algorithm_backward_examples": ledger.algorithm.backward_examples,
        "algorithm_fe": ledger.fe,
        "algorithm_be": ledger.be,
        "algorithm_pe": ledger.pe,
        **geometry,
    }


def _calibration_batch(
    data: PhaseBData,
    schedule: PhaseBSchedule,
    requested: int = 512,
) -> tuple[Tensor, Tensor, Tensor]:
    pieces: list[Tensor] = []
    count = 0
    for batch in schedule.optimization_batches:
        pieces.append(batch)
        count += batch.numel()
        if count >= requested:
            break
    indices = torch.cat(pieces)[: min(requested, len(data.optimization))]
    return data.optimization.batch(indices)


def _snapshot(
    step: int,
    theta: Tensor,
    ledger: ComputeLedger,
    probe_count: int,
    gate_pass_count: int,
    correction_applied_count: int,
) -> _Snapshot:
    totals = ledger.algorithm
    return _Snapshot(
        base_step=step,
        pass_equiv=totals.pe,
        forward_examples=totals.forward_examples,
        backward_examples=totals.backward_examples,
        algorithm_wall_seconds=totals.wall_seconds,
        probe_count=probe_count,
        gate_pass_count=gate_pass_count,
        correction_applied_count=correction_applied_count,
        theta=theta.detach().clone(),
    )


def _selected_snapshots(
    snapshots: list[_Snapshot],
    config: PhaseBConfig,
    method: str,
) -> list[_Snapshot]:
    selected_steps = {
        snapshot.base_step
        for snapshot in snapshots
        if snapshot.base_step == 0
        or snapshot.base_step % config.log_every == 0
        or snapshot is snapshots[-1]
    }
    if method in {"known", "full_gradient"}:
        selected_steps.add(config.base_steps)
    for budget in config.checkpoints_pe:
        eligible = [snapshot for snapshot in snapshots if snapshot.pass_equiv <= budget]
        if eligible:
            selected_steps.add(eligible[-1].base_step)
    return [snapshot for snapshot in snapshots if snapshot.base_step in selected_steps]


def _evaluate_snapshots(
    snapshots: list[_Snapshot],
    objective: PhaseBObjective,
    data: PhaseBData,
    ledger: ComputeLedger,
    *,
    run_id: str,
    display_method: str,
    method: str,
    seed: int,
    config: PhaseBConfig,
    device: torch.device,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for snapshot in _selected_snapshots(snapshots, config, method):
        metrics, elapsed = _timed(
            device,
            lambda value=snapshot.theta: objective.evaluate(
                value, data.validation.inputs, data.validation.labels
            ),
        )
        ledger.record_forward(len(data.validation), split="validation")
        ledger.add_wall_time(elapsed, split="validation")
        rows.append(
            {
                "schema_version": PHASE_B_SCHEMA_ID,
                "protocol_id": PHASE_B_PROTOCOL_ID,
                "run_id": run_id,
                "regime": config.regime,
                "optimizer": config.optimizer,
                "method": display_method,
                "method_id": method,
                "seed": seed,
                "base_step": snapshot.base_step,
                "pass_equiv": snapshot.pass_equiv,
                "algorithm_forward_examples": snapshot.forward_examples,
                "algorithm_backward_examples": snapshot.backward_examples,
                "algorithm_fe": snapshot.forward_examples / 128,
                "algorithm_be": snapshot.backward_examples / 128,
                "algorithm_pe": snapshot.pass_equiv,
                "algorithm_wall_seconds": snapshot.algorithm_wall_seconds,
                "probe_count": snapshot.probe_count,
                "gate_pass_count": snapshot.gate_pass_count,
                "correction_applied_count": snapshot.correction_applied_count,
                **metrics,
            }
        )
    return rows


def _assert_compute(
    ledger: ComputeLedger,
    expected,
    *,
    method: str,
) -> None:
    actual = ledger.algorithm
    fields = ("forward_examples", "backward_examples")
    mismatches = [
        f"{field}: expected {getattr(expected, field)}, got {getattr(actual, field)}"
        for field in fields
        if getattr(expected, field) != getattr(actual, field)
    ]
    if mismatches:
        raise RuntimeError(
            f"Phase-B compute invariant failed for {method}: " + "; ".join(mismatches)
        )


def run_phase_b_method(
    method: str,
    seed: int,
    config: PhaseBConfig,
    data: PhaseBData,
    schedule: PhaseBSchedule,
) -> _MethodTables | None:
    """Run one method from paired initialization and precomputed schedules."""

    if method not in PHASE_B_METHODS:
        raise ValueError(f"Unknown Phase-B method {method!r}; choose from {PHASE_B_METHODS}")
    if method == "full_gradient" and config.regime == "nondifferentiable":
        return None
    overlay = method in _OVERLAY_METHODS
    if not overlay and method not in {"known", "full_gradient"}:
        raise ValueError(f"No Phase-B execution semantics are defined for {method!r}")

    device = data.optimization.inputs.device
    model, adapter, theta0, active_mask = build_phase_b_model(config, seed, device)
    del model  # The functional adapter retains the module.
    active_rank = int(torch.count_nonzero(active_mask).item())
    if overlay and active_rank < config.probe_directions:
        raise ValueError(
            "requested probe count exceeds the active parameter rank: "
            f"requested {config.probe_directions}, active rank {active_rank}"
        )

    ledger = ComputeLedger()
    calibration_x, calibration_y, _ = _calibration_batch(data, schedule)
    (objective, objective_seconds) = _timed(
        device,
        lambda: PhaseBObjective(
            adapter,
            theta0,
            calibration_x,
            calibration_y,
            config,
            seed,
            active_mask,
        ),
    )
    # Objective calibration is an initialization/oracle diagnostic, never
    # algorithm PE.  It always computes known, and non-null/non-orthogonal
    # regimes additionally compute a raw hidden gradient.
    calibration_passes = 1
    if config.regime not in {"null", "orthogonal"}:
        calibration_passes += 1
    ledger.record_forward(
        len(calibration_y), split="oracle", calls=calibration_passes
    )
    ledger.record_backward(
        len(calibration_y), split="oracle", calls=calibration_passes
    )
    ledger.add_wall_time(objective_seconds, split="oracle")

    theta = theta0.detach().clone()
    optimizer = _base_optimizer(config, adapter, device, theta.dtype)
    memory = ParameterSpaceMemory(
        theta.numel(),
        rho=config.memory_rho,
        beta=config.uncertainty_beta,
        delta=config.memory_delta,
        device=device,
        dtype=theta.dtype,
    )
    basis_generator = torch.Generator().manual_seed(schedule.stream_seeds["probe_basis"])
    random_generator = torch.Generator().manual_seed(schedule.stream_seeds["random_control"])
    shuffled_generator = torch.Generator().manual_seed(schedule.stream_seeds["shuffled_control"])
    display_method = phase_b_method_name(method, config.optimizer)
    run_id = f"{PHASE_B_PROTOCOL_ID}-{config.optimizer}-{config.regime}-{seed}-{method}"
    events: list[dict[str, Any]] = []
    probe_count = 0
    gate_pass_count = 0
    correction_applied_count = 0
    recent_successes: list[Tensor] = []
    snapshots = [_snapshot(0, theta, ledger, 0, 0, 0)]
    steps = config.base_steps if overlay else config.continuation_steps
    loop_oracle_wall_seconds = 0.0
    _synchronize(device)
    loop_started = time.perf_counter()

    for step in range(1, steps + 1):
        train_indices = schedule.optimization_batch(step)
        batch_x, batch_y, batch_ids = data.optimization.batch(train_indices)

        if method == "full_gradient":
            evaluation, elapsed = _timed(
                device,
                lambda: objective.total_gradient_evaluation(theta, batch_x, batch_y),
            )
            if evaluation.gradient is None:
                raise RuntimeError("the differentiable full-gradient oracle returned no gradient")
            gradient = evaluation.gradient
        else:
            evaluation, elapsed = _timed(
                device,
                lambda: objective.known_gradient_evaluation(theta, batch_x, batch_y),
            )
            if evaluation.gradient is None:
                raise RuntimeError("known-gradient evaluation returned no gradient")
            gradient = evaluation.gradient
        base_delta, propose_seconds = _timed(
            device, lambda: optimizer.propose(theta, gradient)
        )
        ledger.record_base_step(config.batch_size)
        ledger.add_wall_time(elapsed + propose_seconds)
        base_theta = theta + base_delta

        if overlay and config.should_probe(step):
            probe_count += 1
            event_index = probe_count

            def perform_probe():
                basis = structured_probe_basis(
                    gradient,
                    _optimizer_momentum(optimizer, gradient),
                    config.probe_directions,
                    basis_generator,
                    recent_successes=recent_successes,
                    active_mask=active_mask,
                )
                coefficients, used = _paired_probe_coefficients(
                    objective,
                    theta,
                    basis,
                    batch_x,
                    batch_y,
                    batch_ids,
                    seed=seed,
                    step=step,
                    event_index=event_index,
                    epsilon=config.epsilon,
                )
                if used != 2 * config.probe_directions:
                    raise RuntimeError("probe evaluator did not use the declared antithetic budget")
                raw_estimate = reconstruct_gap(basis, coefficients) * active_mask
                permutation = None
                if method == "memoryless_residual":
                    estimate = raw_estimate
                    correction_direction = -estimate
                elif method in {"alopex_u", "alopex_u_ungated"}:
                    estimate = raw_estimate
                    correction_direction = memory.update_and_correction(
                        estimate, active_mask
                    )
                elif method == "shuffled_residual":
                    permutation = _nonidentity_permutation(
                        config.probe_directions, shuffled_generator
                    )
                    device_permutation = permutation.to(coefficients.device)
                    estimate = reconstruct_gap(
                        basis, coefficients[device_permutation]
                    ) * active_mask
                    correction_direction = memory.update_and_correction(
                        estimate, active_mask
                    )
                elif method == "random_control":
                    # The real residual probes above are intentionally
                    # discarded.  This draw has its own named stream.
                    estimate = raw_estimate
                    correction_direction = torch.randn(
                        theta.shape,
                        generator=random_generator,
                        device="cpu",
                        dtype=theta.dtype,
                    ).to(device) * active_mask
                else:  # pragma: no cover - guarded by _OVERLAY_METHODS
                    raise RuntimeError(f"unhandled overlay method {method}")
                proposed_correction = _bounded_gap_correction(
                    correction_direction,
                    base_delta,
                    config.gap_alpha,
                    config.max_gap_base_ratio,
                )
                candidate_theta = base_theta + proposed_correction
                verify_indices = schedule.verifier_batch(step)
                verify_x, verify_y, verify_ids = data.verifier.batch(verify_indices)
                decision = _gate_candidate(
                    objective,
                    base_theta,
                    candidate_theta,
                    verify_x,
                    verify_y,
                    verify_ids,
                    seed=seed,
                    step=step,
                    event_index=event_index,
                    config=config,
                )
                return (
                    coefficients,
                    estimate,
                    proposed_correction,
                    candidate_theta,
                    decision,
                    permutation,
                )

            probe_values, probe_seconds = _timed(device, perform_probe)
            (
                coefficients,
                estimate,
                proposed_correction,
                candidate_theta,
                decision,
                permutation,
            ) = probe_values
            ledger.record_probe_event(
                directions=config.probe_directions,
                probe_batch_size=config.batch_size,
                verify_batch_size=config.verify_batch_size,
            )
            ledger.add_wall_time(probe_seconds)
            gate_pass_count += int(decision.gate_passed)
            correction_applied = (
                True if method == "alopex_u_ungated" else decision.gate_passed
            )
            correction_applied_count += int(correction_applied)
            applied_correction = (
                proposed_correction
                if correction_applied
                else torch.zeros_like(proposed_correction)
            )
            theta = candidate_theta.detach() if correction_applied else base_theta.detach()
            if correction_applied and proposed_correction.norm() > 1e-12:
                recent_successes.append(unit(proposed_correction.detach()))
                recent_successes = recent_successes[-max(1, config.probe_directions // 2 - 2) :]

            exact_gap: Tensor | None
            if objective.differentiable and objective.weight != 0.0:
                exact_gap, diagnostic_seconds = _timed(
                    device,
                    lambda: objective.exact_gap_gradient(
                        snapshots[-1].theta, batch_x, batch_y
                    ),
                )
                ledger.record_forward(config.batch_size, split="oracle")
                ledger.record_backward(config.batch_size, split="oracle")
                ledger.add_wall_time(diagnostic_seconds, split="oracle")
                loop_oracle_wall_seconds += diagnostic_seconds
            elif objective.differentiable:
                exact_gap = torch.zeros_like(theta)
            else:
                exact_gap = None

            events.append(
                _event_row(
                    run_id=run_id,
                    display_method=display_method,
                    method=method,
                    seed=seed,
                    config=config,
                    event_index=event_index,
                    step=step,
                    ledger=ledger,
                    coefficients=coefficients,
                        estimate=estimate,
                        exact_gap=exact_gap,
                        active_mask=active_mask,
                        known_gradient=gradient,
                    base_delta=base_delta,
                    proposed_correction=proposed_correction,
                    applied_correction=applied_correction,
                    decision=decision,
                    correction_applied=correction_applied,
                    permutation=permutation,
                )
            )
        else:
            theta = base_theta.detach()

        snapshots.append(
            _snapshot(
                step,
                theta,
                ledger,
                probe_count,
                gate_pass_count,
                correction_applied_count,
            )
        )

    _synchronize(device)
    loop_wall_seconds = time.perf_counter() - loop_started
    complete_algorithm_wall = max(0.0, loop_wall_seconds - loop_oracle_wall_seconds)
    already_recorded = ledger.algorithm.wall_seconds
    if complete_algorithm_wall > already_recorded:
        ledger.add_wall_time(complete_algorithm_wall - already_recorded)

    expected = (
        expected_overlay_compute(config)
        if overlay
        else expected_baseline_compute(config)
    )
    _assert_compute(ledger, expected, method=method)
    trajectory = _evaluate_snapshots(
        snapshots,
        objective,
        data,
        ledger,
        run_id=run_id,
        display_method=display_method,
        method=method,
        seed=seed,
        config=config,
        device=device,
    )
    final_metrics = trajectory[-1]
    algorithm = ledger.algorithm
    validation = ledger.validation
    oracle = ledger.oracle
    event_frame = pd.DataFrame(events)
    gated_semantics_ok = True
    if not event_frame.empty:
        if method == "alopex_u_ungated":
            gated_semantics_ok = bool(
                event_frame.probe_performed.all()
                and event_frame.correction_applied.all()
                and len(event_frame) == probe_count == correction_applied_count
            )
        else:
            gated_semantics_ok = bool(
                event_frame.probe_performed.all()
                and (event_frame.gate_passed == event_frame.correction_applied).all()
                and len(event_frame) == probe_count
            )
    run = {
        "schema_version": PHASE_B_SCHEMA_ID,
        "protocol_id": PHASE_B_PROTOCOL_ID,
        "run_id": run_id,
        "regime": config.regime,
        "optimizer": config.optimizer,
        "method": display_method,
        "method_id": method,
        "seed": seed,
        "device": str(device),
        "hardware": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else platform.processor() or platform.machine()
        ),
        "rng_stream_ids": _json_mapping(
            {**DATA_PARTITION_STREAM_IDS, **schedule.stream_seeds}
        ),
        "data_index_hashes": _json_mapping(data.pool_hashes),
        "optimization_schedule_hash": schedule.optimization_sample_hash,
        "verifier_schedule_hash": schedule.verifier_sample_hash,
        "base_steps_completed": steps,
        "probe_count": probe_count,
        "gate_pass_count": gate_pass_count,
        "correction_applied_count": correction_applied_count,
        "gate_invariants_ok": gated_semantics_ok,
        "algorithm_forward_examples": algorithm.forward_examples,
        "algorithm_backward_examples": algorithm.backward_examples,
        "algorithm_examples": algorithm.examples,
        "algorithm_fe": algorithm.fe,
        "algorithm_be": algorithm.be,
        "algorithm_pe": algorithm.pe,
        "algorithm_wall_seconds": algorithm.wall_seconds,
        "validation_forward_examples": validation.forward_examples,
        "validation_backward_examples": validation.backward_examples,
        "validation_examples": validation.examples,
        "validation_fe": validation.fe,
        "validation_be": validation.be,
        "validation_pe": validation.pe,
        "validation_wall_seconds": validation.wall_seconds,
        "oracle_forward_examples": oracle.forward_examples,
        "oracle_backward_examples": oracle.backward_examples,
        "oracle_examples": oracle.examples,
        "oracle_fe": oracle.fe,
        "oracle_be": oracle.be,
        "oracle_pe": oracle.pe,
        "oracle_wall_seconds": oracle.wall_seconds,
        "initial_hidden_known_cosine": getattr(
            objective, "initial_hidden_known_cosine", float("nan")
        ),
        **{
            f"final_{name}": final_metrics[name]
            for name in (
                "known_loss",
                "raw_hidden_loss",
                "hidden_loss",
                "weighted_hidden_loss",
                "complete_loss",
                "accuracy",
            )
        },
    }
    return _MethodTables(run=run, events=events, trajectory=trajectory)


def run_phase_b_experiment(
    config: PhaseBConfig,
    methods: Iterable[str] = PHASE_B_METHODS,
    *,
    progress: bool = True,
    data: PhaseBData | None = None,
) -> PhaseBResult:
    """Execute a complete paired Phase-B experiment without launching exports.

    The default configuration is the five-seed evidence protocol.  Notebooks
    explicitly use :meth:`PhaseBConfig.smoke` unless their evidence flag is
    changed, so calling notebook cells cannot accidentally start the campaign.
    """

    methods = tuple(methods)
    unknown = tuple(method for method in methods if method not in PHASE_B_METHODS)
    if unknown:
        raise ValueError(f"Unknown Phase-B methods {unknown}; choose from {PHASE_B_METHODS}")
    if len(set(methods)) != len(methods):
        raise ValueError("methods must not contain duplicates")
    device = resolve_device(config.device)
    if data is None:
        data = load_phase_b_mnist(config, device)
    elif data.optimization.inputs.device != device:
        raise ValueError("provided Phase-B data must already be on config.device")

    run_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    trajectory_rows: list[dict[str, Any]] = []
    for seed in config.seeds:
        schedule = precompute_phase_b_schedule(config, data, seed)
        for method in methods:
            if method == "full_gradient" and config.regime == "nondifferentiable":
                continue
            if progress:
                print(
                    f"[phase_b_1/{config.optimizer}/{config.regime}] "
                    f"seed={seed} method={method}",
                    flush=True,
                )
            tables = run_phase_b_method(method, seed, config, data, schedule)
            if tables is None:
                continue
            run_rows.append(tables.run)
            event_rows.extend(tables.events)
            trajectory_rows.extend(tables.trajectory)

    runs = pd.DataFrame(run_rows)
    events = pd.DataFrame(event_rows)
    trajectory = pd.DataFrame(trajectory_rows)
    if trajectory.empty:
        checkpoints = pd.DataFrame()
        summary = pd.DataFrame()
    else:
        checkpoints = materialize_budget_checkpoints(
            trajectory, list(config.checkpoints_pe)
        )
        summary = seed_level_summary(
            trajectory,
            events,
            config.base_steps,
            config.overlay_pe,
        )
    inference = build_inference_summary(summary)
    return PhaseBResult(
        runs=runs,
        events=events,
        checkpoints=checkpoints,
        seed_summary=summary,
        trajectory=trajectory,
        inference_summary=inference,
    )


__all__ = [
    "phase_b_method_name",
    "run_phase_b_experiment",
    "run_phase_b_method",
]
