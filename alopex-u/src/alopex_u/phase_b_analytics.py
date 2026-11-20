"""Seed-level analysis and non-overwriting exports for Phase B."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import torch


SCHEMA_VERSION = "phase_b_1"


def _finite_median(values: pd.Series) -> float:
    clean = values.replace([np.inf, -np.inf], np.nan).dropna()
    return float(clean.median()) if not clean.empty else float("nan")


@dataclass
class PhaseBResult:
    """Canonical tables produced by one Phase-B experiment."""

    runs: pd.DataFrame
    events: pd.DataFrame
    checkpoints: pd.DataFrame
    seed_summary: pd.DataFrame
    trajectory: pd.DataFrame = field(default_factory=pd.DataFrame)
    inference_summary: pd.DataFrame = field(default_factory=pd.DataFrame)


def gap_closure(
    known_loss: float,
    method_loss: float,
    oracle_loss: float,
    tolerance: float = 1e-8,
) -> float:
    denominator = known_loss - oracle_loss
    if not math.isfinite(denominator) or denominator <= tolerance:
        return float("nan")
    return (known_loss - method_loss) / denominator


def locf_value(history: pd.DataFrame, budget: float, value: str = "complete_loss") -> float:
    """Value of the latest fully completed state at or below ``budget``."""
    eligible = history[history["pass_equiv"] <= budget].sort_values("pass_equiv")
    if eligible.empty:
        return float("nan")
    return float(eligible.iloc[-1][value])


def normalized_locf_auc(
    history: pd.DataFrame,
    max_budget: float,
    value: str = "complete_loss",
) -> float:
    """Exact left-continuous/LOCF area over completed parameter states."""
    if max_budget <= 0:
        raise ValueError("max_budget must be positive")
    ordered = (
        history[["pass_equiv", value]]
        .dropna()
        .sort_values("pass_equiv")
        .drop_duplicates("pass_equiv", keep="last")
    )
    ordered = ordered[ordered["pass_equiv"] <= max_budget]
    if ordered.empty or float(ordered.iloc[0]["pass_equiv"]) != 0.0:
        raise ValueError("history must contain a step-zero state at pass_equiv=0")
    costs = ordered["pass_equiv"].to_numpy(dtype=float)
    values = ordered[value].to_numpy(dtype=float)
    ends = np.concatenate([costs[1:], np.array([max_budget])])
    widths = np.maximum(0.0, ends - costs)
    return float(np.sum(widths * values) / max_budget)


def materialize_budget_checkpoints(
    trajectory: pd.DataFrame,
    budgets: tuple[float, ...] | list[float],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    keys = ["run_id", "regime", "optimizer", "method", "seed"]
    for key, history in trajectory.groupby(keys, sort=False, dropna=False):
        history = history.sort_values("pass_equiv")
        for budget in budgets:
            eligible = history[history["pass_equiv"] <= float(budget)]
            if eligible.empty:
                continue
            row = eligible.iloc[-1].to_dict()
            row["checkpoint_type"] = "budget"
            row["requested_pass_equiv"] = float(budget)
            row["actual_pass_equiv"] = float(row["pass_equiv"])
            rows.append(row)
    return pd.DataFrame(rows)


def seed_level_summary(
    trajectory: pd.DataFrame,
    events: pd.DataFrame,
    base_steps: int,
    max_budget: float,
) -> pd.DataFrame:
    """Collapse correlated steps/events to one row per independent seed."""
    rows: list[dict[str, Any]] = []
    group_keys = ["regime", "optimizer", "seed"]
    for (regime, optimizer, seed), group in trajectory.groupby(group_keys, sort=False):
        names = {
            "known": f"{optimizer}_known",
            "full": f"{optimizer}_full",
            "u": f"{optimizer}_u",
            "memoryless": f"{optimizer}_memoryless",
            "u_ungated": f"{optimizer}_u_ungated",
            "random": f"{optimizer}_random",
            "shuffled": f"{optimizer}_shuffled",
        }
        histories = {
            key: group[group.method == name]
            for key, name in names.items()
        }
        known = histories["known"]
        u = histories["u"]
        full = histories["full"]
        if known.empty or u.empty:
            continue
        known_compute = locf_value(known, max_budget)
        u_compute = locf_value(u, max_budget)
        known_same_rows = known[known.base_step == base_steps]
        u_same_rows = u[u.base_step == base_steps]
        full_same_rows = full[full.base_step == base_steps]
        known_same = float(known_same_rows.iloc[-1].complete_loss) if not known_same_rows.empty else float("nan")
        u_same = float(u_same_rows.iloc[-1].complete_loss) if not u_same_rows.empty else float("nan")
        full_same = float(full_same_rows.iloc[-1].complete_loss) if not full_same_rows.empty else float("nan")
        seed_events = (
            events[
                (events.regime == regime)
                & (events.optimizer == optimizer)
                & (events.seed == seed)
            ]
            if not events.empty
            else pd.DataFrame()
        )
        u_events = (
            seed_events[seed_events.method == names["u"]]
            if not seed_events.empty
            else pd.DataFrame()
        )
        cosines = (
            u_events.estimator_gap_cosine.replace([np.inf, -np.inf], np.nan).dropna()
            if "estimator_gap_cosine" in u_events
            else pd.Series(dtype=float)
        )
        full_compute = locf_value(full, max_budget) if not full.empty else float("nan")
        known_auc = normalized_locf_auc(known, max_budget)
        u_auc = normalized_locf_auc(u, max_budget)
        denominator = abs(known_compute)
        relative_degradation = (
            (u_compute - known_compute) / denominator
            if math.isfinite(denominator) and denominator > 1e-12
            else float("nan")
        )

        row: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "protocol_id": SCHEMA_VERSION,
            "regime": regime,
            "optimizer": optimizer,
            "seed": int(seed),
            "known_compute_loss": known_compute,
            "u_compute_loss": u_compute,
            "full_compute_loss": full_compute,
            "compute_endpoint_effect": known_compute - u_compute,
            "compute_relative_degradation": relative_degradation,
            "known_auc": known_auc,
            "u_auc": u_auc,
            "compute_auc_effect": known_auc - u_auc,
            "known_same_step_loss": known_same,
            "u_same_step_loss": u_same,
            "full_same_step_loss": full_same,
            "same_step_effect": known_same - u_same,
            "same_step_gap_closure": gap_closure(known_same, u_same, full_same),
            "compute_matched_gap_closure": gap_closure(
                known_compute, u_compute, full_compute
            ),
            "oracle_gap_closure": gap_closure(
                known_compute, u_compute, full_compute
            ),
            "median_estimator_gap_cosine": (
                float(cosines.median()) if not cosines.empty else float("nan")
            ),
            "median_correction_negative_gap_cosine": (
                _finite_median(u_events.correction_negative_gap_cosine)
                if "correction_negative_gap_cosine" in u_events
                else float("nan")
            ),
            "median_proposed_total_full_gradient_cosine": (
                _finite_median(u_events.proposed_total_full_gradient_cosine)
                if "proposed_total_full_gradient_cosine" in u_events
                else float("nan")
            ),
            "median_applied_total_full_gradient_cosine": (
                _finite_median(u_events.applied_total_full_gradient_cosine)
                if "applied_total_full_gradient_cosine" in u_events
                else float("nan")
            ),
            "probe_count": (
                int(u_events.probe_performed.sum())
                if "probe_performed" in u_events
                else 0
            ),
            "gate_pass_count": (
                int(u_events.gate_passed.sum()) if "gate_passed" in u_events else 0
            ),
            "correction_applied_count": (
                int(u_events.correction_applied.sum())
                if "correction_applied" in u_events
                else 0
            ),
            "false_accept_count": (
                int(u_events.false_accept.fillna(False).sum())
                if "false_accept" in u_events
                else 0
            ),
            "false_reject_count": (
                int(u_events.false_reject.fillna(False).sum())
                if "false_reject" in u_events
                else 0
            ),
        }

        if not u_events.empty and "truth_passed" in u_events:
            truth = u_events.truth_passed.fillna(False).astype(bool)
            false_accept = u_events.false_accept.fillna(False).astype(bool)
            false_reject = u_events.false_reject.fillna(False).astype(bool)
            negative_count = int((~truth).sum())
            positive_count = int(truth.sum())
            row["gate_false_acceptance_rate"] = (
                float(false_accept.sum() / negative_count)
                if negative_count
                else float("nan")
            )
            row["gate_false_rejection_rate"] = (
                float(false_reject.sum() / positive_count)
                if positive_count
                else float("nan")
            )
            row["true_improvement_yield"] = float(truth.mean())
            row["applied_true_improvement_yield"] = float(
                u_events.true_improvement_applied.fillna(False).astype(bool).mean()
            )
        else:
            row["gate_false_acceptance_rate"] = float("nan")
            row["gate_false_rejection_rate"] = float("nan")
            row["true_improvement_yield"] = float("nan")
            row["applied_true_improvement_yield"] = float("nan")

        for key, history in histories.items():
            if history.empty:
                row[f"{key}_compute_loss"] = float("nan")
                row[f"{key}_auc"] = float("nan")
                row[f"{key}_compute_effect_vs_known"] = float("nan")
                continue
            endpoint = locf_value(history, max_budget)
            auc = normalized_locf_auc(history, max_budget)
            row[f"{key}_compute_loss"] = endpoint
            row[f"{key}_auc"] = auc
            row[f"{key}_compute_effect_vs_known"] = known_compute - endpoint

        for key in ("u", "memoryless", "u_ungated", "random", "shuffled"):
            method_events = (
                seed_events[seed_events.method == names[key]]
                if not seed_events.empty
                else pd.DataFrame()
            )
            row[f"{key}_true_improvement_yield"] = (
                float(method_events.truth_passed.fillna(False).astype(bool).mean())
                if not method_events.empty and "truth_passed" in method_events
                else float("nan")
            )
            row[f"{key}_applied_true_improvement_yield"] = (
                float(
                    method_events.true_improvement_applied.fillna(False)
                    .astype(bool)
                    .mean()
                )
                if not method_events.empty
                and "true_improvement_applied" in method_events
                else float("nan")
            )
        row["u_vs_random_true_improvement_yield"] = (
            row["u_true_improvement_yield"]
            - row["random_true_improvement_yield"]
        )
        row["u_vs_shuffled_true_improvement_yield"] = (
            row["u_true_improvement_yield"]
            - row["shuffled_true_improvement_yield"]
        )
        rows.append(row)
    return pd.DataFrame(rows)


def paired_descriptive(
    values: pd.Series | np.ndarray | list[float],
    *,
    favorable_direction: str = "higher",
) -> dict[str, float | int]:
    if favorable_direction not in {"higher", "lower"}:
        raise ValueError("favorable_direction must be 'higher' or 'lower'")
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    n = len(clean)
    if n == 0:
        return {
            "n": 0,
            "mean": np.nan,
            "median": np.nan,
            "sd": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "positive": 0,
            "favorable": 0,
            "ties": 0,
            "sign_n": 0,
            "sign_p_one_sided": np.nan,
        }
    mean = float(clean.mean())
    sd = float(clean.std(ddof=1)) if n > 1 else float("nan")
    # Exact two-sided 95% Student-t critical values for the possible five-seed
    # evidence subsets.  A one-seed smoke run has no interval.
    t_critical = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(n, 1.96)
    half_width = t_critical * sd / math.sqrt(n) if n > 1 else float("nan")
    positive = int((clean > 0).sum())
    ties = int((clean == 0).sum())
    signed = clean[clean != 0]
    sign_n = len(signed)
    favorable = int(
        (signed > 0).sum()
        if favorable_direction == "higher"
        else (signed < 0).sum()
    )
    # Exact one-sided sign probability after the conventional removal of ties.
    sign_p = (
        sum(math.comb(sign_n, k) for k in range(favorable, sign_n + 1))
        / (2**sign_n)
        if sign_n
        else float("nan")
    )
    return {
        "n": n,
        "mean": mean,
        "median": float(np.median(clean)),
        "sd": sd,
        "ci_low": mean - half_width,
        "ci_high": mean + half_width,
        "positive": positive,
        "favorable": favorable,
        "ties": ties,
        "sign_n": sign_n,
        "sign_p_one_sided": float(sign_p),
    }


INFERENCE_EFFECTS: tuple[tuple[str, str], ...] = (
    ("compute_endpoint_effect", "higher"),
    ("compute_relative_degradation", "lower"),
    ("compute_auc_effect", "higher"),
    ("same_step_effect", "higher"),
    ("same_step_gap_closure", "higher"),
    ("oracle_gap_closure", "higher"),
    ("median_estimator_gap_cosine", "higher"),
    ("median_correction_negative_gap_cosine", "higher"),
    ("median_proposed_total_full_gradient_cosine", "higher"),
    ("median_applied_total_full_gradient_cosine", "higher"),
    ("true_improvement_yield", "higher"),
    ("u_vs_random_true_improvement_yield", "higher"),
    ("u_vs_shuffled_true_improvement_yield", "higher"),
)


def build_inference_summary(seed_summary: pd.DataFrame) -> pd.DataFrame:
    """Persist paired descriptive inference without promoting events to replicates."""

    rows: list[dict[str, Any]] = []
    if seed_summary.empty:
        return pd.DataFrame()
    for (regime, optimizer), group in seed_summary.groupby(
        ["regime", "optimizer"], sort=False
    ):
        group = group.sort_values("seed")
        for effect, direction in INFERENCE_EFFECTS:
            if effect not in group:
                continue
            finite = group[["seed", effect]].replace([np.inf, -np.inf], np.nan).dropna()
            paired_values = [
                float(value) if math.isfinite(float(value)) else None
                for value in group[effect].to_numpy(dtype=float)
            ]
            stats = paired_descriptive(
                finite[effect].to_numpy(dtype=float),
                favorable_direction=direction,
            )
            rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "protocol_id": SCHEMA_VERSION,
                    "regime": regime,
                    "optimizer": optimizer,
                    "effect": effect,
                    "favorable_direction": direction,
                    "paired_seeds": json.dumps(group.seed.astype(int).tolist()),
                    "paired_values": json.dumps(paired_values),
                    **stats,
                }
            )
    return pd.DataFrame(rows)


def evaluate_v0_1_definition(
    seed_summary: pd.DataFrame,
    events: pd.DataFrame,
    runs: pd.DataFrame,
) -> pd.DataFrame:
    """Evaluate the frozen campaign-wide v0.1 Definition of Done.

    Inputs are the concatenated Phase-B tables from all ten evidence
    experiments.  Missing experiments or seeds fail closed; smoke output can
    therefore never qualify accidentally.
    """

    evidence_seeds = {11, 23, 37, 53, 71}
    expected_experiments = {
        ("adamw", "null"),
        ("adamw", "small"),
        ("adamw", "medium"),
        ("adamw", "strong"),
        ("adamw", "orthogonal"),
        ("adamw", "conflict"),
        ("adamw", "noisy"),
        ("adamw", "nondifferentiable"),
        ("muon", "medium"),
        ("muon", "orthogonal"),
    }
    for name, frame in {
        "seed_summary": seed_summary,
        "events": events,
        "runs": runs,
    }.items():
        if frame.empty:
            # Empty input is a normal pre-campaign state and fails closed.
            continue
        for identity in ("schema_version", "protocol_id"):
            if identity not in frame:
                raise ValueError(f"{name} is missing {identity}")
            identities = set(frame[identity].dropna().astype(str))
            if identities != {SCHEMA_VERSION}:
                raise ValueError(
                    f"{name} contains non-{SCHEMA_VERSION} {identity} values: "
                    f"{identities}"
                )

    def arm(optimizer: str, regime: str) -> pd.DataFrame:
        if seed_summary.empty:
            return seed_summary
        return seed_summary[
            (seed_summary.optimizer == optimizer)
            & (seed_summary.regime == regime)
        ]

    def complete_five(frame: pd.DataFrame) -> bool:
        return len(frame) == 5 and set(frame.seed.astype(int)) == evidence_seeds

    criteria: list[dict[str, Any]] = []

    null_events = (
        events[
            (events.optimizer == "adamw")
            & (events.regime == "null")
            & (events.method == "adamw_u")
        ]
        if not events.empty
        else events
    )
    null_runs = (
        runs[
            (runs.optimizer == "adamw")
            & (runs.regime == "null")
            & (runs.method == "adamw_u")
        ]
        if not runs.empty
        else runs
    )
    null_acceptances = (
        int(null_events.gate_passed.fillna(False).sum())
        if "gate_passed" in null_events
        else 0
    )
    null_invariants = (
        bool(
            null_runs.gate_invariants_ok.fillna(False).all()
            and set(null_runs.seed.astype(int)) == evidence_seeds
        )
        if len(null_runs) == 5
        and "gate_invariants_ok" in null_runs
        and "seed" in null_runs
        else False
    )
    null_event_counts_ok = bool(
        len(null_events) == 75
        and "seed" in null_events
        and set(null_events.seed.astype(int)) == evidence_seeds
        and (null_events.groupby("seed").size() == 15).all()
    )
    null_fresh = (
        bool(null_events.probe_performed.fillna(False).all())
        if null_event_counts_ok and "probe_performed" in null_events
        else False
    )
    criteria.append(
        {
            "criterion": "null_safety",
            "passed": bool(
                len(null_events) == 75
                and null_event_counts_ok
                and null_acceptances == 0
                and null_invariants
                and null_fresh
            ),
            "observed": json.dumps(
                {
                    "fresh_probe_events": len(null_events),
                    "gate_acceptances": null_acceptances,
                    "gate_invariants_ok": null_invariants,
                },
                sort_keys=True,
            ),
            "required": "75 fresh events, 0 acceptances, no gate-invariant violations",
        }
    )

    harm_observed: dict[str, float | None] = {}
    harm_passed = True
    present_experiments: set[tuple[str, str]] = set()
    if not seed_summary.empty:
        present_experiments = set(
            seed_summary[["optimizer", "regime"]].itertuples(index=False, name=None)
        )
    for optimizer, regime in sorted(expected_experiments):
        values = arm(optimizer, regime)
        key = f"{optimizer}_{regime}"
        if not complete_five(values) or "compute_relative_degradation" not in values:
            harm_observed[key] = None
            harm_passed = False
            continue
        median = _finite_median(values.compute_relative_degradation)
        harm_observed[key] = median if math.isfinite(median) else None
        harm_passed &= (
            values.compute_relative_degradation.notna().all()
            and math.isfinite(median)
            and median <= 0.01
        )
    harm_passed &= present_experiments == expected_experiments
    criteria.append(
        {
            "criterion": "no_material_compute_matched_harm",
            "passed": bool(harm_passed),
            "observed": json.dumps(harm_observed, sort_keys=True),
            "required": "every experiment has five seeds and median relative degradation <= 0.01",
        }
    )

    orthogonal = arm("adamw", "orthogonal")
    medium = arm("adamw", "medium")
    orthogonal_cosines = (
        orthogonal.median_estimator_gap_cosine
        if "median_estimator_gap_cosine" in orthogonal
        else pd.Series(dtype=float)
    )
    medium_cosine = (
        _finite_median(medium.median_estimator_gap_cosine)
        if "median_estimator_gap_cosine" in medium
        else float("nan")
    )
    recovery_passed = bool(
        complete_five(orthogonal)
        and complete_five(medium)
        and len(orthogonal_cosines.dropna()) == 5
        and bool((orthogonal_cosines > 0).all())
        and math.isfinite(medium_cosine)
        and medium.median_estimator_gap_cosine.notna().all()
        and medium_cosine > 0
    )
    criteria.append(
        {
            "criterion": "adamw_estimator_recovery",
            "passed": recovery_passed,
            "observed": json.dumps(
                {
                    "orthogonal_seed_values": orthogonal_cosines.tolist(),
                    "medium_median": medium_cosine if math.isfinite(medium_cosine) else None,
                }
            ),
            "required": "all five orthogonal seed medians > 0 and medium median > 0",
        }
    )

    benefit_observed: dict[str, dict[str, Any]] = {}
    winning_regime = False
    for regime in ("orthogonal", "medium", "conflict"):
        values = arm("adamw", regime)
        endpoint_all_positive = bool(
            complete_five(values)
            and "compute_endpoint_effect" in values
            and values.compute_endpoint_effect.notna().all()
            and (values.compute_endpoint_effect > 0).all()
        )
        auc_median = (
            _finite_median(values.compute_auc_effect)
            if "compute_auc_effect" in values
            else float("nan")
        )
        qualifies = bool(
            endpoint_all_positive
            and "compute_auc_effect" in values
            and values.compute_auc_effect.notna().all()
            and math.isfinite(auc_median)
            and auc_median > 0
        )
        winning_regime |= qualifies
        benefit_observed[regime] = {
            "all_endpoint_effects_positive": endpoint_all_positive,
            "median_auc_effect": auc_median if math.isfinite(auc_median) else None,
        }
    criteria.append(
        {
            "criterion": "compute_matched_benefit",
            "passed": bool(winning_regime),
            "observed": json.dumps(benefit_observed, sort_keys=True),
            "required": "orthogonal, medium, or conflict: all five endpoints > 0 and median AUC effect > 0",
        }
    )

    medium_closure = (
        _finite_median(medium.same_step_gap_closure)
        if "same_step_gap_closure" in medium
        else float("nan")
    )
    orthogonal_closure = (
        _finite_median(orthogonal.same_step_gap_closure)
        if "same_step_gap_closure" in orthogonal
        else float("nan")
    )
    closure_passed = bool(
        complete_five(medium)
        and complete_five(orthogonal)
        and math.isfinite(medium_closure)
        and medium.same_step_gap_closure.notna().all()
        and medium_closure > 0
        and math.isfinite(orthogonal_closure)
        and orthogonal.same_step_gap_closure.notna().all()
        and orthogonal_closure >= 0.20
    )
    criteria.append(
        {
            "criterion": "same_step_gap_closure",
            "passed": closure_passed,
            "observed": json.dumps(
                {
                    "medium_median": medium_closure if math.isfinite(medium_closure) else None,
                    "orthogonal_median": orthogonal_closure if math.isfinite(orthogonal_closure) else None,
                }
            ),
            "required": "medium median > 0 and orthogonal median >= 0.20",
        }
    )

    controls_observed: dict[str, dict[str, float | None]] = {}
    controls_passed = True
    for regime in ("medium", "orthogonal"):
        values = arm("adamw", regime)
        medians: dict[str, float] = {}
        for key in (
            "u_true_improvement_yield",
            "random_true_improvement_yield",
            "shuffled_true_improvement_yield",
        ):
            medians[key] = (
                _finite_median(values[key]) if key in values else float("nan")
            )
        regime_passed = bool(
            complete_five(values)
            and all(key in values for key in medians)
            and all(values[key].notna().all() for key in medians)
            and all(math.isfinite(value) for value in medians.values())
            and medians["u_true_improvement_yield"]
            > medians["random_true_improvement_yield"]
            and medians["u_true_improvement_yield"]
            > medians["shuffled_true_improvement_yield"]
        )
        controls_passed &= regime_passed
        controls_observed[regime] = {
            key: value if math.isfinite(value) else None
            for key, value in medians.items()
        }
    criteria.append(
        {
            "criterion": "control_separation",
            "passed": bool(controls_passed),
            "observed": json.dumps(controls_observed, sort_keys=True),
            "required": "ALOPEX-U median true-improvement yield exceeds random and shuffled in medium and orthogonal",
        }
    )

    muon_orthogonal = arm("muon", "orthogonal")
    muon_recovery = (
        _finite_median(muon_orthogonal.median_estimator_gap_cosine)
        if "median_estimator_gap_cosine" in muon_orthogonal
        else float("nan")
    )
    muon_closure = (
        _finite_median(muon_orthogonal.same_step_gap_closure)
        if "same_step_gap_closure" in muon_orthogonal
        else float("nan")
    )
    criteria.append(
        {
            "criterion": "muon_transfer",
            "passed": bool(
                complete_five(muon_orthogonal)
                and "median_estimator_gap_cosine" in muon_orthogonal
                and "same_step_gap_closure" in muon_orthogonal
                and muon_orthogonal.median_estimator_gap_cosine.notna().all()
                and muon_orthogonal.same_step_gap_closure.notna().all()
                and math.isfinite(muon_recovery)
                and muon_recovery > 0
                and math.isfinite(muon_closure)
                and muon_closure > 0
            ),
            "observed": json.dumps(
                {
                    "orthogonal_median_recovery": muon_recovery if math.isfinite(muon_recovery) else None,
                    "orthogonal_median_gap_closure": muon_closure if math.isfinite(muon_closure) else None,
                }
            ),
            "required": "Muon orthogonal median recovery > 0 and median gap closure > 0",
        }
    )

    report = pd.DataFrame(criteria)
    overall = {
        "criterion": "overall_v0_1_qualification",
        "passed": bool(len(report) == 7 and report.passed.all()),
        "observed": json.dumps(
            {row.criterion: bool(row.passed) for row in report.itertuples()},
            sort_keys=True,
        ),
        "required": "all seven predeclared criteria pass",
    }
    return pd.concat([report, pd.DataFrame([overall])], ignore_index=True)


def _source_hash(project_root: Path) -> str:
    digest = hashlib.sha256()
    source_root = project_root / "src" / "alopex_u"
    for path in sorted(source_root.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def runtime_metadata(
    project_root: Path,
    *,
    actual_device: str | None = None,
    actual_hardware: str | None = None,
) -> dict[str, Any]:
    try:
        git_hash = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        git_hash = None
    dependencies: dict[str, str | None] = {}
    for package in (
        "alopex-u",
        "duckdb",
        "matplotlib",
        "numpy",
        "pandas",
        "pyarrow",
        "torch",
        "torchvision",
    ):
        try:
            dependencies[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            dependencies[package] = None
    device = actual_device or ("cuda" if torch.cuda.is_available() else "cpu")
    hardware = actual_hardware or (
        torch.cuda.get_device_name(torch.cuda.current_device())
        if device.startswith("cuda") and torch.cuda.is_available()
        else platform.processor() or platform.machine()
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_id": SCHEMA_VERSION,
        "package_version": "0.0.1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": _source_hash(project_root),
        "git_hash": git_hash,
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "torch": torch.__version__,
        "dependencies": dependencies,
        "device": device,
        "hardware": hardware,
        "platform": platform.platform(),
    }


def _write_parquet(frame: pd.DataFrame, path: Path) -> str:
    """Write Parquet with a DuckDB fallback for optional/dirty Arrow kernels."""

    try:
        frame.to_parquet(path, index=False)
        return "pandas"
    except Exception as error:
        recoverable = isinstance(error, ImportError) or type(error).__name__ == "ArrowKeyError"
        if not recoverable:
            raise
        connection = duckdb.connect()
        try:
            connection.from_df(frame).write_parquet(str(path))
        finally:
            connection.close()
        return "duckdb_fallback"


def save_phase_b_bundle(
    result: PhaseBResult,
    output_root: str | Path,
    experiment: str,
    config: dict[str, Any],
    project_root: str | Path,
) -> Path:
    """Write a unique Parquet bundle; an existing directory is never reused."""
    project_root = Path(project_root).resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    config_digest = hashlib.sha256(
        json.dumps(config, sort_keys=True, default=str).encode()
    ).hexdigest()[:10]
    run_id = f"{stamp}-{config_digest}"
    output_root = Path(output_root)
    # Accept either the repository results root or the explicit Phase-B root
    # without silently producing ``phase_b/phase_b``.
    phase_root = output_root if output_root.name == "phase_b" else output_root / "phase_b"
    destination = phase_root / experiment / run_id
    destination.mkdir(parents=True, exist_ok=False)
    def stamped(frame: pd.DataFrame) -> pd.DataFrame:
        value = frame.copy()
        if "schema_version" not in value:
            value["schema_version"] = SCHEMA_VERSION
        if "protocol_id" not in value:
            value["protocol_id"] = SCHEMA_VERSION
        if "run_id" in value and "method_run_id" not in value:
            value["method_run_id"] = value["run_id"]
        value["bundle_id"] = run_id
        return value

    tables = {
        "runs": stamped(result.runs),
        "events": stamped(result.events),
        "checkpoints": stamped(result.checkpoints),
        "seed_summary": stamped(result.seed_summary),
        "trajectory": stamped(result.trajectory),
        "inference_summary": stamped(result.inference_summary),
    }
    parquet_engines = {
        name: _write_parquet(frame, destination / f"{name}.parquet")
        for name, frame in tables.items()
    }
    actual_device: str | None = None
    actual_hardware: str | None = None
    if not result.runs.empty and "device" in result.runs:
        devices = set(result.runs.device.dropna().astype(str))
        if len(devices) != 1:
            raise ValueError(f"a Phase-B bundle cannot mix execution devices: {devices}")
        actual_device = next(iter(devices))
    if not result.runs.empty and "hardware" in result.runs:
        hardware_values = set(result.runs.hardware.dropna().astype(str))
        if len(hardware_values) > 1:
            raise ValueError(
                f"a Phase-B bundle cannot mix hardware identities: {hardware_values}"
            )
        if hardware_values:
            actual_hardware = next(iter(hardware_values))
    metadata = runtime_metadata(
        project_root,
        actual_device=actual_device,
        actual_hardware=actual_hardware,
    )
    metadata["run_id"] = run_id
    metadata["experiment"] = experiment
    metadata["config"] = config
    metadata["compute_definition"] = {
        "normalization_examples": 128,
        "fe": "algorithm forward examples / 128",
        "be": "algorithm backward examples / 128",
        "pe": "FE + BE",
        "excluded_from_algorithm": ["validation", "oracle diagnostics"],
    }
    metadata["tables"] = {
        name: {
            "rows": len(frame),
            "columns": list(frame.columns),
            "parquet_engine": parquet_engines[name],
        }
        for name, frame in tables.items()
    }
    (destination / "metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    connection = duckdb.connect()
    try:
        for name, frame in tables.items():
            view_name = f"_{name}_frame"
            connection.register(view_name, frame)
            connection.execute(
                f'CREATE TABLE "{name}" AS SELECT * FROM "{view_name}"'
            )
        connection.execute(
            "CREATE TABLE summary AS SELECT * FROM seed_summary"
        )
        connection.execute(
            "CREATE TABLE inference AS SELECT * FROM inference_summary"
        )
        connection.execute(f"EXPORT DATABASE '{str(destination / 'duckdb_export')}' (FORMAT PARQUET)")
    finally:
        connection.close()
    return destination
