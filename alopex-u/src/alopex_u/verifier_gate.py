"""Fresh-minibatch safety gate."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GateDecision:
    accepted: bool
    complete_improvement: float
    known_damage: float


def verifier_gate(
    candidate_complete: float,
    base_complete: float,
    candidate_known: float,
    base_known: float,
    margin: float = 0.0,
    known_tolerance: float = 0.0,
) -> GateDecision:
    improvement = base_complete - candidate_complete
    damage = candidate_known - base_known
    accepted = improvement > margin and damage <= known_tolerance
    return GateDecision(bool(accepted), float(improvement), float(damage))

