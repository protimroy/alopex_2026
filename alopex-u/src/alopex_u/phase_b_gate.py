"""Paired per-example confidence gate for ALOPEX-U Phase B."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor


@dataclass(frozen=True)
class PairedBound:
    """Summary of candidate-minus-base paired differences."""

    mean: float
    standard_error: float
    upper_bound: float
    sample_count: int


@dataclass(frozen=True)
class ConfidenceGateDecision:
    """Observed gate result and its noiseless fresh-batch classification."""

    gate_passed: bool
    complete_passed: bool
    known_passed: bool
    observed_complete: PairedBound
    observed_known: PairedBound
    truth_passed: bool | None
    truth_complete_passed: bool | None
    truth_known_passed: bool | None
    noiseless_confidence_passed: bool | None
    noiseless_complete: PairedBound | None
    noiseless_known: PairedBound | None
    false_acceptance: bool | None
    false_rejection: bool | None

    @property
    def accepted(self) -> bool:
        """Compatibility spelling for simple gate consumers."""

        return self.gate_passed


def _as_vector(value: Tensor, name: str) -> Tensor:
    result = torch.as_tensor(value).detach().reshape(-1).to(dtype=torch.float64, device="cpu")
    if result.numel() < 1:
        raise ValueError(f"{name} must contain at least one per-example loss")
    if not torch.isfinite(result).all():
        raise ValueError(f"{name} contains a non-finite loss")
    return result


def paired_upper_bound(
    candidate: Tensor,
    base: Tensor,
    *,
    z: float = 1.645,
) -> PairedBound:
    """Upper confidence bound for the mean paired candidate-minus-base delta."""

    if z < 0 or not math.isfinite(z):
        raise ValueError("z must be finite and non-negative")
    candidate_values = _as_vector(candidate, "candidate")
    base_values = _as_vector(base, "base")
    if candidate_values.shape != base_values.shape:
        raise ValueError("candidate and base losses must have matching per-example shapes")
    differences = candidate_values - base_values
    count = differences.numel()
    mean = float(differences.mean().item())
    if count == 1:
        standard_error = 0.0
    else:
        standard_error = float(differences.std(unbiased=True).div(math.sqrt(count)).item())
    return PairedBound(
        mean=mean,
        standard_error=standard_error,
        upper_bound=mean + z * standard_error,
        sample_count=count,
    )


def _require_all_or_none(values: tuple[Tensor | None, ...]) -> bool:
    present = tuple(value is not None for value in values)
    if any(present) and not all(present):
        raise ValueError("provide all four noiseless loss tensors or none of them")
    return all(present)


def confidence_gate(
    observed_candidate_complete: Tensor,
    observed_base_complete: Tensor,
    observed_candidate_known: Tensor,
    observed_base_known: Tensor,
    *,
    noiseless_candidate_complete: Tensor | None = None,
    noiseless_base_complete: Tensor | None = None,
    noiseless_candidate_known: Tensor | None = None,
    noiseless_base_known: Tensor | None = None,
    z: float = 1.645,
    known_tolerance: float = 2e-3,
    margin: float = 0.0,
) -> ConfidenceGateDecision:
    """Apply the predeclared two-constraint Phase-B gate.

    Deltas use ``candidate - base``.  The observed correction is accepted iff
    ``mean(delta J) + z*SE(delta J) < -margin`` and
    ``mean(delta L_known) + z*SE(delta L_known) <= known_tolerance``.

    When noiseless values for the same fresh batch are supplied, false
    acceptance/rejection are classified against the actual batch-mean safety
    constraints.  ``noiseless_confidence_passed`` is also reported to make the
    effect of the confidence adjustment separately auditable.
    """

    if margin < 0 or not math.isfinite(margin):
        raise ValueError("margin must be finite and non-negative")
    if not math.isfinite(known_tolerance):
        raise ValueError("known_tolerance must be finite")

    observed_complete = paired_upper_bound(
        observed_candidate_complete, observed_base_complete, z=z
    )
    observed_known = paired_upper_bound(observed_candidate_known, observed_base_known, z=z)
    if observed_complete.sample_count != observed_known.sample_count:
        raise ValueError("complete and known losses must describe the same verification examples")
    complete_passed = observed_complete.upper_bound < -margin
    known_passed = observed_known.upper_bound <= known_tolerance
    gate_passed = bool(complete_passed and known_passed)

    truth_values = (
        noiseless_candidate_complete,
        noiseless_base_complete,
        noiseless_candidate_known,
        noiseless_base_known,
    )
    has_truth = _require_all_or_none(truth_values)
    if not has_truth:
        return ConfidenceGateDecision(
            gate_passed=gate_passed,
            complete_passed=bool(complete_passed),
            known_passed=bool(known_passed),
            observed_complete=observed_complete,
            observed_known=observed_known,
            truth_passed=None,
            truth_complete_passed=None,
            truth_known_passed=None,
            noiseless_confidence_passed=None,
            noiseless_complete=None,
            noiseless_known=None,
            false_acceptance=None,
            false_rejection=None,
        )

    assert noiseless_candidate_complete is not None
    assert noiseless_base_complete is not None
    assert noiseless_candidate_known is not None
    assert noiseless_base_known is not None
    noiseless_complete = paired_upper_bound(
        noiseless_candidate_complete, noiseless_base_complete, z=z
    )
    noiseless_known = paired_upper_bound(
        noiseless_candidate_known, noiseless_base_known, z=z
    )
    if (
        noiseless_complete.sample_count != observed_complete.sample_count
        or noiseless_known.sample_count != observed_known.sample_count
    ):
        raise ValueError("observed and noiseless losses must describe the same verification examples")
    # Truth uses the realized fresh-batch means.  Sampling uncertainty belongs
    # to the online decision, not to the oracle label used for FAR/FRR.
    truth_complete_passed = noiseless_complete.mean < -margin
    truth_known_passed = noiseless_known.mean <= known_tolerance
    truth_passed = bool(truth_complete_passed and truth_known_passed)
    noiseless_confidence_passed = bool(
        noiseless_complete.upper_bound < -margin
        and noiseless_known.upper_bound <= known_tolerance
    )
    return ConfidenceGateDecision(
        gate_passed=gate_passed,
        complete_passed=bool(complete_passed),
        known_passed=bool(known_passed),
        observed_complete=observed_complete,
        observed_known=observed_known,
        truth_passed=truth_passed,
        truth_complete_passed=bool(truth_complete_passed),
        truth_known_passed=bool(truth_known_passed),
        noiseless_confidence_passed=noiseless_confidence_passed,
        noiseless_complete=noiseless_complete,
        noiseless_known=noiseless_known,
        false_acceptance=bool(gate_passed and not truth_passed),
        false_rejection=bool((not gate_passed) and truth_passed),
    )


# Descriptive alias used by some experiment code.
paired_confidence_gate = confidence_gate


__all__ = [
    "ConfidenceGateDecision",
    "PairedBound",
    "confidence_gate",
    "paired_confidence_gate",
    "paired_upper_bound",
]
