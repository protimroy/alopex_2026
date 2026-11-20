"""Exact, example-based compute accounting for the Phase-B protocol."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .phase_b_protocol import PhaseBConfig


COMPUTE_SPLITS = ("algorithm", "validation", "oracle")
PHASE_B_NORMALIZATION_BATCH_SIZE = 128


@dataclass(frozen=True)
class ComputeTotals:
    """Immutable totals for one compute split."""

    forward_examples: int
    backward_examples: int
    normalization_batch_size: int = 128
    wall_seconds: float = 0.0

    @property
    def fe(self) -> float:
        return self.forward_examples / self.normalization_batch_size

    @property
    def be(self) -> float:
        return self.backward_examples / self.normalization_batch_size

    @property
    def pe(self) -> float:
        return self.fe + self.be

    @property
    def examples(self) -> int:
        return self.forward_examples + self.backward_examples

    def as_dict(self) -> dict[str, float | int]:
        return {
            "forward_examples": self.forward_examples,
            "backward_examples": self.backward_examples,
            "examples": self.examples,
            "fe": self.fe,
            "be": self.be,
            "pe": self.pe,
            "wall_seconds": self.wall_seconds,
        }


@dataclass
class _MutableTotals:
    forward_examples: int = 0
    backward_examples: int = 0
    wall_seconds: float = 0.0


class ComputeLedger:
    """Track exact example counts without charging diagnostics to the algorithm.

    Counts are stored as integers and normalized only when read.  This avoids
    rounding drift when verification batches differ from optimization batches.
    ``fe``, ``be`` and ``pe`` are aliases for the algorithm split, which is the
    budget used for compute matching.
    """

    def __init__(self, normalization_batch_size: int = 128) -> None:
        if (
            isinstance(normalization_batch_size, bool)
            or not isinstance(normalization_batch_size, int)
            or normalization_batch_size <= 0
        ):
            raise ValueError("normalization_batch_size must be a positive integer")
        self.normalization_batch_size = normalization_batch_size
        self._splits = {name: _MutableTotals() for name in COMPUTE_SPLITS}

    def _split(self, split: str) -> _MutableTotals:
        try:
            return self._splits[split]
        except KeyError as error:
            raise ValueError(
                f"Unknown compute split {split!r}; choose from {COMPUTE_SPLITS}"
            ) from error

    @staticmethod
    def _validated_examples(examples: int, calls: int) -> int:
        if isinstance(examples, bool) or not isinstance(examples, int) or examples < 0:
            raise ValueError("examples must be a nonnegative integer")
        if isinstance(calls, bool) or not isinstance(calls, int) or calls < 0:
            raise ValueError("calls must be a nonnegative integer")
        return examples * calls

    def record_forward(self, examples: int, *, split: str = "algorithm", calls: int = 1) -> None:
        self._split(split).forward_examples += self._validated_examples(examples, calls)

    def record_backward(self, examples: int, *, split: str = "algorithm", calls: int = 1) -> None:
        self._split(split).backward_examples += self._validated_examples(examples, calls)

    def record(
        self,
        *,
        forward_examples: int = 0,
        backward_examples: int = 0,
        split: str = "algorithm",
    ) -> None:
        self.record_forward(forward_examples, split=split)
        self.record_backward(backward_examples, split=split)

    def add_wall_time(self, seconds: float, *, split: str = "algorithm") -> None:
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("seconds must be finite and nonnegative")
        self._split(split).wall_seconds += seconds

    def record_base_step(self, batch_size: int | None = None) -> None:
        size = self.normalization_batch_size if batch_size is None else batch_size
        self.record(forward_examples=size, backward_examples=size)

    def record_probe_event(
        self,
        *,
        directions: int,
        probe_batch_size: int | None = None,
        verify_batch_size: int,
    ) -> None:
        """Charge antithetic probes and paired base/candidate verification."""
        probe_size = (
            self.normalization_batch_size if probe_batch_size is None else probe_batch_size
        )
        if isinstance(directions, bool) or not isinstance(directions, int) or directions <= 0:
            raise ValueError("directions must be a positive integer")
        self.record_forward(probe_size, calls=2 * directions)
        self.record_forward(verify_batch_size, calls=2)

    def totals(self, split: str = "algorithm") -> ComputeTotals:
        values = self._split(split)
        return ComputeTotals(
            forward_examples=values.forward_examples,
            backward_examples=values.backward_examples,
            normalization_batch_size=self.normalization_batch_size,
            wall_seconds=values.wall_seconds,
        )

    @property
    def algorithm(self) -> ComputeTotals:
        return self.totals("algorithm")

    @property
    def validation(self) -> ComputeTotals:
        return self.totals("validation")

    @property
    def oracle(self) -> ComputeTotals:
        return self.totals("oracle")

    @property
    def fe(self) -> float:
        return self.algorithm.fe

    @property
    def be(self) -> float:
        return self.algorithm.be

    @property
    def pe(self) -> float:
        return self.algorithm.pe

    def as_dict(self) -> dict[str, Any]:
        return {
            "normalization_batch_size": self.normalization_batch_size,
            **{
                split: self.totals(split).as_dict()
                for split in COMPUTE_SPLITS
            },
        }


def expected_overlay_compute(config: "PhaseBConfig") -> ComputeTotals:
    """Return the exact algorithm budget of a qualifying overlay/control run."""
    forward_examples = config.base_steps * config.batch_size
    forward_examples += config.probe_events * (
        2 * config.probe_directions * config.batch_size
        + 2 * config.verify_batch_size
    )
    backward_examples = config.base_steps * config.batch_size
    return ComputeTotals(
        forward_examples,
        backward_examples,
        PHASE_B_NORMALIZATION_BATCH_SIZE,
    )


def expected_baseline_compute(config: "PhaseBConfig") -> ComputeTotals:
    """Return the exact algorithm budget of a known/full-gradient continuation."""
    examples = config.continuation_steps * config.batch_size
    return ComputeTotals(examples, examples, PHASE_B_NORMALIZATION_BATCH_SIZE)
