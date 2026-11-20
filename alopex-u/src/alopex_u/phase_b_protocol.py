"""Configuration and protocol constants for the Phase-B evidence campaign.

Phase B is intentionally additive.  The Phase-A :mod:`alopex_u.protocol`
module remains the source of truth for the original mechanics notebooks.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any, ClassVar


PHASE_B_PROTOCOL_ID = "phase_b_1"
PHASE_B_SCHEMA_ID = "phase_b_1"
PHASE_B_NORMALIZATION_BATCH_SIZE = 128

PHASE_B_REGIMES = (
    "null",
    "small",
    "medium",
    "strong",
    "orthogonal",
    "conflict",
    "noisy",
    "nondifferentiable",
)

PHASE_B_OPTIMIZERS = ("adamw", "muon")

PHASE_B_METHODS = (
    "known",
    "full_gradient",
    "alopex_u",
    "memoryless_residual",
    "alopex_u_ungated",
    "random_control",
    "shuffled_residual",
)


@dataclass(frozen=True)
class PhaseBConfig:
    """Decision-complete configuration for a Phase-B experiment.

    ``probe_interval`` is the cadence usually denoted ``K``.  It is distinct
    from ``probe_directions``: the qualifying protocol probes every eight base
    steps with six antithetic directions.  Keeping the two names explicit
    prevents an easy-to-miss compute-accounting error.
    """

    protocol_id: ClassVar[str] = PHASE_B_PROTOCOL_ID
    schema_id: ClassVar[str] = PHASE_B_SCHEMA_ID

    regime: str = "orthogonal"
    optimizer: str = "adamw"
    seeds: tuple[int, ...] = (11, 23, 37, 53, 71)

    base_steps: int = 120
    continuation_steps: int = 240
    batch_size: int = 128
    verify_batch_size: int = 256
    optimization_size: int = 10_000
    verifier_size: int = 2_000
    validation_size: int = 5_000
    hidden_width: int = 16

    probe_directions: int = 6
    probe_interval: int = 8
    first_probe_step: int = 1
    epsilon: float = 2e-2

    lr: float = 2e-3
    weight_decay: float = 1e-3
    gap_alpha: float = 0.5
    max_gap_base_ratio: float = 0.5

    memory_rho: float = 0.9
    uncertainty_beta: float = 0.95
    memory_delta: float = 1e-6

    gate_z: float = 1.645
    known_tolerance: float = 2e-3
    noise_std: float = 2e-2
    quantization: float = 2e-4

    checkpoints_pe: tuple[float, ...] = (0, 24, 48, 96, 192, 240, 384, 480)
    log_every: int = 1
    device: str = "auto"
    data_root: str | None = None
    download: bool = True
    output_dir: str = "results/phase_b"

    def __post_init__(self) -> None:
        object.__setattr__(self, "seeds", tuple(self.seeds))
        object.__setattr__(self, "checkpoints_pe", tuple(self.checkpoints_pe))

        if self.regime not in PHASE_B_REGIMES:
            raise ValueError(
                f"Unknown Phase-B regime {self.regime!r}; choose from {PHASE_B_REGIMES}"
            )
        if self.optimizer not in PHASE_B_OPTIMIZERS:
            raise ValueError(
                f"Unknown optimizer {self.optimizer!r}; choose from {PHASE_B_OPTIMIZERS}"
            )
        if self.optimizer == "muon" and self.regime not in {"medium", "orthogonal"}:
            raise ValueError("Phase-B Muon experiments are defined only for medium and orthogonal")
        if not self.seeds:
            raise ValueError("seeds must not be empty")
        if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in self.seeds):
            raise TypeError("every seed must be an integer")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be unique so that seed-level inference is valid")

        positive_integer_fields = {
            "base_steps": self.base_steps,
            "continuation_steps": self.continuation_steps,
            "batch_size": self.batch_size,
            "verify_batch_size": self.verify_batch_size,
            "optimization_size": self.optimization_size,
            "verifier_size": self.verifier_size,
            "validation_size": self.validation_size,
            "hidden_width": self.hidden_width,
            "probe_directions": self.probe_directions,
            "probe_interval": self.probe_interval,
            "first_probe_step": self.first_probe_step,
            "log_every": self.log_every,
        }
        for name, value in positive_integer_fields.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.first_probe_step > self.base_steps:
            raise ValueError("first_probe_step must fall within the base run")
        if self.optimization_size < self.batch_size:
            raise ValueError("optimization_size must be at least batch_size")
        if self.verifier_size < self.verify_batch_size:
            raise ValueError("verifier_size must be at least verify_batch_size")

        positive_float_fields = {
            "epsilon": self.epsilon,
            "lr": self.lr,
            "memory_delta": self.memory_delta,
            "gate_z": self.gate_z,
            "quantization": self.quantization,
        }
        for name, value in positive_float_fields.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        nonnegative_float_fields = {
            "weight_decay": self.weight_decay,
            "known_tolerance": self.known_tolerance,
            "noise_std": self.noise_std,
        }
        for name, value in nonnegative_float_fields.items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name, value in {
            "gap_alpha": self.gap_alpha,
            "max_gap_base_ratio": self.max_gap_base_ratio,
            "memory_rho": self.memory_rho,
            "uncertainty_beta": self.uncertainty_beta,
        }.items():
            if not math.isfinite(value) or not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must lie in (0, 1]")

        if not self.checkpoints_pe:
            raise ValueError("checkpoints_pe must not be empty")
        if any(
            isinstance(checkpoint, bool)
            or not isinstance(checkpoint, (int, float))
            or not math.isfinite(checkpoint)
            or checkpoint < 0
            for checkpoint in self.checkpoints_pe
        ):
            raise ValueError("checkpoints_pe must contain finite nonnegative numbers")
        if tuple(sorted(set(self.checkpoints_pe))) != self.checkpoints_pe:
            raise ValueError("checkpoints_pe must be strictly increasing")
        if self.continuation_steps != self.compute_matched_baseline_steps:
            raise ValueError(
                "continuation_steps is not compute matched: expected "
                f"{self.compute_matched_baseline_steps}, got {self.continuation_steps}"
            )
        if self.checkpoints_pe[-1] > self.overlay_pe:
            raise ValueError("checkpoints_pe cannot extend beyond the overlay compute budget")

    @property
    def probe_steps(self) -> tuple[int, ...]:
        """One-indexed base steps on which a fresh probe event is performed."""
        return tuple(
            range(self.first_probe_step, self.base_steps + 1, self.probe_interval)
        )

    @property
    def probe_events(self) -> int:
        return len(self.probe_steps)

    @property
    def ordinary_step_pe(self) -> float:
        return 2.0 * self.batch_size / PHASE_B_NORMALIZATION_BATCH_SIZE

    @property
    def probe_overhead_pe(self) -> float:
        probe_fe = (
            2 * self.probe_directions * self.batch_size
            / PHASE_B_NORMALIZATION_BATCH_SIZE
        )
        verification_fe = (
            2 * self.verify_batch_size / PHASE_B_NORMALIZATION_BATCH_SIZE
        )
        return probe_fe + verification_fe

    @property
    def probe_step_pe(self) -> float:
        return self.ordinary_step_pe + self.probe_overhead_pe

    @property
    def overlay_pe(self) -> float:
        return self.base_steps * self.ordinary_step_pe + self.probe_events * self.probe_overhead_pe

    @property
    def compute_matched_baseline_steps(self) -> int:
        steps = self.overlay_pe / self.ordinary_step_pe
        if not float(steps).is_integer():
            raise ValueError(
                "the configured overlay budget cannot be matched by whole base-optimizer steps"
            )
        return int(steps)

    @property
    def baseline_steps(self) -> int:
        """Backward-compatible name for the compute-matched continuation."""
        return self.continuation_steps

    @property
    def train_size(self) -> int:
        """Backward-compatible name for the optimization pool size."""
        return self.optimization_size

    def should_probe(self, step: int) -> bool:
        """Return whether a one-indexed base step is a scheduled probe event."""
        if isinstance(step, bool) or not isinstance(step, int) or step <= 0:
            raise ValueError("step must be a positive one-indexed integer")
        return step <= self.base_steps and step in self.probe_steps

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["seeds"] = list(self.seeds)
        value["checkpoints_pe"] = list(self.checkpoints_pe)
        value["protocol_id"] = self.protocol_id
        value["schema_id"] = self.schema_id
        value["probe_steps"] = list(self.probe_steps)
        value["baseline_steps"] = self.baseline_steps
        return value

    @classmethod
    def smoke(cls, *, regime: str = "orthogonal", optimizer: str = "adamw") -> "PhaseBConfig":
        """Return a one-seed, one-probe, exactly compute-matched smoke config."""
        return cls(
            regime=regime,
            optimizer=optimizer,
            seeds=(11,),
            base_steps=8,
            continuation_steps=16,
            optimization_size=1_536,
            verifier_size=512,
            validation_size=1_024,
            checkpoints_pe=(0, 24, 32),
        )

    def with_overrides(self, **changes: Any) -> "PhaseBConfig":
        """Typed convenience wrapper around :func:`dataclasses.replace`."""
        return replace(self, **changes)
