"""Legacy Phase-A configuration retained for mechanics reproducibility."""

from dataclasses import asdict, dataclass
from typing import Any


REGIMES = (
    "null",
    "small",
    "medium",
    "strong",
    "aligned",
    "orthogonal",
    "conflicting",
    "noisy",
    "nondifferentiable",
)

METHODS = (
    "adamw_known",
    "adamw_full",
    "adamw_random",
    "adamw_extra_forwards",
    "adamw_memoryless_gap",
    "adamw_u_no_gate",
    "adamw_u",
    "pure_bia",
)


@dataclass
class ExperimentConfig:
    regime: str = "medium"
    optimizer: str = "adamw"
    seeds: tuple[int, ...] = (11,)
    steps: int = 12
    batch_size: int = 128
    verify_batch_size: int = 256
    train_size: int = 2_048
    validation_size: int = 1_024
    hidden_width: int = 16
    probes: int = 6
    epsilon: float = 2e-2
    lr: float = 2e-3
    weight_decay: float = 1e-3
    gap_alpha: float = 0.5
    max_gap_base_ratio: float = 0.5
    memory_rho: float = 0.9
    uncertainty_beta: float = 0.95
    memory_delta: float = 1e-6
    gate_margin: float = 0.0
    known_tolerance: float = 2e-3
    noise_std: float = 2e-2
    quantization: float = 2e-4
    log_every: int = 1
    device: str = "auto"
    data_root: str | None = None
    download: bool = True
    output_dir: str = "results"

    def __post_init__(self) -> None:
        if self.regime not in REGIMES:
            raise ValueError(f"Unknown regime {self.regime!r}; choose from {REGIMES}")
        if self.probes < 4:
            raise ValueError("At least four probes are required for the structured basis")
        if self.steps < 1 or not self.seeds:
            raise ValueError("steps and seeds must be non-empty")

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["seeds"] = list(self.seeds)
        return value


def lambda_for(regime: str) -> float:
    return {
        "null": 0.0,
        "small": 0.05,
        "medium": 0.25,
        "strong": 1.0,
        "aligned": 0.25,
        "orthogonal": 0.25,
        "conflicting": 0.5,
        "noisy": 0.25,
        "nondifferentiable": 0.25,
    }[regime]
