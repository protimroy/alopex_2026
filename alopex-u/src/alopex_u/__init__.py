"""ALOPEX-U research interfaces.

The Phase-A API remains importable for reproducibility.  New experiments
should use the additive ``phase_b_1`` interfaces; package version 0.0.1 does
not claim that the public v0.1 evidence milestone has been reached.
"""

from .protocol import ExperimentConfig, METHODS, REGIMES
from .phase_b_analytics import (
    PhaseBResult,
    build_inference_summary,
    evaluate_v0_1_definition,
    save_phase_b_bundle,
)
from .phase_b_compute import ComputeLedger
from .phase_b_controller import run_phase_b_experiment
from .phase_b_protocol import (
    PHASE_B_METHODS,
    PHASE_B_OPTIMIZERS,
    PHASE_B_PROTOCOL_ID,
    PHASE_B_REGIMES,
    PHASE_B_SCHEMA_ID,
    PhaseBConfig,
)
from .step_controller import run_experiment, run_method

__all__ = [
    "ComputeLedger",
    "ExperimentConfig",
    "METHODS",
    "PHASE_B_METHODS",
    "PHASE_B_OPTIMIZERS",
    "PHASE_B_PROTOCOL_ID",
    "PHASE_B_REGIMES",
    "PHASE_B_SCHEMA_ID",
    "PhaseBConfig",
    "PhaseBResult",
    "REGIMES",
    "build_inference_summary",
    "evaluate_v0_1_definition",
    "run_experiment",
    "run_method",
    "run_phase_b_experiment",
    "save_phase_b_bundle",
]
