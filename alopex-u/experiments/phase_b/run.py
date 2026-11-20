"""Command-line entry point for one Phase-B experiment.

Smoke mode is the default.  The long five-seed campaign starts only when the
caller passes ``--evidence`` explicitly.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from alopex_u import PhaseBConfig, run_phase_b_experiment, save_phase_b_bundle


EXPERIMENTS = {
    "adamw_null": ("null", "adamw"),
    "adamw_small": ("small", "adamw"),
    "adamw_medium": ("medium", "adamw"),
    "adamw_strong": ("strong", "adamw"),
    "adamw_orthogonal": ("orthogonal", "adamw"),
    "adamw_conflict": ("conflict", "adamw"),
    "adamw_noisy": ("noisy", "adamw"),
    "adamw_nondifferentiable": ("nondifferentiable", "adamw"),
    "muon_medium": ("medium", "muon"),
    "muon_orthogonal": ("orthogonal", "muon"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=tuple(EXPERIMENTS))
    parser.add_argument(
        "--evidence",
        action="store_true",
        help="run the frozen five-seed evidence configuration (long)",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-root", default="results")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    regime, optimizer = EXPERIMENTS[args.experiment]
    config = (
        PhaseBConfig(regime=regime, optimizer=optimizer, device=args.device)
        if args.evidence
        else PhaseBConfig.smoke(regime=regime, optimizer=optimizer).with_overrides(
            device=args.device
        )
    )
    result = run_phase_b_experiment(config)
    print(result.runs.to_string(index=False))
    print(result.seed_summary.to_string(index=False))
    print(result.inference_summary.to_string(index=False))
    if not args.no_save:
        destination = save_phase_b_bundle(
            result,
            args.output_root,
            args.experiment,
            config.as_dict(),
            Path(__file__).resolve().parents[2],
        )
        print(f"Saved {destination}")


if __name__ == "__main__":
    main()
