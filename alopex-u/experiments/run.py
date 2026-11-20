"""CLI entry point for ALOPEX-U MNIST regimes."""

from __future__ import annotations

import argparse
from pathlib import Path

from alopex_u import ExperimentConfig, METHODS, REGIMES, run_experiment
from alopex_u.analytics_bridge import save_results


def main(default_regime: str = "medium") -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--regime", choices=REGIMES, default=default_regime)
    parser.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    config = ExperimentConfig(
        regime=args.regime,
        optimizer=args.optimizer,
        seeds=(11,) if args.quick else (11, 23, 37, 53, 71),
        steps=12 if args.quick else 120,
        train_size=2_048 if args.quick else 12_000,
        validation_size=1_024 if args.quick else 5_000,
        hidden_width=16 if args.quick else 64,
        probes=6 if args.quick else 12,
        epsilon=0.05 if args.regime in {"noisy", "nondifferentiable"} else 0.02,
        data_root=args.data_root,
        output_dir=args.output_dir,
    )
    methods = tuple(method for method in METHODS if not (
        args.regime == "nondifferentiable" and method == "adamw_full"
    ))
    results = run_experiment(config, methods)
    stem = f"{args.optimizer}_{args.regime}_mnist"
    paths, summary = save_results(results, Path(args.output_dir), stem, config.as_dict())
    print(summary.to_string(index=False))
    print("Saved", *paths)


if __name__ == "__main__":
    main()
