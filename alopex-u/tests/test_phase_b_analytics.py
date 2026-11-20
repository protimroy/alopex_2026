import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from alopex_u.phase_b_analytics import (
    PhaseBResult,
    gap_closure,
    evaluate_v0_1_definition,
    locf_value,
    materialize_budget_checkpoints,
    normalized_locf_auc,
    paired_descriptive,
    save_phase_b_bundle,
)


class PhaseBAnalyticsTest(unittest.TestCase):
    def setUp(self):
        self.history = pd.DataFrame(
            {
                "run_id": ["r"] * 3,
                "regime": ["medium"] * 3,
                "optimizer": ["adamw"] * 3,
                "method": ["adamw_u"] * 3,
                "seed": [11] * 3,
                "base_step": [0, 1, 2],
                "pass_equiv": [0.0, 2.0, 6.0],
                "complete_loss": [4.0, 3.0, 1.0],
            }
        )

    def test_locf_and_auc_do_not_interpolate_atomic_work(self):
        self.assertEqual(locf_value(self.history, 5.0), 3.0)
        # 4 for [0,2), 3 for [2,6): (8 + 12) / 6
        self.assertAlmostEqual(normalized_locf_auc(self.history, 6.0), 20.0 / 6.0)
        checkpoints = materialize_budget_checkpoints(self.history, [0, 5, 6])
        self.assertEqual(checkpoints.base_step.tolist(), [0, 1, 2])
        self.assertEqual(checkpoints.actual_pass_equiv.tolist(), [0.0, 2.0, 6.0])

    def test_gap_closure_denominator_policy(self):
        self.assertAlmostEqual(gap_closure(10.0, 8.0, 6.0), 0.5)
        self.assertTrue(np.isnan(gap_closure(10.0, 8.0, 10.0)))
        self.assertTrue(np.isnan(gap_closure(10.0, 8.0, 11.0)))

    def test_exact_sign_test(self):
        stats = paired_descriptive([1, 2, 3, 4, 5])
        self.assertEqual(stats["positive"], 5)
        self.assertEqual(stats["sign_p_one_sided"], 1 / 32)

    def test_sign_test_removes_ties_and_respects_lower_is_better(self):
        stats = paired_descriptive([1.0, 0.0, -1.0], favorable_direction="lower")
        self.assertEqual(stats["ties"], 1)
        self.assertEqual(stats["sign_n"], 2)
        self.assertEqual(stats["favorable"], 1)
        self.assertEqual(stats["sign_p_one_sided"], 0.75)

    def test_bundle_export_never_reuses_directory(self):
        frame = self.history.copy()
        result = PhaseBResult(frame.iloc[:1], frame.iloc[:0], frame, frame.iloc[:1])
        with tempfile.TemporaryDirectory() as temporary:
            first = save_phase_b_bundle(result, temporary, "test", {"x": 1}, Path(__file__).parents[1])
            second = save_phase_b_bundle(result, temporary, "test", {"x": 1}, Path(__file__).parents[1])
            self.assertNotEqual(first, second)
            self.assertTrue((first / "runs.parquet").exists())
            self.assertTrue((first / "trajectory.parquet").exists())
            self.assertTrue((first / "inference_summary.parquet").exists())
            self.assertTrue((first / "metadata.json").exists())

    def test_bundle_falls_back_to_duckdb_when_parquet_engine_is_unavailable(self):
        frame = self.history.copy()
        result = PhaseBResult(frame.iloc[:1], frame.iloc[:0], frame, frame.iloc[:1])
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(
                pd.DataFrame,
                "to_parquet",
                side_effect=ImportError("no pandas parquet engine"),
            ):
                destination = save_phase_b_bundle(
                    result,
                    temporary,
                    "fallback",
                    {"x": 1},
                    Path(__file__).parents[1],
                )
            self.assertTrue((destination / "runs.parquet").exists())
            restored = pd.read_parquet(destination / "runs.parquet")
            self.assertEqual(len(restored), 1)

    def test_definition_of_done_fails_closed_and_can_pass_complete_evidence(self):
        experiments = [
            ("adamw", regime)
            for regime in (
                "null",
                "small",
                "medium",
                "strong",
                "orthogonal",
                "conflict",
                "noisy",
                "nondifferentiable",
            )
        ] + [("muon", "medium"), ("muon", "orthogonal")]
        seeds = (11, 23, 37, 53, 71)
        summary = pd.DataFrame(
            [
                {
                    "schema_version": "phase_b_1",
                    "protocol_id": "phase_b_1",
                    "optimizer": optimizer,
                    "regime": regime,
                    "seed": seed,
                    "compute_relative_degradation": -0.01,
                    "median_estimator_gap_cosine": 0.2,
                    "compute_endpoint_effect": 0.1,
                    "compute_auc_effect": 0.1,
                    "same_step_gap_closure": 0.3,
                    "u_true_improvement_yield": 0.8,
                    "random_true_improvement_yield": 0.2,
                    "shuffled_true_improvement_yield": 0.3,
                }
                for optimizer, regime in experiments
                for seed in seeds
            ]
        )
        events = pd.DataFrame(
            {
                "schema_version": ["phase_b_1"] * 75,
                "protocol_id": ["phase_b_1"] * 75,
                "optimizer": ["adamw"] * 75,
                "regime": ["null"] * 75,
                "method": ["adamw_u"] * 75,
                "seed": [seed for seed in seeds for _ in range(15)],
                "probe_performed": [True] * 75,
                "gate_passed": [False] * 75,
            }
        )
        runs = pd.DataFrame(
            {
                "schema_version": ["phase_b_1"] * 5,
                "protocol_id": ["phase_b_1"] * 5,
                "optimizer": ["adamw"] * 5,
                "regime": ["null"] * 5,
                "method": ["adamw_u"] * 5,
                "seed": list(seeds),
                "gate_invariants_ok": [True] * 5,
            }
        )
        report = evaluate_v0_1_definition(summary, events, runs)
        self.assertTrue(bool(report.iloc[-1].passed))
        incomplete = evaluate_v0_1_definition(summary.iloc[:-1], events, runs)
        self.assertFalse(bool(incomplete.iloc[-1].passed))


if __name__ == "__main__":
    unittest.main()
