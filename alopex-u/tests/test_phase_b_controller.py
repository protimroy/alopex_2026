import json
import math
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from alopex_u.phase_b_compute import (
    expected_baseline_compute,
    expected_overlay_compute,
)
from alopex_u.phase_b_controller import (
    _bounded_gap_correction,
    run_phase_b_experiment,
    run_phase_b_method,
)
from alopex_u.phase_b_gate import confidence_gate
from alopex_u.phase_b_protocol import PhaseBConfig
from alopex_u.phase_b_support import (
    PhaseBObjective,
    load_phase_b_mnist,
    precompute_phase_b_schedule,
)


PROJECT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT.parent / "data"


def _tiny_config(
    *,
    regime: str = "medium",
    optimizer: str = "adamw",
    log_every: int = 1,
) -> PhaseBConfig:
    """One-event, exactly matched config backed by local MNIST data."""

    return PhaseBConfig(
        regime=regime,
        optimizer=optimizer,
        seeds=(11,),
        base_steps=1,
        continuation_steps=4,
        batch_size=8,
        verify_batch_size=8,
        optimization_size=32,
        verifier_size=16,
        validation_size=16,
        hidden_width=4,
        probe_directions=2,
        probe_interval=1,
        first_probe_step=1,
        checkpoints_pe=(0, 1 / 16, 7 / 16, 1 / 2),
        log_every=log_every,
        device="cpu",
        data_root=str(DATA_ROOT),
        download=False,
    )


def _forced_decision(passed: bool):
    base = torch.zeros(8)
    candidate_complete = torch.full((8,), -1.0 if passed else 0.0)
    candidate_known = torch.zeros(8)
    return confidence_gate(
        candidate_complete,
        base,
        candidate_known,
        base,
        noiseless_candidate_complete=candidate_complete,
        noiseless_base_complete=base,
        noiseless_candidate_known=candidate_known,
        noiseless_base_known=base,
    )


class PhaseBControllerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not (DATA_ROOT / "MNIST" / "raw" / "train-images-idx3-ubyte").exists():
            raise unittest.SkipTest("local MNIST files are unavailable")
        cls.data = load_phase_b_mnist(_tiny_config(regime="null"), torch.device("cpu"))

    def _schedule(self, config: PhaseBConfig):
        return precompute_phase_b_schedule(config, self.data, seed=11)

    def test_gap_gain_clips_large_proposals_without_inflating_small_ones(self) -> None:
        base = torch.tensor([1.0, 0.0])
        small = torch.tensor([0.1, 0.0])
        large = torch.tensor([10.0, 0.0])
        small_result = _bounded_gap_correction(small, base, 0.5, 0.5)
        large_result = _bounded_gap_correction(large, base, 0.5, 0.5)
        self.assertTrue(torch.allclose(small_result, torch.tensor([0.05, 0.0])))
        self.assertAlmostEqual(float(large_result.norm()), 0.5)

    def test_exact_overlay_and_baseline_ledgers(self) -> None:
        config = _tiny_config()
        schedule = self._schedule(config)
        overlay = run_phase_b_method("alopex_u", 11, config, self.data, schedule)
        known = run_phase_b_method("known", 11, config, self.data, schedule)
        full = run_phase_b_method("full_gradient", 11, config, self.data, schedule)
        self.assertIsNotNone(overlay)
        self.assertIsNotNone(known)
        self.assertIsNotNone(full)

        expected_overlay = expected_overlay_compute(config)
        expected_baseline = expected_baseline_compute(config)
        for tables, expected in (
            (overlay, expected_overlay),
            (known, expected_baseline),
            (full, expected_baseline),
        ):
            assert tables is not None
            run = tables.run
            self.assertEqual(run["algorithm_forward_examples"], expected.forward_examples)
            self.assertEqual(run["algorithm_backward_examples"], expected.backward_examples)
            self.assertEqual(run["algorithm_fe"], expected.fe)
            self.assertEqual(run["algorithm_be"], expected.be)
            self.assertEqual(run["algorithm_pe"], expected.pe)

        self.assertEqual(
            (expected_overlay.fe, expected_overlay.be, expected_overlay.pe),
            (0.4375, 0.0625, 0.5),
        )
        self.assertEqual(
            (expected_baseline.fe, expected_baseline.be, expected_baseline.pe),
            (0.25, 0.25, 0.5),
        )
        self.assertLessEqual(
            float(overlay.events[0]["gap_base_ratio"]),
            config.max_gap_base_ratio + 1e-6,
        )

    def test_full_oracle_uses_one_complete_gradient_evaluation_per_step(self) -> None:
        config = _tiny_config()
        schedule = self._schedule(config)
        original = PhaseBObjective.total_gradient_evaluation
        calls = []

        def counted(objective, theta, inputs, labels):
            calls.append((theta.numel(), len(labels)))
            return original(objective, theta, inputs, labels)

        with patch.object(PhaseBObjective, "total_gradient_evaluation", new=counted):
            tables = run_phase_b_method(
                "full_gradient", 11, config, self.data, schedule
            )
        self.assertIsNotNone(tables)
        assert tables is not None
        self.assertEqual(len(calls), config.continuation_steps)
        self.assertTrue(all(batch_size == config.batch_size for _, batch_size in calls))
        normalized = config.continuation_steps * config.batch_size / 128
        self.assertEqual(tables.run["algorithm_fe"], normalized)
        self.assertEqual(tables.run["algorithm_be"], normalized)

    def test_gate_passed_and_correction_applied_are_distinct_for_ungated(self) -> None:
        config = _tiny_config()
        schedule = self._schedule(config)

        with patch(
            "alopex_u.phase_b_controller._gate_candidate",
            return_value=_forced_decision(False),
        ):
            gated = run_phase_b_method(
                "alopex_u", 11, config, self.data, schedule
            )
            ungated = run_phase_b_method(
                "alopex_u_ungated", 11, config, self.data, schedule
            )
        self.assertIsNotNone(gated)
        self.assertIsNotNone(ungated)
        assert gated is not None and ungated is not None
        self.assertFalse(gated.events[0]["gate_passed"])
        self.assertFalse(gated.events[0]["correction_applied"])
        self.assertFalse(ungated.events[0]["gate_passed"])
        self.assertTrue(ungated.events[0]["correction_applied"])
        self.assertEqual(gated.run["gate_pass_count"], 0)
        self.assertEqual(gated.run["correction_applied_count"], 0)
        self.assertEqual(ungated.run["gate_pass_count"], 0)
        self.assertEqual(ungated.run["correction_applied_count"], 1)

        with patch(
            "alopex_u.phase_b_controller._gate_candidate",
            return_value=_forced_decision(True),
        ):
            accepted = run_phase_b_method(
                "alopex_u", 11, config, self.data, schedule
            )
        self.assertIsNotNone(accepted)
        assert accepted is not None
        self.assertTrue(accepted.events[0]["gate_passed"])
        self.assertTrue(accepted.events[0]["correction_applied"])

    def test_shuffled_permutation_is_nonidentity_deterministic_and_rng_isolated(self) -> None:
        config = _tiny_config()
        schedule = self._schedule(config)
        first = run_phase_b_method(
            "shuffled_residual", 11, config, self.data, schedule
        )
        # Executing a random-control run cannot advance the shuffled stream.
        run_phase_b_method("random_control", 11, config, self.data, schedule)
        second = run_phase_b_method(
            "shuffled_residual", 11, config, self.data, schedule
        )
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        assert first is not None and second is not None

        first_event = first.events[0]
        second_event = second.events[0]
        permutation = json.loads(first_event["permutation"])
        self.assertNotEqual(permutation, list(range(config.probe_directions)))
        self.assertEqual(first_event["permutation"], second_event["permutation"])
        for column in (
            "coefficient_mean",
            "coefficient_rms",
            "coefficient_std",
            "estimator_norm",
            "proposed_correction_norm",
        ):
            self.assertEqual(first_event[column], second_event[column])
        self.assertEqual(first_event["gate_passed"], second_event["gate_passed"])

    def test_checkpoints_carry_forward_last_completed_atomic_state(self) -> None:
        config = _tiny_config(log_every=99)
        result = run_phase_b_experiment(
            config,
            methods=("known", "alopex_u"),
            progress=False,
            data=self.data,
        )

        overlay = result.checkpoints[result.checkpoints.method == "adamw_u"]
        actual_by_requested = dict(
            zip(overlay.requested_pass_equiv, overlay.actual_pass_equiv)
        )
        self.assertEqual(
            actual_by_requested,
            {0.0: 0.0, 0.0625: 0.0, 0.4375: 0.0, 0.5: 0.5},
        )

        baseline = result.checkpoints[result.checkpoints.method == "adamw_known"]
        baseline_actual = dict(
            zip(baseline.requested_pass_equiv, baseline.actual_pass_equiv)
        )
        self.assertEqual(
            baseline_actual,
            {0.0: 0.0, 0.0625: 0.0, 0.4375: 0.375, 0.5: 0.5},
        )

    def test_logging_frequency_does_not_change_algorithm_compute(self) -> None:
        dense = _tiny_config(log_every=1)
        sparse = _tiny_config(log_every=99)
        dense_tables = run_phase_b_method(
            "alopex_u", 11, dense, self.data, self._schedule(dense)
        )
        sparse_tables = run_phase_b_method(
            "alopex_u", 11, sparse, self.data, self._schedule(sparse)
        )
        self.assertIsNotNone(dense_tables)
        self.assertIsNotNone(sparse_tables)
        assert dense_tables is not None and sparse_tables is not None
        for field in (
            "algorithm_forward_examples",
            "algorithm_backward_examples",
            "algorithm_examples",
            "algorithm_fe",
            "algorithm_be",
            "algorithm_pe",
        ):
            self.assertEqual(dense_tables.run[field], sparse_tables.run[field])

    def test_end_to_end_null_smoke(self) -> None:
        config = _tiny_config(regime="null")
        result = run_phase_b_experiment(
            config,
            methods=("known", "full_gradient", "alopex_u", "alopex_u_ungated"),
            progress=False,
            data=self.data,
        )
        self.assertEqual(set(result.runs.method_id), {"known", "full_gradient", "alopex_u", "alopex_u_ungated"})
        self.assertTrue(result.runs.gate_invariants_ok.all())
        u_event = result.events[result.events.method_id == "alopex_u"].iloc[0]
        self.assertTrue(bool(u_event.probe_performed))
        self.assertFalse(bool(u_event.gate_passed))
        self.assertFalse(bool(u_event.correction_applied))
        self.assertEqual(float(u_event.estimator_norm), 0.0)

    def test_end_to_end_noisy_smoke_is_finite_and_accounted(self) -> None:
        config = _tiny_config(regime="noisy")
        result = run_phase_b_experiment(
            config,
            methods=("known", "full_gradient", "alopex_u"),
            progress=False,
            data=self.data,
        )
        self.assertEqual(len(result.events), 1)
        event = result.events.iloc[0]
        self.assertTrue(math.isfinite(float(event.observed_complete_delta)))
        self.assertTrue(math.isfinite(float(event.observed_complete_se)))
        self.assertEqual(float(event.algorithm_pe), config.overlay_pe)
        self.assertEqual(len(result.seed_summary), 1)
        self.assertFalse(result.trajectory.empty)
        self.assertFalse(result.inference_summary.empty)

    def test_end_to_end_muon_smoke_restricts_overlay_and_completes(self) -> None:
        config = _tiny_config(regime="orthogonal", optimizer="muon")
        result = run_phase_b_experiment(
            config,
            methods=("known", "full_gradient", "alopex_u"),
            progress=False,
            data=self.data,
        )
        self.assertEqual(set(result.runs.optimizer), {"muon"})
        self.assertEqual(set(result.runs.algorithm_pe), {config.overlay_pe})
        self.assertEqual(len(result.events), 1)
        event = result.events.iloc[0]
        self.assertTrue(math.isfinite(float(event.estimator_gap_cosine)))
        self.assertTrue(math.isfinite(float(event.correction_negative_gap_cosine)))
        self.assertEqual(len(result.seed_summary), 1)

    def test_muon_medium_recovery_norm_uses_only_active_matrix_coordinates(self) -> None:
        config = _tiny_config(regime="medium", optimizer="muon")
        result = run_phase_b_experiment(
            config,
            methods=("known", "full_gradient", "alopex_u"),
            progress=False,
            data=self.data,
        )
        event = result.events.iloc[0]
        self.assertLessEqual(
            float(event.active_exact_gap_norm),
            float(event.exact_gap_norm) + 1e-12,
        )


if __name__ == "__main__":
    unittest.main()
