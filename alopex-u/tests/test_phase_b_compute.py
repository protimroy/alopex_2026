import unittest

from alopex_u.phase_b_compute import (
    ComputeLedger,
    expected_baseline_compute,
    expected_overlay_compute,
)
from alopex_u.phase_b_protocol import (
    PHASE_B_PROTOCOL_ID,
    PHASE_B_SCHEMA_ID,
    PhaseBConfig,
)


class PhaseBProtocolTest(unittest.TestCase):
    def test_evidence_defaults_and_probe_schedule(self):
        config = PhaseBConfig()
        self.assertEqual(config.seeds, (11, 23, 37, 53, 71))
        self.assertEqual(config.probe_directions, 6)
        self.assertEqual(config.probe_interval, 8)
        self.assertEqual(config.probe_steps, tuple(range(1, 114, 8)))
        self.assertEqual(config.probe_events, 15)
        self.assertEqual(config.gap_alpha, 0.5)
        self.assertEqual(config.max_gap_base_ratio, 0.5)
        self.assertEqual(
            (config.optimization_size, config.verifier_size, config.validation_size),
            (10_000, 2_000, 5_000),
        )
        self.assertEqual(config.continuation_steps, 240)
        self.assertEqual(config.baseline_steps, 240)
        self.assertEqual(config.protocol_id, PHASE_B_PROTOCOL_ID)
        self.assertEqual(config.schema_id, PHASE_B_SCHEMA_ID)

    def test_inconsistent_compute_match_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "not compute matched"):
            PhaseBConfig(continuation_steps=239)

    def test_muon_scope_is_bounded(self):
        with self.assertRaisesRegex(ValueError, "Muon"):
            PhaseBConfig(regime="strong", optimizer="muon")

    def test_pools_must_hold_a_full_unique_batch(self):
        with self.assertRaisesRegex(ValueError, "optimization_size"):
            PhaseBConfig(optimization_size=127)
        with self.assertRaisesRegex(ValueError, "verifier_size"):
            PhaseBConfig(verifier_size=255)


class ComputeLedgerTest(unittest.TestCase):
    def test_hand_checked_step_and_block_costs(self):
        config = PhaseBConfig()

        ordinary = ComputeLedger(config.batch_size)
        ordinary.record_base_step(config.batch_size)
        self.assertEqual(ordinary.pe, 2.0)

        probe_step = ComputeLedger(config.batch_size)
        probe_step.record_base_step(config.batch_size)
        probe_step.record_probe_event(
            directions=config.probe_directions,
            probe_batch_size=config.batch_size,
            verify_batch_size=config.verify_batch_size,
        )
        self.assertEqual(probe_step.pe, 18.0)

        block = ComputeLedger(config.batch_size)
        for _ in range(8):
            block.record_base_step(config.batch_size)
        block.record_probe_event(
            directions=config.probe_directions,
            probe_batch_size=config.batch_size,
            verify_batch_size=config.verify_batch_size,
        )
        self.assertEqual(block.pe, 32.0)

    def test_phase_b_totals_are_exactly_compute_matched(self):
        config = PhaseBConfig()
        overlay = expected_overlay_compute(config)
        baseline = expected_baseline_compute(config)
        self.assertEqual((overlay.fe, overlay.be, overlay.pe), (360.0, 120.0, 480.0))
        self.assertEqual((baseline.fe, baseline.be, baseline.pe), (240.0, 240.0, 480.0))

    def test_normalization_is_fixed_at_128_examples(self):
        ledger = ComputeLedger()
        ledger.record(forward_examples=8, backward_examples=8)
        self.assertEqual(ledger.fe, 8 / 128)
        self.assertEqual(ledger.be, 8 / 128)
        self.assertEqual(ledger.pe, 16 / 128)

    def test_validation_and_oracle_diagnostics_do_not_change_algorithm_budget(self):
        ledger = ComputeLedger(128)
        ledger.record_base_step()
        before = ledger.algorithm
        ledger.record_forward(1_024, split="validation", calls=7)
        ledger.record(forward_examples=256, backward_examples=256, split="oracle")
        ledger.add_wall_time(0.5, split="validation")
        self.assertEqual(ledger.algorithm, before)
        self.assertEqual(ledger.validation.fe, 56.0)
        self.assertEqual(ledger.oracle.pe, 4.0)


if __name__ == "__main__":
    unittest.main()
