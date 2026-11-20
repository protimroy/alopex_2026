import unittest

import torch

from alopex_u.phase_b_gate import confidence_gate, paired_upper_bound


class PhaseBGateTest(unittest.TestCase):
    def test_paired_bound_uses_standard_error_of_per_example_differences(self):
        base = torch.tensor([1.0, 1.0, 1.0, 1.0])
        candidate = torch.tensor([0.8, 0.9, 1.0, 1.1])
        bound = paired_upper_bound(candidate, base, z=1.645)
        differences = candidate.double() - base.double()

        self.assertAlmostEqual(bound.mean, float(differences.mean()))
        self.assertAlmostEqual(
            bound.standard_error,
            float(differences.std(unbiased=True) / differences.numel() ** 0.5),
        )
        self.assertAlmostEqual(
            bound.upper_bound, bound.mean + 1.645 * bound.standard_error
        )

    def test_gate_accepts_only_when_both_confidence_bounds_pass(self):
        base_complete = torch.ones(32)
        base_known = torch.full((32,), 0.5)
        decision = confidence_gate(
            base_complete - 0.05,
            base_complete,
            base_known + 0.001,
            base_known,
        )

        self.assertTrue(decision.gate_passed)
        self.assertTrue(decision.complete_passed)
        self.assertTrue(decision.known_passed)
        self.assertTrue(decision.accepted)

    def test_gate_rejects_uncertain_complete_improvement(self):
        base = torch.ones(8)
        candidate = base + torch.tensor(
            [-0.4, -0.4, -0.4, -0.4, 0.3, 0.3, 0.3, 0.3]
        )
        decision = confidence_gate(candidate, base, base, base)

        self.assertLess(float((candidate - base).mean()), 0)
        self.assertGreater(decision.observed_complete.upper_bound, 0)
        self.assertFalse(decision.gate_passed)

    def test_gate_rejects_known_loss_upper_bound_above_tolerance(self):
        base = torch.ones(16)
        decision = confidence_gate(base - 0.1, base, base + 0.0021, base)
        self.assertTrue(decision.complete_passed)
        self.assertFalse(decision.known_passed)
        self.assertFalse(decision.gate_passed)

    def test_false_acceptance_is_measured_against_noiseless_batch_truth(self):
        base = torch.ones(16)
        decision = confidence_gate(
            base - 0.1,
            base,
            base,
            base,
            noiseless_candidate_complete=base + 0.01,
            noiseless_base_complete=base,
            noiseless_candidate_known=base,
            noiseless_base_known=base,
        )

        self.assertTrue(decision.gate_passed)
        self.assertIs(decision.truth_passed, False)
        self.assertIs(decision.false_acceptance, True)
        self.assertIs(decision.false_rejection, False)

    def test_false_rejection_and_noiseless_confidence_decision_are_separate(self):
        base = torch.ones(8)
        observed_candidate = base + torch.tensor(
            [-0.4, -0.4, -0.4, -0.4, 0.3, 0.3, 0.3, 0.3]
        )
        decision = confidence_gate(
            observed_candidate,
            base,
            base,
            base,
            noiseless_candidate_complete=base - 0.01,
            noiseless_base_complete=base,
            noiseless_candidate_known=base,
            noiseless_base_known=base,
        )

        self.assertIs(decision.gate_passed, False)
        self.assertIs(decision.truth_passed, True)
        self.assertIs(decision.false_rejection, True)
        self.assertIs(decision.noiseless_confidence_passed, True)

    def test_truth_tensors_are_all_or_none(self):
        values = torch.ones(4)
        with self.assertRaisesRegex(ValueError, "all four"):
            confidence_gate(
                values,
                values,
                values,
                values,
                noiseless_candidate_complete=values,
            )


if __name__ == "__main__":
    unittest.main()
