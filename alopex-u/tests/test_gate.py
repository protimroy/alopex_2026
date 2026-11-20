import unittest

from alopex_u.verifier_gate import verifier_gate


class GateTest(unittest.TestCase):
    def test_accepts_complete_improvement_without_known_damage(self):
        decision = verifier_gate(0.90, 1.00, 0.51, 0.50, margin=0.05, known_tolerance=0.02)
        self.assertTrue(decision.accepted)

    def test_rejects_known_damage(self):
        decision = verifier_gate(0.80, 1.00, 0.55, 0.50, margin=0.05, known_tolerance=0.02)
        self.assertFalse(decision.accepted)

    def test_rejects_insufficient_improvement(self):
        decision = verifier_gate(0.97, 1.00, 0.49, 0.50, margin=0.05, known_tolerance=0.02)
        self.assertFalse(decision.accepted)


if __name__ == "__main__":
    unittest.main()

