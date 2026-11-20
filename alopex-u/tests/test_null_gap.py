import unittest

import torch

from alopex_u.residual_estimator import paired_residual_coefficients


class NullGapTest(unittest.TestCase):
    def test_paired_residual_is_zero_when_complete_equals_known(self):
        theta = torch.randn(20, dtype=torch.float64)
        basis, _ = torch.linalg.qr(torch.randn(20, 6, dtype=torch.float64))

        def evaluate(candidate):
            known = candidate.square().sum()
            return known, known

        coefficients, _ = paired_residual_coefficients(theta, basis, 1e-3, evaluate)
        self.assertTrue(torch.equal(coefficients, torch.zeros_like(coefficients)))


if __name__ == "__main__":
    unittest.main()

