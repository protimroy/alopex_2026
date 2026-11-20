import unittest

import torch

from alopex_u.probe_basis import structured_probe_basis
from alopex_u.residual_estimator import paired_residual_coefficients, reconstruct_gap


class ResidualExactnessTest(unittest.TestCase):
    def test_quadratic_paired_subtraction_recovers_probe_projection(self):
        torch.manual_seed(9)
        dimension, probes = 48, 10
        theta = torch.randn(dimension, dtype=torch.float64)
        a = torch.diag(torch.linspace(0.5, 1.5, dimension, dtype=torch.float64))
        b = torch.diag(torch.linspace(0.2, 0.9, dimension, dtype=torch.float64))
        weight = 0.3
        basis = structured_probe_basis(
            a @ theta,
            a @ theta,
            probes,
            torch.Generator().manual_seed(12),
        )

        def evaluate(candidate):
            known = 0.5 * candidate @ a @ candidate
            hidden = 0.5 * candidate @ b @ candidate
            return known + weight * hidden, known

        coefficients, forwards = paired_residual_coefficients(theta, basis, 1e-4, evaluate)
        exact_gap = weight * b @ theta
        self.assertEqual(forwards, 2 * probes)
        self.assertTrue(torch.allclose(coefficients, basis.T @ exact_gap, atol=1e-9))
        expected = basis @ (basis.T @ exact_gap)
        self.assertTrue(torch.allclose(reconstruct_gap(basis, coefficients), expected, atol=1e-9))

    def test_nonorthonormal_basis_uses_gram_solve(self):
        torch.manual_seed(4)
        raw = torch.randn(20, 5, dtype=torch.float64)
        orthonormal, _ = torch.linalg.qr(raw, mode="reduced")
        basis = orthonormal * torch.tensor(
            [0.5, 1.25, 2.0, 3.0, 4.5], dtype=torch.float64
        )
        gap = torch.randn(20, dtype=torch.float64)
        coefficients = basis.T @ gap

        reconstructed = reconstruct_gap(basis, coefficients)

        self.assertTrue(
            torch.allclose(reconstructed, orthonormal @ (orthonormal.T @ gap), atol=1e-10)
        )

    def test_rank_deficient_basis_fails_clearly(self):
        column = torch.arange(1.0, 9.0, dtype=torch.float64)
        basis = torch.stack((column, 2.0 * column), dim=1)
        with self.assertRaisesRegex(ValueError, "linearly independent"):
            reconstruct_gap(basis, torch.ones(2, dtype=torch.float64))


if __name__ == "__main__":
    unittest.main()
