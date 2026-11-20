import unittest

import torch

from alopex_u.probe_basis import structured_probe_basis


class ProbeBasisTest(unittest.TestCase):
    def test_basis_is_orthonormal_and_gradient_first(self):
        gradient = torch.arange(1.0, 65.0)
        basis = structured_probe_basis(
            gradient,
            gradient.clone(),
            8,
            torch.Generator().manual_seed(3),
        )
        self.assertEqual(tuple(basis.shape), (64, 8))
        self.assertTrue(torch.allclose(basis.T @ basis, torch.eye(8), atol=2e-5))
        self.assertGreater(torch.dot(basis[:, 0], gradient) / gradient.norm(), 0.9999)

    def test_requested_count_above_active_rank_fails_clearly(self):
        gradient = torch.tensor([1.0, 0.0, 0.0, 0.0])
        momentum = torch.zeros_like(gradient)
        mask = torch.tensor([1.0, 1.0, 0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "active parameter rank"):
            structured_probe_basis(
                gradient,
                momentum,
                3,
                torch.Generator().manual_seed(3),
                active_mask=mask,
            )


if __name__ == "__main__":
    unittest.main()
