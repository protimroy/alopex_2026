import unittest

import torch

from alopex_u.phase_b_memory import ParameterSpaceMemory


class ParameterSpaceMemoryTest(unittest.TestCase):
    def test_exact_parameter_space_ema_equations(self):
        memory = ParameterSpaceMemory(3, rho=0.9, beta=0.95, delta=1e-6)
        first = torch.tensor([2.0, -1.0, 0.5])
        normalized = memory.update(first)
        expected_c = 0.1 * first
        expected_v = 0.05 * first.square()
        self.assertTrue(torch.allclose(memory.c, expected_c))
        self.assertTrue(torch.allclose(memory.v, expected_v))
        self.assertTrue(torch.allclose(normalized, expected_c / (expected_v.sqrt() + 1e-6)))
        self.assertTrue(torch.allclose(memory.correction(), -normalized))

        second = torch.tensor([-1.0, 3.0, 2.0])
        memory.update(second)
        self.assertTrue(torch.allclose(memory.c, 0.9 * expected_c + 0.1 * second))
        self.assertTrue(torch.allclose(memory.v, 0.95 * expected_v + 0.05 * second.square()))

    def test_memory_tracks_parameters_across_rotating_probe_bases(self):
        memory = ParameterSpaceMemory(4, rho=0.5, beta=0.5, delta=1e-6, dtype=torch.float64)
        gap = torch.tensor([1.0, -2.0, 0.5, 3.0], dtype=torch.float64)
        identity = torch.eye(4, dtype=torch.float64)
        basis_a = identity[:, :2]
        basis_b = identity[:, 2:]

        estimate_a = basis_a @ (basis_a.T @ gap)
        estimate_b = basis_b @ (basis_b.T @ gap)
        memory.update(estimate_a)
        memory.update(estimate_b)

        expected_c = 0.25 * estimate_a + 0.5 * estimate_b
        expected_v = 0.25 * estimate_a.square() + 0.5 * estimate_b.square()
        self.assertTrue(torch.allclose(memory.c, expected_c))
        self.assertTrue(torch.allclose(memory.v, expected_v))

    def test_active_mask_keeps_inactive_muon_coordinates_zero(self):
        memory = ParameterSpaceMemory(5)
        estimate = torch.arange(1.0, 6.0)
        mask = torch.tensor([True, False, True, False, True])
        memory.update(estimate, mask)
        self.assertTrue(torch.equal(memory.c[~mask], torch.zeros(2)))
        self.assertTrue(torch.equal(memory.v[~mask], torch.zeros(2)))
        self.assertTrue(torch.equal(memory.correction()[~mask], torch.zeros(2)))

    def test_shape_mismatch_is_rejected(self):
        memory = ParameterSpaceMemory(3)
        with self.assertRaisesRegex(ValueError, "flat vector"):
            memory.update(torch.ones(1, 3))


if __name__ == "__main__":
    unittest.main()
