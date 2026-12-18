"""Tests of topology, feedback timing, masking, common residual and edge scores."""

import unittest

import numpy as np
import torch

from expand import trailing
from spatial import Joint, neighbors
from structure import edges


class SpatialTests(unittest.TestCase):
    def test_topology(self):
        field = np.arange(2048, dtype=float).reshape(1, 2048, 1)
        grid = field.reshape(64, 32)
        for r in (1, 2):
            val = neighbors(field, r).reshape(64, 32, 3)
            self.assertEqual(val[0, 0, 0], (grid[r, 0] - grid[-r, 0]) / 2)
            self.assertEqual(val[0, 0, 1], (grid[0, r] - grid[32, r - 1]) / 2)
            self.assertEqual(val[0, 31, 1], (grid[32, 32 - r] - grid[0, 31 - r]) / 2)
            np.testing.assert_allclose(neighbors(field * 0 + 4, r), 0)

    def test_fast(self):
        for delay in (0, 5):
            z = np.arange(120, dtype="f4")[:, None]
            i = 90 - 2 * (1 + delay)
            z[i + 1 :] = 10000
            self.assertEqual(trailing(z, 1, delay, 1)[90, 0], i)

    def test_channels(self):
        for mode, n in zip(
            ["Unsigned", "Signed", "Joint", "Current", "Space", "Slow", "Fast"],
            [9, 12, 12, 30, 66, 69, 69],
        ):
            model = Joint(mode)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 1188)
            self.assertEqual(int(model.mask.sum()), n)
            x = torch.randn(12, 69)
            w = model(x)
            torch.testing.assert_close(model(x + 25 * (1 - model.mask)), w)
            torch.testing.assert_close(w[:, :3].sum(1), torch.ones(12))
            self.assertTrue(((w[:, 3] >= -1) & (w[:, 3] <= 0)).all())
            if mode in ["Unsigned", "Signed"]:
                self.assertEqual(float(w[:, 3].detach().abs().sum()), 0.0)

    def test_edges(self):
        a = np.ones(4)
        x = np.array([[1, 1, 3, 3]])
        self.assertAlmostEqual(edges(x, a, 2, 2), np.sqrt(16 / 6))
        self.assertEqual(edges(x + 5, a, 2, 2), edges(x, a, 2, 2))


if __name__ == "__main__":
    unittest.main()
