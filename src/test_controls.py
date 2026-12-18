import unittest

import numpy as np
import torch

from controls import Control, calibrate, direction
from fine_fit import build_x, stencil


class TestControls(unittest.TestCase):
    def test_flow(self):
        lat = np.linspace(-87.1875, 87.1875, 32)
        h = np.broadcast_to(-lat, (2, 64, 32)).reshape(2, -1)
        up, down = direction(h, lat)
        # Falling height to the north gives eastward flow in the northern hemisphere.
        self.assertEqual(up[0, 22], 63 * 32 + 22)
        self.assertEqual(down[0, 22], 32 + 22)
        self.assertEqual(up[0, 8], 32 + 8)
        self.assertEqual(up[1, 15], 15)
        self.assertEqual(down[0, 31], 31)

    def test_member(self):
        model = Control("Member")
        z = torch.randn(8, 69)
        out = model(z)
        torch.testing.assert_close(out[:, :3].sum(1), torch.ones(8))
        e = torch.randn(8, 3)
        bias = torch.randn(8, 3)
        q = torch.sigmoid(model.net(z * model.mask)[:, 3:4])
        tested = (out * torch.cat((e, bias), 1)).sum(1)
        torch.testing.assert_close(tested, ((e - q * bias) * out[:, :3]).sum(1))

    def test_masks(self):
        for mode in ["JointReg", "SpaceReg", "SpaceScale"]:
            self.assertAlmostEqual(
                float(Control(mode).mask.square().sum()), 12.0, places=4
            )
        for mode in ["LocalFast", "LocalSlow", "Up", "Down"]:
            m = Control(mode).mask
            self.assertEqual(float(m.sum()), 15.0)
            self.assertEqual(float(m[15:].sum()), 0.0)

    def test_intercept(self):
        y = np.ones((3, 15))
        shift = calibrate(0.3 * y, 0 * y, y, np.ones(15))
        self.assertAlmostEqual(shift, np.log(3 / 7), places=4)

    def test_fine_poles(self):
        ids = np.array([[0, 120, 121]])
        (e, w, n, s), _ = stencil(ids)
        self.assertEqual(w[0, 0], 239 * 121)
        self.assertEqual(n[0, 1], 120 * 121 + 119)
        self.assertEqual(s[0, 0], 120 * 121 + 1)
        x = build_x(np.ones((1, 29040, 12), "f4"), ids)
        self.assertEqual(x.shape, (1, 3, 69))
        self.assertTrue((x[:, :, 15:] == 0).all())


if __name__ == "__main__":
    unittest.main()
