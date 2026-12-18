import unittest

import numpy as np

from study import areas, convex, history, test, train, val


class TestProtocol(unittest.TestCase):
    def test_cutoff(self):
        x = np.arange(702.0)[:, None, None]
        for d in [1, 3, 5, 7, 10]:
            for lag in [1, 5, 10]:
                for t in (68, 426, 548, 701):
                    last = t - 2 * (d + lag)
                    expected = np.sqrt(np.mean(x[last - 27 : last + 1] ** 2))
                    y = x.copy()
                    y[last + 1 :] = 1e6
                    self.assertAlmostEqual(history(y, d, lag)[t, 0, 0], expected)

    def test_boundaries(self):
        self.assertLess(train.stop - 1 + 40, val.start)
        self.assertLess(val.stop - 1 + 40, test.start)

    def test_transfer(self):
        for n in (32, 121):
            lat = (
                np.linspace(-90, 90, n) if n == 121 else np.arange(32) * 5.625 - 87.1875
            )
            a, _ = areas(lat, np.arange(2))
            np.testing.assert_allclose(a, a[::-1], rtol=1e-5)

    def test_simplex(self):
        w = convex(np.array([[[0.0, 1.0, 1.0]]]), np.ones(1))
        self.assertAlmostEqual(w[0], 1, places=5)


if __name__ == "__main__":
    unittest.main()
