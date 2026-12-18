import unittest

import numpy as np

from expand import delays, history, split, trailing, tune, windows


class Revision(unittest.TestCase):
    def test_ranges(self):
        starts = []
        for j in range(3):
            tr, va, te = split(j)
            self.assertLess(tr.stop - 1 + 40, va.start)
            self.assertLess(va.stop - 1 + 40, te.start)
            starts.extend(range(te.start, te.stop))
        self.assertEqual(starts, list(range(304, 702)))

    def test_interventions(self):
        x = np.arange(702.0, dtype=float)[:, None, None] - 300
        for lag in delays:
            for w in windows:
                for d in [1, 3, 5, 7, 10]:
                    t = 96
                    i = t - 2 * (d + lag) + 1
                    short = x[i - w * 2 : i]
                    self.assertEqual(len(short), w * 2)
                    y = x.copy()
                    y[i:] = 1e5
                    self.assertAlmostEqual(
                        history(y, d, lag, w * 2)[t].item(), np.sqrt((short**2).mean())
                    )
                    self.assertAlmostEqual(
                        trailing(y, d, lag, w * 2)[t].item(), short.mean()
                    )

    def test_validation(self):
        base = np.ones((702, 3))
        alt = -4 * base
        va = split(0)[1]
        alt[va.stop :] = 0
        self.assertEqual(tune(base, alt, np.ones(3), va), 0.25)

    def test_rotation(self):
        idx = np.arange(64 * 32)
        rotated = np.roll(idx, 32 * 32)
        np.testing.assert_array_equal(idx % 32, rotated % 32)
        self.assertTrue((np.abs(idx // 32 - rotated // 32) == 32).all())


if __name__ == "__main__":
    unittest.main()
