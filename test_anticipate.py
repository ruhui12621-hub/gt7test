import unittest
import numpy as np
from anticipate import Predict, preview, fit


class PolicyTests(unittest.TestCase):
    def test_anticipates_both_directions(self):
        for sign in (-1, 1):
            p = Predict()
            s, _, _ = p.step(0, 0, (sign * 4, sign * 12))
            self.assertGreater(sign * s, 0)
            self.assertLessEqual(abs(s), 4200)
            self.assertGreater(sign * p.stats[-1], 0)

    def test_no_absolute_time_dependency(self):
        def run(start):
            p = Predict()
            return [p.step(start + i / 16, i - 5, (-2, 4)) for i in range(21)]

        self.assertEqual(run(0), run(45))

    def test_route(self):
        im = np.zeros((540, 960, 3), np.uint8)
        self.assertIsNone(preview(im))
        for i in range(21):
            im[471 - i, 480 + i // 2] = 255
        near, far = preview(im)
        self.assertTrue(far > near > 0)

    def test_missing(self):
        p = Predict()
        p.step(0, 40, (1, 2))
        for i in range(1, 8):
            _, gas, _ = p.step(i * 0.06, None, None)
        self.assertEqual(gas, 105)
        self.assertEqual(p.stats[1:3], (0, 0))

    def test_fit(self):
        with self.assertRaises(ValueError):
            fit([[1] * 7])
        self.assertEqual(len(fit(np.ones((10, 7)))), 6)
