import unittest

import numpy as np

from check_pace import report
from hud_speed import Speed
from pace_model import calibrate, forecast, scenario, windows


class TestPace(unittest.TestCase):
    def setUp(self):
        self.a = np.array([[i * 0.2, 100 + i, 200, 170, 0, 1, 2] for i in range(16)])

    def test_no_future(self):
        a = self.a.copy()
        a[4:, 1:] += 10
        for mode in (False, True):
            x = next(windows(a, mode))[-1]
            y = next(windows(self.a, mode))[-1]
            self.assertEqual(np.array_equal(x, y), not mode)
        a[4:, 3:5] = self.a[4:, 3:5]
        np.testing.assert_equal(
            next(windows(a, True))[-1], next(windows(self.a, True))[-1]
        )

    def test_plan(self):
        h = self.a[:4]
        policy = calibrate([self.a], True)
        plan = np.array([[180, 0]] * 5)
        self.assertTrue(np.isfinite(forecast(h, policy, plan)))
        self.assertEqual(h[-1, 3], 170)
        with self.assertRaises(ValueError):
            forecast(h, policy)
        with self.assertRaises(ValueError):
            scenario(h, plan * 2)

    def test_gap(self):
        self.a[3, 0] += 1
        self.assertGreater(next(windows(self.a))[0], 1)

    def test_report(self):
        a = self.a.copy()
        a[:, 3] = 210
        d = report([self.a], a)
        self.assertEqual(d.shape, (8, 8))
        self.assertTrue(np.all(d[:, 7] == 1))
        np.testing.assert_allclose(d[:, 4], d[:, 3])

    def test_blank(self):
        a = np.zeros((540, 960, 3), np.uint8)
        self.assertIsNone(Speed([a] * 10, a).read(a))
