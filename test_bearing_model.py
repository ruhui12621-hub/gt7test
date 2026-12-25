import unittest
from pathlib import Path

import numpy as np

from bearing_model import Crossings, EntryGuard, Predictor
from tire_plan import TirePlan


class TestStintPrediction(unittest.TestCase):
    def test_no_full_wets(self):
        p = TirePlan()
        for t in range(31):
            p.observe(t, 0.98)
        self.assertEqual(p.at_pit_entry(30, 50), "IM")
        with self.assertRaises(ValueError):
            p.fitted(32, "W")
        with self.assertRaises(ValueError):
            TirePlan("W")

    def test_timing_and_limits(self):
        coef = np.zeros(30)
        coef[0] = -2
        a = np.full(6, 20.0)
        f = Predictor(coef)
        self.assertEqual(f.correct(0, a, 12000, 110, True), 12000)
        self.assertEqual(f.correct(0.2, a, 12000, 110, True), 10150)
        self.assertEqual(f.correct(0.4, a, 12000, 110, False), 12000)
        self.assertEqual(f.correct(0.6, a, 12000, 210, True), 12000)
        self.assertEqual(f.correct(0.8, a, 12000, 110, True), 10150)
        self.assertEqual(f.correct(0.81, None, 12000, 110, True), 12000)
        self.assertEqual(f.correct(0.9, a, 12000, 110, True), 12000)

    def test_symmetric(self):
        f = Predictor(np.load(Path(__file__).with_name("bearing_coef.npy")))
        a = np.array([-15.0, -22, -30, -35, -26, -13])
        f.correct(0, a, 8500, 90, True)
        out = f.correct(0.2, a, 9000, 90, True)
        self.assertLess(out, 9000)
        f.history.clear()
        f.correct(0, -a, -8500, 90, True)
        self.assertEqual(f.correct(0.2, -a, -9000, 90, True), -out)

    def test_crossing_guard(self):
        digits = np.load(Path(__file__).with_name("lap_digits.npy"))
        c = Crossings(digits)
        im = np.zeros((540, 960, 3), np.uint8)

        def render(index):
            im[39:57, 144:162] = (128 + digits[index].reshape(18, 18, 1) * 500).clip(
                0, 255
            )

        render(1)
        for _ in range(6):
            self.assertFalse(c.update(im, 6000))
        self.assertFalse(c.update(im, 13300))
        render(0)
        self.assertFalse(c.update(im, 13300))
        for lap in [1, 2]:
            render(lap)
            self.assertFalse(c.update(im, 13350))
            self.assertFalse(c.update(im, 13360))
            self.assertTrue(c.update(im, 13370))
            self.assertEqual(c.lap, lap + 1)

    def test_optional_guard(self):
        a = np.array([-11, 0, 25, 45, 59, 60])
        for sign in [-1, 1]:
            guard = EntryGuard()
            cmd = (20000 * sign, 110, 0)
            x = guard.apply(1, a * sign, 100, -12 * sign, cmd, True)
            self.assertGreater(sign * x[0], 0)
            self.assertLess(abs(x[0]), 12000)
            self.assertEqual(x[1:], (80, 0))
            self.assertEqual(
                guard.apply(1.1, a * sign, 100, None, (10000 * sign, 0, 195), True)[1:],
                (0, 195),
            )
            self.assertEqual(guard.apply(1.6, a * sign, 100, None, cmd, True), cmd)
            self.assertEqual(guard.apply(2, a * sign, 100, -12 * sign, cmd, False), cmd)
