import unittest

import numpy as np

from highspeed import Cruise, braking_distance


class TestCruise(unittest.TestCase):
    def test_model(self):
        self.assertEqual(braking_distance(90, 105), 0)
        self.assertLess(abs(braking_distance(245, 105) - 96), 5)
        self.assertLess(braking_distance(220, 105), braking_distance(245, 105))

    def test_flash(self):
        p = Cruise(245)
        a = np.zeros(6)
        self.assertEqual(p.step(0.1, 45, a, 20000, 0)[2], 0)
        self.assertEqual(p.v, 245)
        self.assertGreater(p.step(0.2, 243, a, 20000, 0)[2], 200)

    def test_symmetry(self):
        s = [Cruise(115).step(0.1, 115, np.arange(6) * i, 0, 0)[0] for i in [-1, 1]]
        self.assertGreater(s[1], 0)
        self.assertEqual(s[0], -s[1])

    def test_preview(self):
        p = Cruise(116)
        self.assertLess(
            p.step(0.1, 116, np.array([0, 4, 22, 38, 51, 56]), 1046, -44)[1], 100
        )
        self.assertGreater(p.step(0.2, 116, np.zeros(6), 0, 0)[1], 240)

    def test_missing_markers(self):
        for sign in (-1, 1):
            p = Cruise(234)
            p.step(
                0.1, 234, sign * np.array([6, 6, 14, 15.5, 20.5, 23]), 138, sign * 116
            )
            s, g, b = p.step(
                0.3, 233, sign * np.array([6, 6, 14, 17, 21, 24.5]), 224, None
            )
            self.assertGreater(s * sign, 9000)
            self.assertEqual(g, 0)
            self.assertGreater(b, 0)
