import unittest

import numpy as np

from adaptive import Policy, command, lateral_limit, nonlinear, state
from radial import features


class TestPredictive(unittest.TestCase):
    def test_reflection(self):
        a = np.arange(6) * 10
        x = features(a, a / 2, 130, 25000)
        np.testing.assert_allclose(nonlinear(-x), -nonlinear(x))
        self.assertEqual(nonlinear(x).size, 31)

    def test_setup(self):
        self.assertAlmostEqual(lateral_limit(120) / 9.80665, 1.44)
        self.assertGreater(lateral_limit(180), lateral_limit(120))

    def test_fallback(self):
        c = np.zeros(31)
        a = np.zeros(6)
        x = state(a, a, 130, 0, 0, 0, c)
        p = Policy(c, np.tile(x, (12, 1)), np.zeros((12, 4)))
        p.step(1, 130, a, 0, None)
        self.assertIsNone(p.step(1.5, 130, None, 0, None))
        self.assertGreater(p.step(2, 185, a + 20, 0, 0)[0], 0)
        self.assertTrue(p.free)

    def test_brake(self):
        x = np.zeros(17)
        _s, g, b, _d = command(
            x, 50, np.tile(x, (12, 1)), np.tile([0, 115, 150, 30], (12, 1))
        )
        self.assertEqual(g, 0)
        self.assertGreater(b, 0)


class TestCorrection(unittest.TestCase):
    def test_unsupported(self):
        from adaptive import correct

        self.assertAlmostEqual(
            correct(np.zeros(19), 0.23, (np.full((20, 19), 100.0), np.ones(20))), 0.23
        )

    def test_neighbours(self):
        from adaptive import correct

        x = np.zeros(19)
        self.assertTrue(0 < correct(x, 0, (np.zeros((20, 19)), np.ones(20))) < 1)
