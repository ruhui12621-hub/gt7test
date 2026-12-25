import unittest

import numpy as np

from lap_curve import Lap, build


class TestLap(unittest.TestCase):
    def setUp(self):
        self.samples = np.column_stack([np.arange(100) * 5, np.zeros((100, 6))])
        self.track = build(self.samples)

    def test_direction_and_heading(self):
        self.samples[:, 4] = 14
        track = build(self.samples)
        self.assertTrue((track[:, 1] > 0).all())
        self.samples[:, 1:] += 7
        np.testing.assert_allclose(track, build(self.samples))
        self.samples[:, 1:] *= -1
        mirror = build(self.samples)
        np.testing.assert_allclose(track[:, 1], -mirror[:, 1])
        np.testing.assert_allclose(track[:, 2], mirror[:, 2])

    def test_bad_join(self):
        self.samples[20, 0] = 0
        with self.assertRaises(ValueError):
            build(self.samples)

    def test_fast_entry(self):
        self.track[:, 2] = 170
        p = Lap(234, self.track)
        a = np.array([4.5, 4, 8.5, 13.5, 19, 22])
        _s, g, b = p.step(0.06, 234, a, 124, 99)
        self.assertEqual(g, 0)
        self.assertGreater(b, 150)

    def test_fast_entry_skips_when_safe(self):
        p = Lap(234, self.track)
        a = np.array([4.5, 4, 8.5, 13.5, 19, 22])
        _s, g, b = p.step(0.06, 234, a, 124, 99)
        self.assertEqual(b, 0)
        self.assertGreater(g, 0)

    def test_hairpin_low_speed_brake(self):
        self.track[:, 2] = 85
        p = Lap(105, self.track)
        a = np.array([5.0, 20.0, 40.0, 60.0, 68.0, 70.0])
        _s, g, b = p.step(0.06, 105, a, 0, 0)
        self.assertEqual(g, 0)
        self.assertGreater(b, 150)

    def test_reversal(self):
        p = Lap(68, self.track)
        # While near bearing still favors the first apex, delay cutting inside.
        a = np.array([-2.0, 11, 28.5, 38, 43.5, 46.5])
        self.assertLess(p.step(0.06, 68, a, 3014, -191)[0], 0)
        # Once the car clears the first apex, turn cleanly into the second apex.
        a_cleared = np.array([4.0, 16, 28.5, 38, 43.5, 46.5])
        self.assertGreater(Lap(68, self.track).step(0.06, 68, a_cleared, 0, 0)[0], 0)

    def test_blind_straight(self):
        self.track[:, 2] = 90
        p = Lap(190, self.track)
        for i in range(1, 20):
            _s, _g, b = p.step(i / 15, 190, np.zeros(6), 0, 0)
            self.assertEqual(b, 0)
        self.assertAlmostEqual(p.pos, 190 / 3.6 * 19 / 15)
