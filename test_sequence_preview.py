import unittest

import numpy as np

from sequence_preview import Linked, preview


class TestLinked(unittest.TestCase):
    def test_preview(self):
        a = np.array([0, 5, 10, 16, 21, 30])
        speed, dist = preview(a, 220)
        self.assertAlmostEqual(speed, 151, delta=3)
        self.assertTrue(65 < dist < 73)
        self.assertEqual(preview(-a, 220), (speed, dist))
        self.assertEqual(preview(a, 110)[1], 0)

    def test_reverse(self):
        a = np.array([-1.0, 11, 28.5, 38, 43.5, 46.5])
        cmd = Linked(68).step(0.1, 68, a, 3014, -191)
        # Do not cut across the inside chicane island before clearing the first apex.
        self.assertLess(cmd[0], 0)
        self.assertEqual(cmd[0], -Linked(68).step(0.1, 68, -a, 3014, 191)[0])
        a_cleared = np.array([4.0, 16, 28.5, 38, 43.5, 46.5])
        self.assertGreater(Linked(68).step(0.1, 68, a_cleared, 0, 0)[0], 0)

