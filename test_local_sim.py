import unittest

import numpy as np

from local_sim import action, corridor, simulate


class TestLocal(unittest.TestCase):
    def setUp(self):
        t = np.arange(50) * 0.2
        z = np.zeros_like(t)
        self.trace = np.array([t, t * 35, z + 35, z, z + 198, z, z, z, z, z])
        self.edges = [[0, 140, -1], [350, 820, 1]]

    def test_base(self):
        scores, p = simulate(
            self.trace,
            self.edges,
            [[0, 0, 198, 163], [0, 0, 225, 163]],
            [0, -0.14, 1.3, -0.1],
        )
        self.assertAlmostEqual(scores[0, 0], 9.8)
        self.assertLess(scores[1, 0], scores[0, 0])
        self.assertTrue(np.allclose(p[:, 0, 0], 0))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            corridor([1], self.edges[::-1])

    def test_map(self):
        self.assertEqual(action(None, 163, -12, 12, 225, 180), (0, 163))
        self.assertEqual(action((3, 6), 198, -12, 12, 225, 180), (6, 225))
        self.assertEqual(action((5, 5), 105, -12, 12, 225, 180), (0, 105))
