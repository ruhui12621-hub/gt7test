import unittest

import numpy as np

from dynamics import Dynamics, read_gear, replay, train
from left import Left
from linked import envelope, geometry


class TestGear(unittest.TestCase):
    def test_shift(self):
        a = np.zeros((10, 12))
        a[0] = np.arange(12) * 0.2
        a[2] = 40
        a[4] = 225
        model = Dynamics(39, np.zeros(5), np.zeros(4), 10)
        p = replay(a, model)
        np.testing.assert_array_equal(p[:, 1], [2] + [3] * 9)
        with self.assertRaises(ValueError):
            train([(a, np.full(12, 2))])

    def test_blank(self):
        a = np.zeros((540, 960, 3), np.uint8)
        self.assertIsNone(read_gear(a, a, a))
        self.assertEqual(
            Left().update(0, a, (0, 0), None, None, (22, 23, 24)), (22, 23, 24)
        )

    def test_circle(self):
        d = np.arange(10) * 5.0
        ds, k = geometry(d, np.full(10, 0.02), np.zeros(10))
        _t, v = envelope(ds, k, 20, 10, 8, 3, np.full(10, 60.0))
        self.assertLessEqual(np.max(v**2 * k), 10.00001)
        with self.assertRaises(ValueError):
            envelope(ds, k, 30, 10, 8, 3, np.full(10, 60.0))
