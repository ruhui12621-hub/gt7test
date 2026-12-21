import unittest

import numpy as np

from bend_validation import evaluate
from radial import Corner, Transfer, features, radial


class TestRadial(unittest.TestCase):
    def test_missing(self):
        self.assertIsNone(radial(np.zeros((540, 960, 3), np.uint8)))
        self.assertIsNone(Corner().step(0, None, 130, 10))

    def test_reflect(self):
        a = np.arange(6) * 8.0
        np.testing.assert_allclose(
            features(-a, -a, 120, -1000), -features(a, a, 120, 1000)
        )
        left = Corner()
        right = Corner()
        for j in range(6):
            l = left.step(0.2 * j, -a, 124, -90)
            r = right.step(0.2 * j, a, 124, 90)
            self.assertEqual(l, (-r[0], *r[1:]))

    def test_transfer(self):
        for sign in [-1, 1]:
            sw = Transfer()
            a = np.full(6, 27) * sign
            self.assertFalse(sw.update(a))
            self.assertFalse(sw.update(-a))
            self.assertFalse(sw.update(None))
            self.assertFalse(sw.update(-a))
            self.assertTrue(sw.update(-a))

    def test_guard(self):
        d = np.zeros((4, 24))
        d[:, 1] = [0, 0, 1, 1]
        d[:, 2] = [1, 2, 4, 5]
        with self.assertRaises(ValueError):
            evaluate(d)
