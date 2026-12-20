import unittest
from exit_speed import release


class TestRelease(unittest.TestCase):
    def test_opening(self):
        for side in [-1, 1]:
            self.assertEqual(release(side*12000, 163, (side*5, side*9)), 225)

    def test_hold(self):
        for route in [None, (-5,-9), (5,15)]:
            self.assertEqual(release(12000, 163, route), 163)
        self.assertEqual(release(12000, 105, (5, 9)), 105)
        self.assertEqual(release(5000, 198, (2, 2)), 198)
