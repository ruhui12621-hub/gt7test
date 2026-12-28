import unittest
from async_runner import RankGuard


class TestRankGuard(unittest.TestCase):
    def setUp(self):
        self.guard = RankGuard()
        for i in range(10):
            self.assertFalse(self.guard.update(i / 10, i, 15))
        self.assertEqual(self.guard.best, 15)

    def test_early_pass_and_counterpass(self):
        for i in range(10, 20):
            self.assertFalse(self.guard.update(i / 10, i, 14))
        self.assertEqual(self.guard.best, 14)
        for i in range(20, 30):
            self.assertFalse(self.guard.update(i / 10, i, 15))
        self.assertTrue(self.guard.update(3, 30, 15))

    def test_stale_or_unreadable(self):
        self.assertFalse(self.guard.update(1, 10, 16))
        self.assertFalse(self.guard.update(3, 10, 16))
        self.assertFalse(self.guard.update(4, 11, 0))
        self.assertFalse(self.guard.update(5, 12, 16))

    def test_transient_loss(self):
        for i in range(10, 40):
            self.assertFalse(self.guard.update(i / 10, i, 15 if i % 7 == 0 else 16))

    def test_pit_approach_and_rolling_exit(self):
        for i in range(10, 31):
            self.assertFalse(self.guard.update(i / 10, i, 16, pit_approach=True))
        self.assertIsNone(self.guard.best)
        self.guard.pit_exit(60.0)
        for i in range(600, 900):
            self.assertFalse(self.guard.update(i / 10, i, 17))
        self.assertIsNone(self.guard.best)
        for i in range(900, 910):
            self.assertFalse(self.guard.update(i / 10, i, 18))
        self.assertEqual(self.guard.best, 18)
        for i in range(910, 920):
            self.assertFalse(self.guard.update(i / 10, i, 19))
        self.assertTrue(self.guard.update(92.0, 920, 19))
