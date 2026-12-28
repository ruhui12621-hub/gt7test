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
