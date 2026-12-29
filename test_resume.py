import unittest
import numpy as np
from async_runner import yellow_flag, _VisionProcessor


class ResumeTest(unittest.TestCase):
    def test_yellow_needs_both_ends(self):
        im = np.zeros((540, 960, 3), np.uint8)
        im[69:85, 346:354] = (0, 130, 130)
        self.assertFalse(yellow_flag(im))
        im[69:85, 606:614] = (0, 130, 130)
        self.assertTrue(yellow_flag(im))
        im[69:85, 606:614] = 255
        self.assertFalse(yellow_flag(im))

    def test_resume_rate_limit(self):
        vp = _VisionProcessor(resume_hud=(.395, .667, .556))
        snap = vp.process(1, np.zeros((540, 960, 3), np.uint8), 0, 100, 0, 0, 3, 3)
        self.assertAlmostEqual(snap.wetness, .395, delta=.003)
        self.assertAlmostEqual(snap.tire_wear, .667, delta=.002)
        self.assertAlmostEqual(snap.front_wear, .556, delta=.002)
        with self.assertRaises(ValueError):
            _VisionProcessor(resume_hud=(.395, 67, .556))

    def test_im_outline_and_cursor_on_white_pill_layout(self):
        from pit_service import im_selected
        im = np.zeros((540, 960, 3), dtype=np.uint8)
        im[485:522, 410:550] = 200
        im[392:465, 530:630] = 190
        im[393:464, 531:629] = 55
        im[418:429, 575:585] = (45, 185, 80)
        self.assertFalse(im_selected(im))
        im[431:440, 580:587] = 245
        self.assertTrue(im_selected(im))
        im[482:492, 478:485] = 245
        self.assertFalse(im_selected(im))


class FinishTest(unittest.TestCase):
    def test_confirmed_expiry_then_timing_line(self):
        from async_runner import _RaceFinishGuard, VisionSnapshot
        for clock, pos, next_lap, expected in [(0, 13512, 8, True), (1, 13512, 8, False),
                                                (0, 500, 8, False), (0, 13512, 6, False)]:
            g = _RaceFinishGuard()
            for i in range(8):
                vis = VisionSnapshot(frame_seq=i+1, rem_time_s=clock)
                self.assertFalse(g.update(.4*i, 7, pos, vis))
            self.assertEqual(g.update(3, next_lap, 13513, vis), expected)

    def test_unreadable_stale_or_reversed_clock_is_not_finish(self):
        from async_runner import _RaceFinishGuard, VisionSnapshot
        for stale, clock in [(True, 0), (False, -1), (False, 10)]:
            g = _RaceFinishGuard()
            for i in range(14):
                vis = VisionSnapshot(frame_seq=1 if stale else i+1, rem_time_s=0 if i<7 else clock)
                self.assertFalse(g.update(i*.5, 6, 13510, vis))
            self.assertFalse(g.update(7, 7, 0, vis))
