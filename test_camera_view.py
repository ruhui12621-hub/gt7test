import unittest
import numpy as np

from camera_view import ensure_bumper_cam, is_bumper_cam


def _make_non_bumper_frame():
    im = np.full((540, 960, 3), 40, dtype=np.uint8)
    # Bottom-right MFD dots
    im[524:528, 840:860] = 220
    return im


def _make_bumper_frame():
    im = np.full((540, 960, 3), 40, dtype=np.uint8)
    # Red tachometer arc in bottom-center-right (BGR red = [0, 0, 230])
    im[410:440, 620:660] = (0, 0, 230)
    # Top-center rear-view mirror bright interior
    im[5:63, 281:680] = 160
    # Center MFD dots
    im[524:528, 460:480] = 220
    return im


class CameraViewTests(unittest.TestCase):
    def test_detects_bumper_vs_non_bumper(self):
        self.assertTrue(is_bumper_cam(_make_bumper_frame()))
        self.assertFalse(is_bumper_cam(_make_non_bumper_frame()))
        # Red car in Chase Cam (red_px >= 200 + bottom-right MFD dots, no top mirror) must NOT be bumper cam
        red_chase = _make_non_bumper_frame()
        red_chase[410:440, 620:660] = (0, 0, 230)
        self.assertFalse(is_bumper_cam(red_chase))

    def test_ensure_bumper_cam_cycles_until_match(self):
        frames = [_make_non_bumper_frame(), _make_non_bumper_frame(), _make_bumper_frame()]
        idx = {"i": 0}
        presses = []

        def cap():
            f = frames[min(idx["i"], len(frames) - 1)]
            return f

        def press(btn):
            presses.append(btn)
            idx["i"] += 1

        ok, n, _ = ensure_bumper_cam(cap, press, sleep_fn=lambda _: None, max_switches=4)
        self.assertTrue(ok)
        self.assertEqual(n, 2)
        self.assertEqual(presses, ["r1", "r1"])

    def test_ensure_bumper_cam_noop_when_already_bumper(self):
        presses = []
        ok, n, _ = ensure_bumper_cam(
            _make_bumper_frame, lambda b: presses.append(b), sleep_fn=lambda _: None
        )
        self.assertTrue(ok)
        self.assertEqual(n, 0)
        self.assertEqual(presses, [])


if __name__ == "__main__":
    unittest.main()
