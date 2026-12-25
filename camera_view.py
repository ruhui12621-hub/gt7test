"""Automatic GT7 camera view detection and switching to Bumper Cam (training view).

GT7's Bumper Cam (保险杠视角) is the only camera with:
  1) Dual circular dials at bottom-center (with a red tachometer outer arc around
     x=570..705, y=390..505 in 960x540), and
  2) A top-center rear-view mirror (x=280..680, y=0..64 in 960x540), and
  3) MFD page dots centered at bottom-center instead of bottom-right.

Other views (Hood, Cockpit, Chase) place the MFD at bottom-right and have no
red tachometer dial ring or top-center rear-view mirror.
"""

import time

import cv2
import numpy as np


def bumper_cam_metrics(im):
    """Return diagnostic metrics used to classify Bumper Cam on a BGR frame."""
    if im is None or im.size == 0:
        return {"red_px": 0, "mirror_bot": 0.0, "left_e": 0.0, "right_e": 0.0, "mfd_c": 0, "mfd_r": 0}
    if im.shape[:2] != (540, 960):
        im = cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)

    mirror_bot = 0.0
    for y in range(58, 70):
        diff = float(np.abs(gray[y + 1, 290:670] - gray[y - 1, 290:670]).mean())
        if diff > mirror_bot:
            mirror_bot = diff
    left_e = float(np.abs(gray[5:60, 281] - gray[5:60, 277]).mean())
    right_e = float(np.abs(gray[5:60, 683] - gray[5:60, 679]).mean())

    hsv = cv2.cvtColor(im[390:505, 570:705], cv2.COLOR_BGR2HSV)
    red = ((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 168)) & (hsv[:, :, 1] > 130) & (hsv[:, :, 2] > 120)
    red_px = int(red.sum())

    mfd_c = int((gray[520:533, 420:540] > 160).sum())
    mfd_r = int((gray[520:533, 800:935] > 160).sum())
    return {
        "red_px": red_px,
        "mirror_bot": mirror_bot,
        "left_e": left_e,
        "right_e": right_e,
        "mfd_c": mfd_c,
        "mfd_r": mfd_r,
    }


def is_bumper_cam(im):
    """Return True iff the BGR game frame is in GT7 Bumper Cam (training view)."""
    m = bumper_cam_metrics(im)
    has_mirror = m["mirror_bot"] >= 6.0 and (m["left_e"] >= 8.0 or m["right_e"] >= 8.0)
    # Chase/Hood/Cockpit views place MFD at bottom-right (mfd_r >= 6) with NO top-center mirror.
    # Reject red car bodies (e.g. red Escudo in Chase Cam) that trigger red_px >= 200 without a mirror.
    if m["mfd_r"] >= 6 and not has_mirror:
        return False
    if m["red_px"] >= 200 and (has_mirror or m["mfd_r"] < 6):
        return True
    return m["mirror_bot"] >= 9.0 and m["left_e"] >= 12.0 and m["right_e"] >= 12.0


def ensure_bumper_cam(capture_fn, press_fn, sleep_fn=time.sleep, max_switches=5, settle_s=0.35):
    """Cycle GT7 camera via R1 until Bumper Cam is active.

    Args:
        capture_fn: callable returning a BGR frame (or (seq, frame) tuple).
        press_fn: callable accepting a button name (e.g. "r1").
        sleep_fn: sleep function between presses.
        max_switches: maximum R1 presses to attempt.
        settle_s: delay after pressing R1 before re-checking.

    Returns:
        (ok: bool, switches: int, last_frame)
    """
    def _grab():
        res = capture_fn()
        return res[1] if isinstance(res, tuple) and len(res) == 2 else res

    frame = _grab()
    if is_bumper_cam(frame):
        return True, 0, frame

    for i in range(1, max_switches + 1):
        press_fn("r1")
        sleep_fn(settle_s)
        frame = _grab()
        if is_bumper_cam(frame):
            return True, i, frame
    return False, max_switches, frame
