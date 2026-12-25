"""Visual HUD readers for GT7 Bumper Cam: 4-wheel tire wear + cross-car MFD page classifier.

Replaces brittle blind 'left x N' MFD navigation (which fails across 6-page RWD vs
7-page AWD torque-vectoring cars) with closed-loop page verification so we NEVER
accidentally modify Brake Balance or Torque Distribution.
"""

import time

import cv2
import numpy as np


def detect_tire_wear(im):
    """Estimate 4-wheel tire wear [0.0=fresh .. 1.0=fully red/worn] from Bumper Cam HUD.

    In 960x540 Bumper Cam, the 4 vertical tire wear bars sit inside x=180..255, y=455..525.
    """
    if im is None or im.size == 0:
        return {"fl": 0.0, "fr": 0.0, "rl": 0.0, "rr": 0.0, "front_max": 0.0, "rear_max": 0.0, "max": 0.0}
    if im.shape[:2] != (540, 960):
        im = cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)
    roi = im[455:525, 180:255]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    red = ((hsv[:, :, 0] < 14) | (hsv[:, :, 0] > 166)) & (hsv[:, :, 1] > 110) & (hsv[:, :, 2] > 70)
    white = (hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 95)

    boxes = {
        "fl": (7, 31, 10, 24),
        "fr": (7, 31, 51, 65),
        "rl": (37, 61, 10, 24),
        "rr": (37, 61, 51, 65),
    }
    out = {}
    for k, (y0, y1, x0, x1) in boxes.items():
        r = float(red[y0:y1, x0:x1].sum())
        w = float(white[y0:y1, x0:x1].sum())
        denom = max(r + w, 1.0)
        # Scale smoothly by both red fraction and minimum red area (full bar ~110px)
        out[k] = round(float(np.clip(min(r / denom, r / 95.0), 0.0, 1.0)), 3)
    out["front_max"] = max(out["fl"], out["fr"])
    out["rear_max"] = max(out["rl"], out["rr"])
    out["max"] = max(out["front_max"], out["rear_max"])
    return out


def detect_mfd_page(im):
    """Classify current Bumper Cam center MFD page using color/layout signatures.

    Returns one of: 'fuel_map', 'brake_balance', 'torque_dist', 'other'.
    """
    if im is None or im.size == 0:
        return "other"
    if im.shape[:2] != (540, 960):
        im = cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)
    mfd = im[415:520, 415:545]
    hsv = cv2.cvtColor(mfd, cv2.COLOR_BGR2HSV)

    red = int((((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 168)) & (hsv[:, :, 1] > 110) & (hsv[:, :, 2] > 70)).sum())
    yellow = int(((hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] > 100) & (hsv[:, :, 2] > 90)).sum())
    green = int(((hsv[:, :, 0] >= 40) & (hsv[:, :, 0] <= 88) & (hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 70)).sum())

    # Fuel Map has a distinct green (LEAN) + red/orange (POWER) vertical gauge
    if green >= 35 and (red >= 20 or yellow >= 20):
        return "fuel_map"
    # Torque Distribution has a prominent yellow semicircular arc and no green
    if yellow >= 120 and green < 25:
        return "torque_dist"
    # Brake Balance has a prominent red semicircular arc and no green/yellow
    if red >= 120 and green < 25 and yellow < 30:
        return "brake_balance"
    return "other"


def navigate_to_fuel_map(capture_fn, press_fn, max_taps=8, sleep_fn=time.sleep):
    """Safely cycle MFD via 'left' until Fuel Map page is visually confirmed."""
    def _grab():
        res = capture_fn()
        return res[1] if isinstance(res, tuple) and len(res) == 2 else res

    im = _grab()
    if detect_mfd_page(im) == "fuel_map":
        return True, 0
    for i in range(1, max_taps + 1):
        press_fn("left")
        sleep_fn(0.18)
        im = _grab()
        if detect_mfd_page(im) == "fuel_map":
            return True, i
    return False, max_taps
