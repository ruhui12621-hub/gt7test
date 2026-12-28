"""Visual HUD readers for GT7 Bumper Cam: 4-wheel tire wear, MFD page classifier, and 30-min countdown OCR.

Replaces brittle blind 'left x N' MFD navigation (which fails across 6-page RWD vs
7-page AWD torque-vectoring cars) with closed-loop page verification so we NEVER
accidentally modify Brake Balance or Torque Distribution.
"""

import math
import time
from pathlib import Path

import cv2
import numpy as np

_CLOCK_TEMPLATES = None
_RANK_TEMPLATES = None
_CLOCK_SLOTS = ((474, 481), (481, 488), (491, 498), (498, 505))


def _load_clock_templates():
    global _CLOCK_TEMPLATES
    if _CLOCK_TEMPLATES is None:
        p = Path(__file__).with_name("clock_digits.npy")
        if p.exists():
            _CLOCK_TEMPLATES = np.load(p)
    return _CLOCK_TEMPLATES


def _load_rank_templates():
    global _RANK_TEMPLATES
    if _RANK_TEMPLATES is None:
        p = Path(__file__).with_name("rank_digits.npy")
        if p.exists():
            _RANK_TEMPLATES = np.load(p)
    return _RANK_TEMPLATES


def _extract_rank_glyphs(im):
    if im.shape[:2] != (540, 960):
        im = cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)
    roi = cv2.cvtColor(im[31:48, 25:53], cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = float(np.median(roi[:2, :]))
    hi = float(roi.max())
    # Skip bright white rank-change flash animation frames (prevents 8<->3 misreads)
    # Bright sky through the translucent black panel reaches 128;
    # an actual white transition flash is much brighter.
    if bg > 135.0 or (hi - bg) < 45.0:
        return []
    thresh = bg + 0.48 * (hi - bg)
    mask = (roi > thresh).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    boxes = sorted([(x, y, w, h) for x, y, w, h, _ in stats[1:].tolist() if 11 <= h <= 16 and 3 <= w <= 13])
    if not (1 <= len(boxes) <= 2):
        return []
    out = []
    for x, y, w, h in boxes:
        canvas = np.zeros((14, 10), dtype=np.float32)
        crop = np.clip(roi[y : y + h, x : x + w] - bg, 0.0, 255.0)
        rw = max(2, min(10, int(round(w * 14.0 / max(h, 1)))))
        res = cv2.resize(crop, (rw, 14), interpolation=cv2.INTER_AREA)
        ox = (10 - rw) // 2
        canvas[:, ox : ox + rw] = res
        canvas -= canvas.mean()
        norm = float(np.linalg.norm(canvas))
        if norm < 10.0:
            return []
        canvas /= norm
        out.append(canvas)
    return out


def read_race_rank(im, templates=None, min_score=0.68):
    """Read GT7 top-left current race position (1..20), or None if unreadable."""
    if im is None or im.size == 0:
        return None
    tpl = templates if templates is not None else _load_rank_templates()
    if tpl is None:
        return None
    glyphs = _extract_rank_glyphs(im)
    if not glyphs:
        return None
    digits = []
    for canvas in glyphs:
        scores = [float((canvas * tpl[d]).sum()) for d in range(10)]
        best = int(np.argmax(scores))
        if scores[best] < min_score:
            return None
        # A single 8 is wider than the second digit of 18 in the capture feed.
        if best == 3 and scores[8] >= min_score and scores[3] - scores[8] < 0.10:
            bg = np.pad((canvas < 0).astype(np.uint8), 1, constant_values=1)
            if cv2.connectedComponents(bg, connectivity=4)[0] == 4:
                best = 8
        digits.append(best)
    val = digits[0] if len(digits) == 1 else (digits[0] * 10 + digits[1])
    return val if 1 <= val <= 20 else None


def read_remaining_time_s(im, templates=None, min_score=0.58):
    """Read GT7 top-center 30-min race countdown (MM'SS) in seconds, or None if unreadable."""
    if im is None or im.size == 0:
        return None
    tpl = templates if templates is not None else _load_clock_templates()
    if tpl is None:
        return None
    if im.shape[:2] != (540, 960):
        im = cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    digits = []
    for slot, (x0, x1) in enumerate(_CLOCK_SLOTS):
        patch = gray[93:102, x0:x1].copy()
        patch -= patch.mean()
        n = float(np.linalg.norm(patch))
        if n < 15.0:
            return None
        patch /= n
        # Each column has a different subpixel alignment at 960x540.
        bank = tpl[slot] if np.ndim(tpl) == 4 else tpl
        scores = np.sum(bank * patch, axis=(1, 2))
        best = int(np.argmax(scores))
        if scores[best] < min_score:
            return None
        digits.append(best)
    mins = digits[0] * 10 + digits[1]
    secs = digits[2] * 10 + digits[3]
    if mins * 60 + secs > 1800 or secs >= 60:
        return None
    return float(mins * 60 + secs)


def estimate_total_laps(cur_lap, s_m, rem_s, avg_lap_s=288.0, track_len_m=13525.0):
    """Dynamically deduce total race laps (e.g. 6 in rain vs 7 in dry) from remaining 30-min clock."""
    cur_lap = max(1, int(cur_lap))
    avg_lap_s = max(210.0, float(avg_lap_s))
    frac_rem = max(0.0, 1.0 - float(s_m) / max(float(track_len_m), 1.0))
    rem_after_cur = float(rem_s) - frac_rem * avg_lap_s
    if rem_after_cur <= 5.0:
        return cur_lap
    extra_laps = int(math.ceil(rem_after_cur / avg_lap_s))
    return int(np.clip(cur_lap + extra_laps, cur_lap, 7))


def detect_tire_wear(im):
    """Estimate 4-wheel tire wear [0.0=fresh .. 1.0=fully red/worn] from Bumper Cam HUD.

    Measures contiguous red fill height from the TOP of each tire bar's inner core
    so outer tire-overheat glow or passing red curbs/braking zones cannot false-trigger.
    """
    if im is None or im.size == 0:
        return {"fl": 0.0, "fr": 0.0, "rl": 0.0, "rr": 0.0, "front_max": 0.0, "rear_max": 0.0, "max": 0.0}
    if im.shape[:2] != (540, 960):
        im = cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)
    roi = im[455:525, 180:255]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    red = ((hsv[:, :, 0] < 13) | (hsv[:, :, 0] > 167)) & (hsv[:, :, 1] > 125) & (hsv[:, :, 2] > 80)

    # Inner vertical core of each tire bar (height = 18 px, width = 6 px)
    boxes = {
        "fl": (25, 43, 14, 20),
        "fr": (25, 43, 55, 61),
        "rl": (52, 70, 14, 20),
        "rr": (52, 70, 55, 61),
    }
    out = {}
    for k, (y0, y1, x0, x1) in boxes.items():
        patch = red[y0:y1, x0:x1]
        h = patch.shape[0]
        # Row is considered worn-red if >= 50% of inner core width is red
        row_red = patch.mean(axis=1) >= 0.5
        # Count contiguous red rows from top downward (allowing 1-px anti-alias gap)
        filled = 0
        gap = 0
        for is_r in row_red:
            if is_r:
                filled += 1 + gap
                gap = 0
            else:
                gap += 1
                if gap > 1:
                    break
        out[k] = round(float(np.clip(filled / max(h, 1), 0.0, 1.0)), 3)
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

    red_m = ((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 168)) & (hsv[:, :, 1] > 110) & (hsv[:, :, 2] > 70)
    yellow_m = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] > 100) & (hsv[:, :, 2] > 90)
    green_m = (hsv[:, :, 0] >= 40) & (hsv[:, :, 0] <= 88) & (hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 70)
    blue_m = (hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 135) & (hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 80)

    red = int(red_m.sum())
    yellow = int(yellow_m.sum())
    green = int(green_m.sum())
    blue = int(blue_m.sum())

    # R34 has a green-only arc above the POWER / LEAN labels. Validate
    # both shoulders and centre relative to the up/down arrows, even
    # when brake assist colours bleed through the transparent background.
    arc = green_m[15:46, 18:112]
    if (arc.sum() >= 100 and arc[:, :22].sum() >= 18 and arc[:, -22:].sum() >= 18
            and arc[:13, 30:64].sum() >= 18 and abs(np.where(arc)[1].mean() - 47) <= 12):
        light = (hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 155)
        if light[54:65, :35].sum() >= 15 and light[54:65, 94:123].sum() >= 12:
            return "fuel_map"

    # Lap Times / Session Best page has green Best-Lap label on the LEFT and red +delta on the RIGHT
    # (horizontal separation > 45 px); Fuel Map has green+red/yellow vertically aligned in ONE column (<= 28 px).
    if green >= 35 and (red >= 20 or yellow >= 20) and blue < 15:
        gx = float(np.where(green_m)[1].mean())
        ry_x = float(np.where(red_m | yellow_m)[1].mean())
        if abs(gx - ry_x) <= 28.0 and abs(gx - 65) <= 25 and green_m[:45].sum() >= 30:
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
