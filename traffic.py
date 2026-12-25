"""S43 traffic assist, calibrated for 960x540 BGR bumper frames."""

from dataclasses import dataclass

import cv2
import numpy as np

from lap_curve import Lap


@dataclass(frozen=True)
class Car:
    x: float  # center relative to camera, positive right
    width: int

    @property
    def gap(self):
        return abs(self.x) - self.width / 2


def paired_lamps(mask):
    """Fallback for round red taillights on a non-red body. Keep road pixels."""
    stats = cv2.connectedComponentsWithStats(mask[15:80].astype(np.uint8))[2]
    lamps = [
        (x + w / 2 - 330, y + h / 2, h)
        for x, y, w, h, area in stats[1:].tolist()
        if 7 <= h <= 32
        and 0.55 * h <= w <= 1.6 * h
        and area > 0.34 * w * h
        and 10 < y + h / 2 < 41
    ]
    pairs = []
    for x, y, h in lamps:
        for u, v, k in lamps:
            span = u - x
            if (
                48 <= span <= 220
                and 4.5 * max(h, k) <= span <= 9 * min(h, k)
                and abs(y - v) < 0.055 * span
                and max(h, k) < 1.5 * min(h, k)
            ):
                pairs.append(Car((x + u) / 2, round(span * 1.65)))
    return pairs[0] if len(pairs) == 1 else None


def observe_nameplate_car(frame):
    """Detect any-color / sideways AI car via GT7 floating driver nameplate pill."""
    roi = frame[200:268, 260:700]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    dark_bg = cv2.blur((gray < 55).astype(np.float32), (35, 15)) > 0.45
    white_txt = (gray > 195) & dark_bg
    pill = cv2.dilate(white_txt.astype(np.uint8), np.ones((7, 25), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(pill)
    best = None
    for i in range(1, n):
        x, y, w, h, _ = stats[i].tolist()
        if not (52 <= w <= 185 and 12 <= h <= 28):
            continue
        # Verify vehicle body structure below the nameplate (reject blank sky/signs)
        bx0 = max(0, 260 + x - 15)
        bx1 = min(960, 260 + x + w + 15)
        by0 = min(539, 200 + y + h + 4)
        by1 = min(350, by0 + 62)
        if by1 <= by0 + 10 or bx1 <= bx0 + 20:
            continue
        body_gray = cv2.cvtColor(frame[by0:by1, bx0:bx1], cv2.COLOR_BGR2GRAY)
        if float(body_gray.std()) < 18.0:
            continue
        cx = (260 + x + w / 2.0) - 480.0
        est_w = int(round(w * 2.15))
        cand = Car(cx, est_w)
        if best is None or cand.width > best.width:
            best = cand
    return best


def observe(frame):
    if frame.shape != (540, 960, 3):
        raise ValueError("expected 960x540 BGR")
    b, g, r = cv2.split(frame[230:360, 150:820])
    mask = (cv2.subtract(r, g) > 42) & (cv2.subtract(r, b) > 40)
    road = mask[40:, 50:610]
    raw = int(road.sum())
    blobs = cv2.dilate(mask.astype(np.uint8), np.ones((5, 9), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(blobs)
    cars = []
    for label, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        # Body rises above the road overlay. Reject shallow stripes and signs.
        if (
            y <= 33
            and y + h >= 64
            and w >= 78
            and h >= 34
            and 1.05 * h <= w <= 4.2 * h
            and area > 0.28 * w * h
        ):
            cars.append((label, Car(x + w / 2 - 330, w)))
    if not cars and raw < 1200:
        return raw, paired_lamps(mask)
    if len(cars) != 1:
        return raw, None
    label, car = cars[0]
    # Keep ambiguous wide bands and any substantial red outside the body.
    outside = road & (labels[40:, 50:610] != label)
    if (
        outside.sum() > 1200
        or (
            road[60:].sum(axis=1).max() > 1.6 * max(1, road[:30].sum(axis=1).max())
            and raw > 7500
        )
        or road.sum(axis=1).max() > 340
    ):
        return raw, None
    return int(outside.sum()), car


def clear_side(frame, side):
    # Sample the near passing corridor for neutral asphalt, excluding HUD.
    x = 480 + side * 115
    patch = frame[301:348:2, x - 65 : x + 65 : 2]
    hi, lo = patch.max(axis=2), patch.min(axis=2)
    return ((hi - lo < 35) & (lo > 35) & (hi < 205)).mean() > 0.76


class Traffic:
    def __init__(self):
        self.side = self.bias = 0
        self.last_seen = self.last = -1
        self.previous = None
        self.rapid = False
        self.guard = 0
        self.mode = "clear"
        self.evade_side = 0
        self.evade_m = 0.0
        self.evade_brake = 0

    def plan(self, t, frame, angles, offset, speed, safe):
        red, car = observe(frame)
        dt = min(0.2, max(0, t - self.last))
        self.last = t
        # Residual paint at the outer edge must not release a side guard.
        # Retain normal bend steering and road braking, never start a new
        # pass with the looser condition used to finish an existing one.
        aligned = angles is not None and max(abs(angles)) <= 7 and speed >= 130
        straight = aligned and safe >= speed - 3 and red < 1000
        stale = t - self.last_seen > 0.55
        if not aligned or stale or red >= 4000:
            self.guard = 0
        if not straight or stale:
            self.side = self.bias = 0
        target = 0
        gas, brake = 255, 0
        self.mode = "clear"
        if car:
            self.guard = (
                (1 if car.x > 0 else -1)
                if aligned and car.gap > 0 and car.width >= 145
                else 0
            )
            recent = t - self.last_seen <= 0.3 and self.previous is not None
            closing = recent and car.width > self.previous.width
            self.rapid = not recent or car.width - self.previous.width > max(
                8, 100 * (t - self.last_seen)
            )
            self.last_seen = t
            self.previous = car
            side = self.side or (-1 if car.x > 0 else 1)
            if (
                straight
                and offset is not None
                and abs(offset) < (115 if self.side else 90)
                and (self.side or closing)
                and car.gap < 85
                and abs(car.x) < 180
                and car.x * side <= 0
                and (self.side or car.width < 205)
                and clear_side(frame, side)
            ):
                self.side = side
                target = side * min(58, max(0, 82 - car.gap))
                self.mode = "pass"
            else:
                self.mode = "alongside" if car.gap > 0 else "approach"
            if car.gap < 45 and car.width >= 145:
                self.mode = "follow"
                gas = 140 if closing else 190
                if car.width >= 205:
                    gas = 0
                    brake = 245 if car.width >= 280 or car.gap < -65 else 135
        elif self.side or self.guard:
            self.mode = "return"
        if (
            offset is None
            or not straight
            or (
                car
                and (
                    car.x * self.side > 0
                    or (self.side and not clear_side(frame, self.side))
                )
            )
        ):
            self.bias = 0
        else:
            self.bias += float(np.clip(target - self.bias, -140 * dt, 140 * dt))
            if target and self.side * offset < 0:
                # The suggested line can lie directly under the rival.
                offset *= max(0, 1 - abs(self.bias) / 30)
            offset += self.bias
        # Suppress only the line correction toward the opponent.
        if offset is not None and self.guard * offset > 0:
            offset = 0
        # Aggressive full-throttle evasion line (works in corners AND straights for any-color cars).
        self.evade_brake = 0
        if car and car.width >= 120 and car.gap < 75 and abs(car.x) < 170:
            pref = self.evade_side or (1 if car.x <= 0 else -1)
            if clear_side(frame, pref):
                ev_side = pref
            elif clear_side(frame, -pref):
                ev_side = -pref
            else:
                ev_side = 0
            if ev_side != 0:
                self.evade_side = ev_side
                mag = float(np.interp(car.width, [120, 165, 220], [2.4, 3.2, 3.8]))
                tgt_m = ev_side * mag
                self.evade_m += float(np.clip(tgt_m - self.evade_m, -10.0 * dt, 10.0 * dt))
            else:
                self.evade_side = 0
                if car.width >= 250 and abs(car.x) < 70:
                    self.evade_brake = 245
        else:
            self.evade_m += float(np.clip(-self.evade_m, -4.0 * dt, 4.0 * dt))
            if abs(self.evade_m) < 0.2:
                self.evade_side = 0
        return red, offset, gas, brake


class TrafficLap(Lap):
    """Use step_frame on every fresh frame. Lap.step remains the S42 baseline."""

    def __init__(self, speed, track, start=0, mu=1.0):
        super().__init__(speed, track, start, mu=mu)
        self.traffic = Traffic()
        self.last_close = -10.0
        self.last_adjacent = -10.0

    def step_frame(self, t, v, a, frame, offset):
        x, _, limit = self.track.T
        safe = np.interp(self.pos + np.arange(0, 161, 5), x, limit).min()
        red, offset, gas, brake = self.traffic.plan(t, frame, a, offset, self.v, safe)
        cmd = super().step(t, v, a, red, offset)
        if cmd is None:
            return None
        s, g, b = cmd
        # A rival can cross the nose shortly after leaving the camera edge.
        if self.traffic.mode == "alongside":
            self.last_adjacent = t
        if (
            a is not None
            and t - self.last_adjacent < 0.45
            and offset is None
            and self.v > 175
            and abs(a[5]) >= 26
            and abs(a[4] - a[0]) >= 20
        ):
            gas = min(gas, 85)
            if red >= 1500:
                brake = max(brake, 155)
        # S43 chicane: the opponent moved aside at 45 km/h, exposing
        # a distant apex and restoring full throttle in a single update.
        if brake and self.v < 100:
            self.last_close = t
            # Keep emergency braking for a rapidly expanding or very large car.
            if (
                self.v < 85
                and self.traffic.previous.width < 310
                and not self.traffic.rapid
            ):
                brake = min(brake, int(np.interp(self.v, [40, 65, 85], [65, 120, 190])))
        elapsed = t - self.last_close
        if elapsed < 1.2 and self.v < 100:
            gas = min(gas, int(np.interp(elapsed, [0, 0.5, 1.2], [80, 115, 255])))
            if a is not None and self.v < 80 and abs(a[0]) > 8 and a[0] * s < 0:
                # Near heading disagrees with the turn: taper the countersteer.
                limit = int(np.interp(abs(a[0]), [8, 22, 35], [23000, 6500, 0]))
                self.s = s = int(np.clip(s, -limit, limit))
        b = max(b, brake)
        return s, 0 if b else min(g, gas), b
