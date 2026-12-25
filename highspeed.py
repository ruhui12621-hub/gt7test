import numpy as np

from adaptive import lateral_limit
from hud_speed import Speed, _gray, _unit


class FastSpeed(Speed):
    def read(self, frame):
        a = _gray(frame)
        if _unit(a[:, 414:432]) @ self.templates[2] < 0.74:
            return super().read(frame)
        speed = 2
        for x in (434, 454):
            corr = self.templates @ _unit(a[:, x : x + 18])
            if max(corr) < 0.74 or np.diff(np.sort(corr)[-2:])[0] < 0.012:
                return None
            speed = 10 * speed + int(corr.argmax())
        return speed


def braking_distance(v, target, lag=0.16):
    """Integrate v/a(v) with effective braking under the current assists."""
    if v <= target:
        return 0.0
    k = 2.3 / 100**2
    return (
        np.log((14 + k * v * v) / (14 + k * target * target)) / (2 * k * 3.6**2)
        + lag * v / 3.6
    )


class Cruise:
    def __init__(self, speed):
        self.v = speed
        self.s = 0
        self.last = self.seen = self.d = 0
        self.red = 0
        self.trim = 0.0
        self.hazard = 0
        self.report = None

    def step(self, t, v, a, red, offset):
        dt = t - self.last
        self.last = t
        if v is not None and abs(v - self.v) < 6 + 95 * (t - self.seen):
            self.v = v
            self.seen = t
        self.d += self.v * dt / 3.6
        if t - self.seen > 1.2 or dt > 0.45:
            return None
        if a is None:
            self.report = None
            return 0, 130, 0
        # In a chicane reversal (near and far bearings oppose), weight the
        # near bearing higher so the car clears the first apex instead of
        # cutting across the inside blue/green island.
        if a[0] * a[2] < 0:
            bend = 0.80 * a[0] + 0.20 * a[1]
        else:
            bend = 0.35 * a[0] + 0.45 * a[1] + 0.2 * a[2]
        e = offset or 0
        load = abs(
            2 * (self.v / 3.6) ** 2 * np.sin(np.deg2rad(bend)) / 68
        ) / lateral_limit(self.v)
        # Decay lateral feedback over short marker gaps.
        self.trim = (
            self.trim * np.exp(-dt / 0.32)
            if offset is None
            else np.clip(e * 68, -12000, 12000)
        )
        trim = self.trim
        gain = np.interp(self.v, [110, 190, 250], [940, 500, 270])
        # Sustained same-direction preview, independent of pavement color.
        sign = np.sign(a[2])
        coherent = min(sign * a[3], sign * a[4], sign * a[5])
        approaching = coherent >= 14 and abs(a[2]) >= 10 and sign * a[0] >= 3
        self.hazard = self.hazard + 1 if approaching else 0
        if self.hazard >= 2:
            gain = max(gain, 780)
        target = np.clip(gain * bend + trim, -31500, 31500)
        self.s = int(np.clip(target, self.s - 5000, self.s + 5000))
        gas = int(np.interp(load, [0, 0.85, 1.15, 1.6], [255, 255, 200, 120]))
        # Avoid accelerating into a second apex while near bearing crosses zero.
        spread = abs(a[4] - a[0])
        if abs(a[4]) > 38 and spread > 29 and self.v > 100:
            gas = min(gas, int(np.interp(self.v, [100, 110, 125], [200, 90, 0])))
        brake = 0
        self.red = self.red + 1 if red > 7500 else 0
        need = braking_distance(self.v, 105)
        if self.red >= 2 and self.v > 113:
            brake = int(np.interp(need, [0, 15, 60], [110, 165, 245]))
            gas = 0
        if self.hazard >= 2 and self.v > 125:
            # Use a shorter lookahead as the near and far bearings converge.
            horizon = np.interp(abs(a[2]), [10, 22, 35], [105, 65, 38])
            if need + 0.28 * self.v / 3.6 >= horizon:
                brake = max(brake, 210)
                gas = 0
        self.report = (round(self.d, 1), round(float(need), 1), a.tolist())
        return self.s, gas, brake
