import numpy as np

from adaptive import lateral_limit
from highspeed import Cruise, braking_distance


def preview(a, v):
    # Estimate local curvature from the change in chord bearing.
    drift = abs(a[3] - a[0])
    radius = 6 * 13 / (2 * np.deg2rad(max(1, drift)))
    target = 150
    for _ in range(4):
        target = np.clip(3.6 * np.sqrt(0.85 * lateral_limit(target) * radius), 105, 185)
    distance = braking_distance(v, target) + 0.25 * v / 3.6 if v > target else 0.0
    return float(target), float(distance)


class Linked(Cruise):
    def step(self, t, v, a, red, offset):
        # At a tight reversal, old lateral feedback can oppose the new apex.
        if (
            a is not None
            and self.v < 125
            and a[0] * a[2] < 0
            and abs(a[2]) > 15
            and a[2] * a[3] > 0
            and abs(a[3]) > 25
        ):
            if offset is not None and offset * a[2] < 0:
                offset *= 0.25
            elif offset is None and self.trim * a[2] < 0:
                self.trim *= 0.25
        cmd = super().step(t, v, a, red, offset)
        if cmd is None or a is None:
            return cmd
        s, g, b = cmd
        target, distance = preview(a, self.v)
        # Anticipate direction changes at high speed, but don't cut inside slow chicane islands.
        if a[1] * a[3] < 0 and abs(a[3]) > 10 and (self.v >= 145 or abs(a[0]) < 3):
            self.s = s = int(
                np.clip(s + np.clip(90 * a[3], -2200, 2200), -31500, 31500)
            )
        if self.hazard >= 2 and distance > 55 and self.v > target + 6:
            g, b = 0, max(b, 180)
        if (
            self.hazard >= 2
            and self.red == 0
            and self.v < target
            and abs(a[2]) < 18
            and abs(a[4]) < 33
        ):
            g, b = 215, 0
        self.report += (round(target), round(distance))
        return s, g, b
