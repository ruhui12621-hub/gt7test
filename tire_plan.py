"""Le Mans bumper HUD. Advisory only: no pit or controller inputs."""

import itertools
from collections import deque
from math import isfinite
from statistics import median


def wetness(frame):
    """Fraction of the 43-pixel HUD bar filled, or None for an unreadable HUD."""
    if frame.shape != (540, 960, 3):
        raise ValueError("expected 960x540 BGR")
    strip = frame[480:523]
    # The right edge should contrast with the background and tire panel.
    if strip[:, 175].mean() - strip[:, 177].mean() < 22:
        return None
    b, g, r = strip[:, 169:172].mean(axis=1).T
    fill = (b > 200) & (g > 190) & (b - r > 12)
    if not fill.any():
        return 0.0
    rows = int(fill.sum())
    # Reject reflections not connected to the bottom of the scale.
    if fill[-rows:].sum() < 0.85 * rows or not fill[-2:].any():
        return None
    return rows / 43


def wet_mu(tire, w):
    """Estimated tire friction scale (relative to dry RH = 1.0) from HUD wetness."""
    if w is None:
        return 0.84 if tire == "IM" else 0.72
    if tire == "IM":
        if w <= 0.18:
            return 0.96
        if w <= 0.45:
            return 0.96 - (w - 0.18) * 0.44  # 0.84 at w=0.45
        if w <= 0.70:
            return 0.84 - (w - 0.45) * 0.64  # 0.68 at w=0.70
        return max(0.50, 0.68 - (w - 0.70) * 0.65)
    # RH dry slick loses grip sharply once standing water appears (>0.30).
    if w <= 0.18:
        return 1.0
    if w <= 0.30:
        return 1.0 - (w - 0.18) * 1.1
    if w <= 0.50:
        return 0.868 - (w - 0.30) * 1.55
    return max(0.38, 0.558 - (w - 0.50) * 0.60)


def aquaplane_cap_kph(tire, w):
    """Optional straight-line speed ceiling to avoid aquaplaning in deep water."""
    if w is None:
        return None
    if tire == "RH":
        if w >= 0.55:
            return 170.0
        if w >= 0.42:
            return 195.0
        return None
    if w >= 0.80:
        return 195.0
    if w >= 0.68:
        return 215.0
    return None


class TirePlan:
    """Use game seconds, monotonically increasing across laps, at 1-5 Hz."""

    def __init__(self, tire="RH"):
        if tire not in ("RH", "IM"):
            raise ValueError(tire)
        self.tire = tire
        self.samples = deque()
        self.changed = -float("inf")

    def fitted(self, t, tire):
        """Call only after a confirmed change, not on a recommendation."""
        if tire not in ("RH", "IM"):
            raise ValueError(tire)
        if tire != self.tire:
            self.changed = t
            self.tire = tire
            self.samples.clear()

    def observe(self, t, value):
        if not isfinite(t) or (self.samples and t <= self.samples[-1][0]):
            raise ValueError("expected increasing game time")
        if value is not None and not 0 <= value <= 1:
            raise ValueError(value)
        self.samples.append((t, value))
        while self.samples and t - self.samples[0][0] > 30:
            self.samples.popleft()

    def candidate(self):
        data = [(t, v) for t, v in self.samples if v is not None]
        if not data or self.samples[-1][1] is None:
            return None
        t = data[-1][0]
        if (
            t - data[0][0] < 28
            or len(data) < 25
            or any(b[0] - a[0] > 3 for a, b in itertools.pairwise(data))
        ):
            return None
        if t - self.changed < 300:
            return self.tire
        med = median(v for _, v in data)
        tail = median(v for s, v in data if t - s <= 8)
        if max(med, tail) <= 0.18:
            return "RH"
        if self.tire == "RH" and min(med, tail) >= 0.36:
            return "IM"
        return self.tire

    def at_pit_entry(self, pit_loss_s, expected_gain_s):
        """Total expected gain over remaining suitable track time before pit cost."""
        target = self.candidate()
        if not target or target == self.tire:
            return self.tire
        if pit_loss_s is None or expected_gain_s is None:
            return self.tire
        if (
            not all(isfinite(x) for x in (pit_loss_s, expected_gain_s))
            or pit_loss_s < 0
        ):
            raise ValueError("invalid estimate")
        return target if expected_gain_s > pit_loss_s + 5 else self.tire
