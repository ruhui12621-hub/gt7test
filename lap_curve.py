import numpy as np

from sequence_preview import Linked


def build(samples):
    """Rows: cumulative meters followed by six map bearings. Positive is right."""
    m = np.asarray(samples, float)
    d = m[:, 0]
    if len(m) < 10 or np.any(np.diff(d) <= 0) or not np.isfinite(m).all():
        raise ValueError("ordered finite distance samples required")
    # Chord bearing differences cancel vehicle heading.
    delta = m[:, 4] - m[:, 1]
    grid = np.arange(0, d[-1], 5.0)
    k = []
    for s in grid:
        w = np.exp(-(((d + 48 - s) / 18) ** 2))
        w *= np.minimum(np.r_[5, np.diff(d)], 14)
        w += 1e-20
        avg = np.average(delta, weights=w)
        k.append(np.average(delta, weights=w / np.maximum(1, abs(delta - avg) / 10)))
    curve = np.deg2rad(k) * 2 / 78
    limit = np.clip(3.6 * np.sqrt(13 / np.maximum(abs(curve), 1e-5)), 78, 260)
    return np.column_stack([grid, curve, limit])


class Lap(Linked):
    def __init__(self, speed, track, start=0):
        super().__init__(speed)
        self.track = track
        self.pos = start
        self.obs = []
        self.previous = 0

    def step(self, t, v, a, red, offset):
        dt = t - self.last
        cmd = super().step(t, v, a, red, offset)
        self.pos += self.d - self.previous
        self.previous = self.d
        if cmd is None or a is None:
            return cmd
        s, g, b = cmd
        x, k, limit = self.track.T
        self.obs.append((self.d, np.deg2rad(a[3] - a[0]) * 2 / 78))
        self.obs = [p for p in self.obs if self.d - p[0] < 115][-45:]
        if len(self.obs) >= 6:
            u, z = np.array(self.obs).T
            shift = np.arange(-60, 61, 5)
            pred = np.interp(self.pos + 48 + u - self.d + shift[:, None], x, k)
            loss = np.minimum(abs(pred - z), 0.009).mean(axis=1) + abs(shift) * 0.000012
            self.pos += np.clip(shift[loss.argmin()] * dt * 0.85, -dt * 10, dt * 10)
        ahead = np.arange(25, 161, 5)
        caps = np.interp(self.pos + ahead, x, limit)
        safe = np.sqrt(caps**2 + 2 * 13 * 3.6**2 * np.maximum(0, ahead - 38)).min()
        # Only let a map prediction intervene when live geometry agrees.
        spread = abs(a[4] - a[0])
        if self.v > safe + 6 and self.v > 122 and spread > 12 and abs(a[4]) > 16:
            g, b = 0, max(b, int(np.interp(self.v - safe, [6, 30], [115, 210])))
        if (
            self.v > 175
            and abs(a[3]) > 12
            and abs(a[5]) > 21
            and a[2] * a[4] > 0
            and abs(a[2]) >= 8
        ):
            g, b = 0, max(b, 195)
        if self.v < 125 and a[0] * a[2] < 0 and abs(a[2]) > 14 and abs(a[3]) > 23:
            self.s = s = int(
                np.clip(s + np.clip(a[2] * 225, -5500, 5500), -31500, 31500)
            )
            if self.v > 80:
                g = min(g, 110)
        self.report += (round(float(self.pos)), round(float(safe)))
        return s, g, b
