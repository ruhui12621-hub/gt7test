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
    def __init__(self, speed, track, start=0, mu=1.0):
        super().__init__(speed)
        self.track = track
        self.pos = start
        self.obs = []
        self.previous = 0
        # Friction scale (1.0 dry RH; automatically reduced in rain).
        self.mu = float(mu)

    def _brake_decel(self, v_kph):
        v_ms = v_kph / 3.6
        return max(7.0, (14.08 + 0.00106 * v_ms**2) * 0.86 * self.mu)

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
        raw_caps = np.interp(self.pos + ahead, x, limit)
        # Fitted R92CP downforce grip curve (~0.92 margin) scaled by live mu.
        a_lat = np.minimum(16.5, (12.2 + 0.00085 * (raw_caps / 3.6) ** 2) * self.mu)
        floor = max(52.0, 78.0 * np.sqrt(min(1.0, self.mu)))
        caps = np.clip(raw_caps * np.sqrt(a_lat / 13.0), floor, 260)
        # Tight hairpins (Mulsanne 82.9, Arnage 86.7) are underestimated by the
        # 78m chord in track42.npy; scale with mu so rain slows them smoothly.
        caps = np.where(raw_caps < 88.0, 74.0 * np.sqrt(self.mu), caps)
        a_dec = self._brake_decel(self.v)
        # Speed-proportional latency margin: later in slow corners, safer at 270+ km/h.
        margin = max(32.0, 0.16 * self.v)
        safe = np.sqrt(caps**2 + 2 * a_dec * 3.6**2 * np.maximum(0, ahead - margin)).min()
        # Only let a map prediction intervene when live geometry agrees.
        spread = abs(a[4] - a[0])
        if self.v > safe + 3 and self.v > 64 and spread > 12 and abs(a[4]) > 16:
            g, b = 0, max(b, int(np.interp(self.v - safe, [3, 25], [125, 230])))
        # Avoid surging back to full throttle mid-corner before the apex.
        # Live geometry gate catches tight corners underestimated by track42 (Indy/Dunlop)
        # without starving Ch1/Ch2 exits down to 60 km/h.
        if (
            (safe < 80 and abs(a[4]) >= 52 and self.v > 72)
            or (abs(a[3]) >= 45 and abs(a[2]) >= 30 and self.v > 76)
            or (abs(a[4]) >= 52 and abs(a[3]) >= 42 and self.v > 76)
        ):
            g = min(g, int(np.interp(self.v, [76, 86, 98], [240, 155, 0])))
        # Prevent full-lock + full-throttle understeer into outer gravel/walls.
        if abs(self.s) >= 24000 and max(abs(a[0]), abs(a[1])) >= 22 and self.v > 78:
            g = min(
                g, int(np.interp(max(abs(a[0]), abs(a[1])), [22, 48], [170, 95]))
            )
        # Traction-circle throttle cap in reduced grip (rain / damp tires).
        if self.mu < 0.88 and abs(s) >= 10000 and g > 0 and self.v >= 35:
            lat_demand = min(1.0, abs(s) / 31500.0)
            g_lim = int(np.clip(255 * (self.mu**1.2) * (1.15 - 0.55 * lat_demand), 95, 255))
            g = min(g, g_lim)
        if (
            self.v > 175
            and self.v > safe + 18
            and abs(a[3]) > 12
            and abs(a[5]) > 21
            and a[2] * a[4] > 0
            and abs(a[2]) >= 8
        ):
            g, b = 0, max(b, 195)
        # Truly delay reversal turn-in so tight S-chicanes (Dunlop/Ford 2) clip the
        # legal curb instead of jumping inside — and shed excess entry speed so
        # the car doesn't wash wide onto the outside blue apron (0'02.500 penalty).
        if (
            self.v < 135
            and a[0] * a[2] < 0
            and abs(a[2]) > 14
            and abs(a[3]) > 19
        ):
            self.s = s = int(
                np.clip(s - np.clip(a[2] * 145, -4200, 4200), -31500, 31500)
            )
            if self.v > 94:
                g, b = 0, max(b, int(np.interp(self.v, [94, 118], [135, 210])))
            elif self.v > 84:
                g = min(g, 100)
        # Second-apex wide-exit protection (e.g. Ford 2 after a[0] clears zero).
        if (
            self.v > 96
            and self.v < 135
            and abs(a[0]) < 16
            and abs(a[2]) >= 20
            and abs(a[3]) >= 30
            and abs(a[4]) >= 36
            and a[2] * a[4] > 0
        ):
            g, b = 0, max(b, int(np.interp(self.v, [96, 120], [140, 215])))
        # Guard against spurious high-speed kink spikes when the map is clear.
        if self.v >= 180 and safe >= 210 and abs(a[4]) < 22:
            self.s = s = int(np.clip(s, -16000, 16000))
            if b >= 180 and red < 4000:
                b = 0
        self.report += (round(float(self.pos)), round(float(safe)))
        return s, g, b
