"""Radial mini-map lookahead for the 960x540 bumper HUD."""

import cv2
import numpy as np

ANGLES = np.arange(-90, 91, 2)
RADII = np.arange(4, 32)


def grid(bias):
    a = np.deg2rad(ANGLES)[None, :]
    r = RADII[:, None]
    return (479.5 + r * np.sin(a) + bias * np.cos(a) - 440).astype("f"), (
        473.5 - r * np.cos(a) + bias * np.sin(a) - 438
    ).astype("f")


GRIDS = [grid(i) for i in (-2.7, 0, 2.7)]


def radial(im):
    patch = im[438:515, 440:520].mean(axis=2).astype("f")
    l, c, r = [cv2.remap(patch, x, y, cv2.INTER_LINEAR) for x, y in GRIDS]
    score = np.clip(c - 0.5 * (l + r), 0, 60)
    paths = []
    value = -0.05 * ANGLES**2
    for row in score:
        choices = (
            np.lib.stride_tricks.sliding_window_view(
                np.pad(value, 6, constant_values=-1e6), 13
            )
            - np.arange(-6, 7) ** 2 * 0.6
        )
        parent = choices.argmax(axis=1)
        paths.append(parent - 6)
        value = row + choices[np.arange(len(value)), parent]
    j = value.argmax()
    cols = []
    for parent in paths[::-1]:
        cols.append(j)
        j += parent[j]
    cols = cols[::-1]
    conf = score[np.arange(len(cols)), cols]
    if np.median(conf[:14]) < 10:
        return None
    a = ANGLES[cols]
    return np.array([a[i : i + 4].mean() for i in (0, 4, 8, 13, 19, 24)])


def features(angles, old, speed, steer):
    a = np.asarray(angles) / 40
    diff = a - np.asarray(old) / 40
    return np.r_[a, diff, (speed - 120) / 50 * a, steer / 30000]


def fit(X, y):
    X, y = np.asarray(X), np.asarray(y)
    w = np.ones(len(y))
    for _ in range(6):
        coef = np.linalg.solve(
            X.T @ (X * w[:, None]) + 4 * np.eye(X.shape[1]), X.T @ (w * y)
        )
        w = np.minimum(1, 0.12 / np.maximum(0.001, abs(y - X @ coef)))
    return coef


COEF = np.array(
    [
        -0.06117881,
        0.12028159,
        0.11419514,
        0.02209158,
        -0.02125461,
        0.02136105,
        0.05824387,
        0.04605066,
        -0.06047714,
        0.01197361,
        0.05213194,
        -0.00746741,
        -0.11882694,
        -0.13990947,
        -0.06993727,
        0.06467062,
        0.08273968,
        0.02619124,
        0.23310243,
    ]
)


class Corner:
    def __init__(self):
        self.hist = []
        self.steer = 0
        self.speed = None
        self.last_seen = None
        self.loaded = False
        self.straight = None
        self.report = None

    def step(self, t, angles, kph, offset, red=False):
        if kph is not None and 40 < kph < 200:
            self.speed = kph
        if self.speed is None:
            return None
        if angles is None:
            if self.last_seen is None or t - self.last_seen > 0.35:
                return None
            angles = self.hist[-1][1]
        else:
            self.last_seen = t
        self.hist = [h for h in self.hist if t - h[0] < 0.7]

        def prev(delay):
            return (
                min(self.hist, key=lambda h: abs(t - h[0] - delay))
                if self.hist
                else (t, angles, self.steer)
            )

        forecast = features(angles, prev(0.4)[1], self.speed, prev(0.2)[2]) @ COEF
        near, mid, far = angles[:3]
        bend = 0.3 * near + 0.45 * mid + 0.25 * far
        demand = 0.55 * bend * 0.016 + 0.45 * forecast
        # Use the guide only as bounded feedback, with a small deadband.
        e = offset or 0
        trim = np.clip(np.sign(e) * max(abs(e) - 30, 0) * 34, -5700, 5700)
        target = np.clip(60000 * demand + trim, -31700, 31700)
        self.steer = int(np.clip(target, self.steer - 4800, self.steer + 4800))
        self.hist.append((t, angles, self.steer))
        load = abs(demand) * self.speed / 3.6
        gas = int(np.interp(load, [0, 8, 13, 17, 21], [225, 218, 193, 156, 108]))
        brake = 0
        if red and load > 12:
            gas = 0
            brake = int(np.clip((load - 11) * 16, 0, 165))
        if abs(bend) > 18:
            self.loaded = True
        if self.loaded and abs(bend) < 6 and abs(far) < 10:
            if self.straight is None:
                self.straight = t
            if t - self.straight > 0.52:
                return None
        else:
            self.straight = None
        self.report = (float(forecast), float(bend), float(load))
        return self.steer, gas, brake


class Transfer:
    """Transfer on sustained opposite curvature after a loaded bend."""

    def __init__(self):
        self.sign = 0
        self.count = 0
        self.active = False

    def update(self, a):
        if a is None:
            self.count = 0
            return self.active
        bend = 0.3 * a[0] + 0.45 * a[1] + 0.25 * a[2]
        if not self.sign and abs(bend) > 20:
            self.sign = np.sign(bend)
        ready = bend * self.sign < -12 and a[3] * self.sign < -20
        self.count = self.count + 1 if ready else 0
        self.active = self.active or self.count >= 2
        return self.active
