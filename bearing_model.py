"""Predict near bearing 0.4 s ahead with speed-dependent steering response."""

from collections import deque

import numpy as np


def features(a, s, v, old, old_s):
    u = (v - 150) / 80
    x = np.r_[a[:5], s / 1000, old_s / 1000, a[:3] - old[:3]]
    return np.r_[x, x * u, x * u * u]


def samples(path):
    import ast

    rows = []
    for line in path.read_text().splitlines():
        f = line.split(maxsplit=8)
        z = f[8].split(")")[0]
        if "[" not in z or f[6] == "None":
            continue
        a = np.array(ast.literal_eval(z[z.index("[") : z.index("]") + 1]))
        rows.append((float(f[0]), a, int(f[3]), int(f[6])))
    for i in range(1, len(rows) - 2):
        t, a, s, v = rows[i]
        t0, b, s0, _ = rows[i - 1]
        t1, c, _, _ = rows[i + 2]
        if 0.13 < t - t0 < 0.28 and 0.33 < t1 - t < 0.47:
            yield features(a, s, v, b, s0), c[0], a[0], a[0] + 2 * (a[0] - b[0]), v


def fit(rows):
    x = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    w = np.ones(len(y))
    for _ in range(5):
        coef = np.linalg.solve((x.T * w) @ x + 300 * np.eye(x.shape[1]), (x.T * w) @ y)
        w = np.minimum(1, 5 / np.maximum(abs(y - x @ coef), 1e-6))
    return coef


if __name__ == "__main__":
    import sys
    from pathlib import Path

    runs = [list(samples(Path(d) / "data")) for d in sys.argv[1:]]
    coef = fit(runs[0])
    print(coef.round(6).tolist())
    for rows in runs:
        for group in (rows, [r for r in rows if r[-1] < 140]):
            errors = np.array(
                [[abs(y - h), abs(y - l), abs(y - x @ coef)] for x, y, h, l, v in group]
            )
            print(len(group), errors.mean(0).round(3))


class Predictor:
    def __init__(self, coef):
        self.coef = coef
        self.history = deque()
        self.prediction = None
        self.delta = 0

    def correct(self, t, a, s, v, clear):
        self.prediction = None
        self.delta = 0
        if a is None:
            self.history.clear()
            return s
        self.history.append((t, a, s))
        while len(self.history) > 1 and self.history[1][0] <= t - 0.2:
            self.history.popleft()
        t0, b, old = min(self.history, key=lambda r: abs(t - 0.2 - r[0]))
        if 0.13 < t - t0 < 0.28:
            self.prediction = float(features(a, s, v, b, old) @ self.coef)
            if (
                clear
                and 55 < v < 140
                and abs(s) > 3000
                and max(abs(a[:4])) > 9
                and self.prediction * s < 0
            ):
                # Release steering before a predicted sign change, without
                # reversing the underlying driver's command.
                self.delta = int(np.clip(self.prediction * 150, -1850, 1850))
        return s + self.delta


class Crossings:
    """Require three consistent readings near the end of each lap."""

    def __init__(self, digits):
        self.digits = digits
        self.lap = 1
        self.count = 0

    def update(self, frame, pos):
        import cv2

        if pos < 12500:
            self.count = 0
            return False
        x = cv2.cvtColor(frame[39:57, 144:162], cv2.COLOR_BGR2GRAY).astype(float)
        x -= x.mean()
        score = self.digits @ (x.ravel() / max(np.linalg.norm(x), 1e-6))
        match = int(score.argmax()) == self.lap and score.max() > 0.85
        self.count = self.count + 1 if match else 0
        if self.count < 3:
            return False
        self.count = 0
        self.lap += 1
        return True


class EntryGuard:
    """Experimental response to opposing near and far bearings on corner entry."""

    def __init__(self):
        self.until = -1
        self.side = 0

    def apply(self, t, a, v, prediction, cmd, clear):
        s, g, b = cmd
        if not clear or a is None or not 55 < v < 140:
            self.until = -1
            return cmd
        side = 1 if s > 0 else -1
        if (
            prediction is not None
            and abs(s) > 4500
            and side * prediction < -8
            and side * a[0] < -5
            and side * a[3] > 15
        ):
            self.until = t + 0.4
            self.side = side
        if t > self.until or self.side != side:
            return cmd
        # Do not increase throttle or undo an existing brake.
        scale = np.interp(t - self.until, [-0.4, 0], [0.55, 1])
        return int(s * scale), min(g, 80), b
