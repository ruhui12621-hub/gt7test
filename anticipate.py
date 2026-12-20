"""S21 map-based short horizon policy. Only uses timestamps for state history."""

import numpy as np


def preview(im):
    # Follow the thin bright route from above the car icon toward the horizon.
    patch = im[451:472, 447:513].astype(np.float32)
    gray = patch.mean(axis=2)
    peak = gray - np.maximum(np.roll(gray, 3, 1), np.roll(gray, -3, 1))
    scores = np.clip(peak, 0, 55)
    col = np.arange(66)
    value = -3 * (col - 32.5) ** 2
    trace = []
    costs = np.abs(col[:, None] - col[None, :])
    cost = 2 * costs + 1000 * (costs > 3)
    for row in scores[::-1]:
        choices = value[:, None] - cost
        trace.append(choices.argmax(axis=0))
        value = choices.max(axis=0) + row
    x = int(value.argmax())
    xs = []
    for parent in trace[::-1]:
        xs.append(x)
        x = parent[x]
    strength = scores[np.arange(len(xs)), xs]
    if np.median(strength) < 9:
        return None
    return (np.mean(xs[5:11]) - 32.5, np.mean(xs[:4]) - 32.5)


def fit(rows):
    """Fit [offset, change, near, far, previous steer, mean future steer] -> future offset.

    Use the future mean only for identifying the response to recorded commands.
    During inference replace it with each candidate constant steering command.
    Rows contain those six columns and the target in pixels, sampled at 5 Hz.
    """
    data = np.asarray(rows, dtype=float)
    if (
        data.ndim != 2
        or data.shape[1] != 7
        or len(data) < 7
        or not np.isfinite(data).all()
    ):
        raise ValueError("Expected finite n x 7 training data")
    scale = np.array([1, 1, 12, 7, 0.01, 0.01])
    X = data[:, :6] * scale
    y = data[:, 6]
    w = np.ones(len(y))
    for _ in range(12):
        coef = np.linalg.solve(
            X.T @ (w[:, None] * X) + np.eye(6) * 30000, X.T @ (w * y)
        )
        w = np.minimum(1, 25 / np.maximum(abs(y - X @ coef), 1))
    return coef * scale


COEF = (0.89388215, 0.35081134, 2.2336236, 5.29694445, -0.0018156437, -0.0021952527)


class Predict:
    """One instance per continuous run. Step returns steer, throttle, brake."""

    def update(self, t, frame):
        from dunlop import offset

        if frame.shape != (540, 960, 3) or frame.dtype != np.uint8:
            raise ValueError("Use 960x540 BGR uint8")
        return self.step(t, offset(frame), preview(frame))

    def __init__(self):
        self.history = []
        self.route = (0, 0)
        self.seen = -np.inf
        self.steer = 0
        self.lost = 0
        self.stats = None

    def step(self, t, x, route):
        if route is not None:
            self.route = route
            self.seen = t
        m, f = self.route if t - self.seen < 0.3 else (0, 0)
        if x is None:
            self.lost += 1
            x = self.history[-1][1] * 0.91 if self.history else 0
        else:
            self.lost = 0
        self.history = [r for r in self.history if t - r[0] < 0.65]
        last = self.history or [(t, x, self.steer)]
        old = min(last, key=lambda r: abs(t - r[0] - 0.4))
        prior = min(last, key=lambda r: abs(t - r[0] - 0.2))[2]
        change = np.clip(x - old[1], -110, 110)
        base = np.dot(COEF[:5], (x, change, m, f, prior))
        # Score 105 possible steering values under a constant-command forecast.
        candidates = np.arange(-26000, 26001, 500)
        pred = 0.6 * x + 0.4 * (base + COEF[5] * candidates)
        prior_turn = np.clip(m * 1200 + f * 270, -10000, 10000)
        cost = (
            pred**2 / 0.4
            + 0.000016 * (candidates - 0.38 * prior_turn) ** 2
            + 0.000008 * (candidates - self.steer) ** 2
        )
        best = cost.argmin()
        self.steer = int(
            np.clip(candidates[best], self.steer - 4200, self.steer + 4200)
        )
        self.history.append((t, x, self.steer))
        self.stats = (
            round(float(x), 1),
            round(float(m), 2),
            round(float(f), 2),
            round(float(0.6 * x + 0.4 * (base + COEF[5] * self.steer)), 1),
        )
        gas = 198 if abs(self.steer) < 11500 else 163
        if self.lost > 3:
            gas = 105
        return self.steer, gas, 0
