"""Short-term speed forecasts from causal HUD and driver history."""

import numpy as np


def features(history):
    h = np.asarray(history, float)[-4:]
    if h.shape != (4, 7) or not np.isfinite(h).all():
        raise ValueError(
            "Need four valid time, km/h, steer, gas, brake, near, far rows"
        )
    if np.any((np.diff(h[:, 0]) < 0.08) | (np.diff(h[:, 0]) > 0.32)):
        raise ValueError("Discontinuous history")
    t, v, s, g, b, m, f = h[-1]
    slope = (v - h[0, 1]) / (t - h[0, 0])
    recent = (v - h[1, 1]) / (t - h[1, 0])
    return np.array(
        [
            1,
            (v - 110) / 40,
            slope / 10,
            recent / 10,
            (g - 190) / 40,
            (g - h[0, 3]) / 40,
            b / 100,
            h[0, 4] / 100,
            abs(s) / 15000,
            abs(m) / 6,
            abs(f) / 10,
            abs(f - 2 * m) / 8,
            (abs(s) - abs(h[0, 2])) / 10000,
        ]
    )


def scenario(history, commands):
    """Five planned gas/brake pairs starting now at 5 Hz. No future HUD data."""
    plan = np.asarray(commands, float)
    if (
        plan.shape != (5, 2)
        or not np.isfinite(plan).all()
        or np.any((plan < 0) | (plan > 255))
    ):
        raise ValueError("Expected 5 x 2 gas/brake commands in 0..255")
    h = np.array(history, float)
    if h.ndim != 2 or h.shape[1] != 7 or len(h) < 4:
        raise ValueError("Need four history rows")
    h[-1, 3:5] = plan[0]
    x = features(h)
    change = (plan[1:] - plan[0]) / [40, 100]
    return np.r_[x, change[:2].mean(axis=0), change[2:].mean(axis=0)]


def windows(rows, planned=False):
    for i in range(3, len(rows) - 5):
        past = rows[i - 3 : i + 1]
        try:
            x = scenario(past, rows[i : i + 5, 3:5]) if planned else features(past)
        except ValueError:
            continue
        t, v = rows[i, :2]
        end, target = rows[i + 5, :2]
        if 0.88 <= end - t <= 1.12 and np.isfinite(target):
            yield t, v, end, target, x


def fit(runs, planned=False):
    data = [(x, target - v) for r in runs for _, v, _, target, x in windows(r, planned)]
    if not data:
        raise ValueError("No valid windows")
    X, y = map(np.array, zip(*data))
    w = np.ones(len(y))
    for _ in range(10):
        coef = np.linalg.solve(
            X.T @ (X * w[:, None]) + 8 * np.eye(X.shape[1]), X.T @ (w * y)
        )
        w = np.minimum(1, 3 / np.maximum(abs(y - X @ coef), 1e-6))
    return coef


def predict(history, coef):
    return float(history[-1][1] + features(history) @ coef)


def kernel(a, b):
    diff = a[:, None, :] - b[None, :, :]
    return np.exp(-0.5 * np.sum(diff**2, axis=2))


def calibrate(runs, planned=False):
    runs = list(runs)
    coef = fit(runs, planned)
    samples = [(x, y - v) for run in runs for t, v, end, y, x in windows(run, planned)]
    X, Y = map(np.asarray, zip(*samples))
    residual = Y - X @ coef
    weights = np.linalg.solve(kernel(X, X) + np.eye(len(X)) * 0.5, residual)
    return coef, X, weights


def forecast(history, model, commands=None):
    coef, X, weights = model
    x = features(history) if commands is None else scenario(history, commands)
    if len(x) != len(coef):
        raise ValueError("Model and command mode differ")
    return float(history[-1][1] + x @ coef + (kernel(x[None, :], X) @ weights)[0])
