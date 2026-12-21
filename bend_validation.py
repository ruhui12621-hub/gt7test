"""Validate on a complete unseen bend across every lap, not on shuffled frames."""

import numpy as np

from radial import features, fit


def examples(run, frame, group, speed, steer, angles, yaw):
    """Aligned 5 Hz arrays. steer is raw stick input, yaw in rad/s."""
    rows = []
    for j in range(2, len(frame) - 3):
        if group[j] < 0 or frame[j + 3] - frame[j - 2] != 5:
            continue
        x = features(angles[j], angles[j - 2], speed[j], steer[j - 1])
        if np.isfinite(x).all() and np.isfinite(yaw[j + 3]):
            rows.append([run, group[j], frame[j], speed[j], yaw[j + 3], *x])
    return np.array(rows)


def evaluate(data, guard=6):
    """For aligned retries with identical sampling rate and similar start times."""
    X = data[:, 5:]
    y = data[:, 4]
    out = []
    for group in np.unique(data[:, 1]):
        test = data[:, 1] == group
        lo, hi = data[test, 2].min(), data[test, 2].max()
        train = (data[:, 2] < lo - guard) | (data[:, 2] > hi + guard)
        if not train.any():
            raise ValueError("No training bends")
        coef = fit(X[train], y[train])
        out.append(
            np.column_stack([data[test, :5], X[test] @ coef, X[test, -1] * 0.42])
        )
    return np.vstack(out)
