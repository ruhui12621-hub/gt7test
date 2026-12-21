"""Conditional replay, SI units. Current R92CP 2->3 upshift only."""

from dataclasses import dataclass

import numpy as np


def read_gear(frame, two, three):
    def patch(im):
        x = im[375:399, 487:519, 1].astype(float).ravel()
        return (x - x.mean()) / max(x.std(), 1)

    q = patch(frame)
    scores = np.array([patch(ref) @ q / q.size for ref in (two, three)])
    if scores.max() < 0.9 or abs(scores[0] - scores[1]) < 0.06:
        return None
    return int(scores.argmax() + 2)


@dataclass
class Dynamics:
    shift: float
    drive: np.ndarray
    yaw: np.ndarray
    grip: float


def steering(s, old):
    return np.array([s, old, s * abs(s), np.clip(s * 3, -1, 1)])


def engine(v, g, third, cut):
    return np.array([1, (v - 36) / 5, (g - 198) / 40, float(third), float(cut)])


def train(runs):
    thresholds = []
    X = []
    Y = []
    L = []
    Z = []
    peaks = []
    for a, gear in runs:
        t, _d, v, s, g, _m, _f, w, ay, ax = a
        if len(gear) != len(t) or not np.isin(gear, [2, 3]).all():
            raise ValueError("Need aligned 2/3 gear labels")
        edges = np.flatnonzero(np.diff(gear) == 1) + 1
        thresholds.extend(v[edges - 1])
        peaks.append(max(np.hypot(ay, ax) / (0.5 + 0.5 * (v / 38) ** 2)))
        for i in range(2, len(v) - 1):
            X.append(engine(v[i], g[i], gear[i] == 3, i + 1 in edges or i in edges))
            Y.append((v[i + 1] - v[i]) / (t[i + 1] - t[i]))
            L.append(steering(s[i - 1], s[i - 2]))
            Z.append(w[i])
    if not thresholds:
        raise ValueError("Missing upshift example")
    X = np.array(X)
    drive = np.linalg.solve(X.T @ X + np.diag([0.1, 1, 1, 1, 0.25]), X.T @ Y)
    return Dynamics(
        float(np.median(thresholds)),
        drive,
        np.linalg.lstsq(L, Z, rcond=None)[0],
        max(peaks),
    )


def replay(a, model, start=2, count=None, initial=2, just_shifted=False):
    t, _d, v, s, g, _m, _f, _w, _ay, _ax = a
    if start < 2 or start >= len(t):
        raise ValueError("Need two steering history rows")
    speed = v[start]
    third = initial == 3
    result = []
    for i in range(
        start, min(len(t), start + count + 1 if count is not None else len(t))
    ):
        demand = speed * (steering(s[i - 1], s[i - 2]) @ model.yaw)
        bound = model.grip * (0.5 + 0.5 * (speed / 38) ** 2)
        lateral = np.clip(demand, -bound, bound)
        shift = not third and speed >= model.shift and g[i] >= 198
        accel = engine(speed, g[i], third, shift or just_shifted) @ model.drive
        cap = np.sqrt(max(0, bound**2 - lateral**2))
        result.append([speed, 2 + int(third), lateral, demand])
        if i + 1 < len(t):
            speed += np.clip(accel, -cap, cap) * (t[i + 1] - t[i])
        third = third or shift
        just_shifted = shift
    return np.array(result)


def held_out(runs):
    """One fold per run, conditional on logged control sequences, ~5 Hz."""
    from local_sim import fit_car

    result = []
    for n, (a, gear) in runs.items():
        others = [x for k, x in runs.items() if k != n]
        model = train(others)
        old = fit_car([z for z, _ in others])
        t, _, v, s, g, _, _, _, ay, _ = a
        for i in range(2, len(t) - 5):
            pred = replay(a, model, i, 5, gear[i], gear[i] > gear[i - 1])[-1]
            u = v[i]
            for j in range(i, i + 5):
                u += np.dot(
                    [1, u - 36, (g[j - 1] - 198) / 40, (0.14 * s[j - 1] * u / 10) ** 2],
                    old,
                ) * (t[j + 1] - t[j])
            result.append(
                [
                    n,
                    t[i],
                    t[i + 5],
                    3.6 * v[i + 5],
                    3.6 * pred[0],
                    3.6 * u,
                    ay[i + 5],
                    pred[2],
                    0.14 * s[i + 4] * v[i],
                    gear[i + 5],
                    pred[1],
                ]
            )
    return np.asarray(result)
