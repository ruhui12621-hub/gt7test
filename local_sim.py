"""Local perturbation model. Positive offset is right of the recorded path."""

import numpy as np


def target(near, far, lead, apex):
    # Shift the visual aiming point according to turn-in and sustained curvature.
    return lead * np.clip((far - 2 * near) / 6, -1, 1) + apex * np.clip(near / 6, -1, 1)


def action(route, gas, lead, apex, floor, bend):
    if route is None or gas < 163:
        return 0, gas
    m, f = route
    return float(target(m, f, lead, apex)), max(gas, floor if abs(m) < 4 else bend)


def fit_car(traces):
    X, Y = [], []
    for trace in traces:
        _t, _d, v, _s, g, _m, _f, _w, ay, ax = trace
        X.extend(
            np.column_stack(
                [v * 0 + 1, v - 36, (np.roll(g, 1) - 198) / 40, (ay / 10) ** 2]
            )[1:-1]
        )
        Y.extend(ax[1:-1])
    return np.linalg.lstsq(X, Y, rcond=None)[0]


def corridor(distance, anchors, height=0.72, width=11, horizon=270):
    # Each anchor is station, image x at row 315, side (-1 left, +1 right).
    station, x, side = np.asarray(anchors, float).T
    if (
        not np.all(np.diff(station) > 0)
        or not np.isin(side, [-1, 1]).all()
        or height <= 0
        or width <= 0
        or horizon >= 315
    ):
        raise ValueError("Invalid edge survey")
    center = (x - 480) * height / (315 - horizon) - side * width / 2
    mid = np.interp(distance, station + 625 * height / (315 - horizon), center)
    return mid - width / 2, mid + width / 2


def simulate(
    trace,
    anchors,
    policies,
    car,
    height=0.72,
    width=11,
    steer_gain=0.14,
    feedback=0.32,
    limit=10.6,
):
    _t, d, v, _s, g, m, f, w, ay, ax = trace
    lead, apex, floor, bend = np.asarray(policies, float).T
    left, right = corridor(d, anchors, height, width)
    speed = np.full_like(lead, v[0])
    offset = np.zeros_like(lead)
    angle = offset.copy()
    elapsed = offset.copy()
    lag = offset.copy()
    last_gas = offset.copy()
    clear = np.full_like(lead, np.inf)
    peak = offset.copy()
    paths = []
    for i, ds in enumerate(np.diff(d)):
        paths.append(np.stack([offset, speed, angle], axis=1))
        k = w[i] / v[i]
        if d[i] >= 80:
            clear = np.minimum(clear, np.minimum(offset - left[i], right[i] - offset))
        aim = target(m[i], f[i], lead, apex)
        command = feedback * (aim / 28 - offset - 20 * angle)
        dist = ds * (1 - k * offset) / np.cos(angle)
        curvature = k + steer_gain * lag / v[i]
        lateral = curvature * speed**2
        peak = np.maximum(peak, abs(lateral))
        accel = (
            ax[i]
            + car[1] * (speed - v[i])
            + car[2] * last_gas / 40
            + car[3] * ((lateral / 10) ** 2 - (ay[i] / 10) ** 2)
        )
        speed_next = np.sqrt(np.maximum(100, speed**2 + 2 * dist * accel))
        # Residual correction preserves measured speed under the original inputs.
        base = np.sqrt(max(100, v[i] ** 2 + 2 * ds * ax[i]))
        speed_next += v[i + 1] - base
        elapsed += 2 * dist / (speed + speed_next)
        speed = speed_next
        delta = curvature * dist - k * ds
        offset = offset + dist * np.sin(angle + delta / 2)
        angle = angle + delta
        lag = command
        last_gas = np.maximum(0, (floor if abs(m[i]) < 4 else bend) - g[i])
    paths.append(np.stack([offset, speed, angle], axis=1))
    valid = (
        (clear >= 1.15) & (peak <= limit) & (abs(offset) < 0.5) & (abs(angle) < 0.03)
    )
    return np.column_stack([elapsed, speed, clear, peak, valid]), np.array(paths)
