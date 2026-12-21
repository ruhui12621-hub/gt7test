import numpy as np

from radial import features, fit


def nonlinear(x):
    x = np.asarray(x)
    a = x[..., :6]
    z = x[..., 6:12]
    u = x[..., -1:]
    return np.concatenate(
        [
            x,
            2 * u**3,
            u * abs(a[..., 1:2]),
            2 * u * abs(a[..., 1:2] - a[..., 3:4]),
            2 * a[..., :3] * abs(u),
            a[..., :3] * abs(a[..., 1:2]),
            2 * z[..., :3] * abs(u),
        ],
        axis=-1,
    )


def state(a, old, v, s, earlier, red, coef):
    yaw = nonlinear(features(a, old, v, s)) @ coef
    return np.r_[
        a / np.array([10, 10, 12, 15, 19, 22]),
        (a - old) / 22,
        (v - 110) / 19,
        s / 16000,
        earlier / 19000,
        min(red / 13000, 1),
        yaw / 0.2,
    ]


def dataset(run, coef):
    X = []
    Y = []
    for i in range(3, len(run)):
        v, s, g, b, red, offset, *_ = run[i]
        a = run[i, 6:]
        X.append(state(a, run[i - 2, 6:], v, run[i - 1, 1], run[i - 3, 1], red, coef))
        Y.append([s, g, b, offset])
    return np.asarray(X), np.asarray(Y)


def command(x, offset, X, Y):
    d = np.sum((X - x) ** 2, axis=1)
    ids = np.argpartition(d, 8)[:8]
    p = np.exp((d.min() - d[ids]) / 1.15)
    s, g, b, e = np.average(Y[ids], axis=0, weights=p)
    if offset is not None:
        gain = np.interp(abs(s), [0, 14000, 26000], [51, 48, 7])
        s += np.clip((offset - e) * gain, -4700, 4700)
    if b > 78:
        g = 0
    else:
        b = 0
    return np.clip(s, -31700, 31700), g, b, d.min()


def lateral_limit(kph):
    return 9.80665 * np.interp(kph, [60, 120, 240], [1.34, 1.44, 1.67])


class Policy:
    def __init__(self, coef, X, Y):
        self.coef, self.X, self.Y = coef, X, Y
        self.history = []
        self.v = 130
        self.steer = 0
        self.report = None
        self.active = False
        self.free = False

    def step(self, t, v, a, red, offset):
        if v is not None and 45 < v < 285:
            self.v = v
        if not self.active:
            if v is None or v < 130 or a is None or abs(a[3]) > 14:
                return 0, 212, 0
            self.active = True
        if a is None:
            if not self.history or t - self.history[-1][0] > 0.4:
                return None
            return self.steer, 145, 0
        self.history = [h for h in self.history if t - h[0] < 0.85]

        def past(span):
            return (
                min(self.history, key=lambda h: abs(t - h[0] - span))
                if self.history
                else (t, a, 0)
            )

        x = state(
            a,
            past(0.4)[1],
            min(self.v, 169),
            past(0.2)[2],
            past(0.6)[2],
            red,
            self.coef,
        )
        yaw = x[-1] * 0.2
        s, g, b, dist = command(x, offset, self.X, self.Y)
        load = abs(yaw) * self.v / 3.6 / lateral_limit(self.v)
        if b > 0:
            g = 0
            if self.v < 130:
                s = np.clip(s, -4500, 4500)
        # Leave demonstration support if heading diverges or speed exceeds coverage.
        e = offset or 0
        bend = a[:3] @ [0.3, 0.45, 0.25]
        if self.v > 166 or (
            dist > 0.55
            and self.v > 108
            and abs(bend) > 17
            and abs(a[3]) > 26
            and e * bend > 2200
            and not b
        ):
            self.free = True
        if self.free:
            # Bearing to an intermediate point, with capped lateral correction.
            bearing = np.deg2rad(0.35 * a[0] + 0.45 * a[1] + 0.20 * a[2])
            desired = 2 * (self.v / 3.6) * np.sin(bearing) / 68
            load = abs(desired) * self.v / 3.6 / lateral_limit(self.v)
            s = np.clip(desired * 57000 + np.clip(e * 65, -12000, 12000), -31700, 31700)
            if abs(bend) < 9:
                s = np.clip(520 * bend + e * 75, -14000, 14000)
            g = np.interp(load, [0, 0.55, 0.9, 1.18], [225, 214, 172, 108])
            b = 0
            if red > 7500 and abs(a[2]) > 10 and self.v > 123:
                g, b = 0, 155
            if abs(a[4]) > 40 and self.v > 150:
                g = min(130, g)
        elif dist > 12:
            s = np.clip(bend * 850 + np.clip(e * 72, -13500, 13500), -31000, 31000)
            g = np.interp(load, [0, 0.5, 1, 1.25], [226, 217, 165, 110])
            b = 0
            if red > 13000 and abs(a[2]) > 12:
                g, b = 0, 170
        self.steer = int(np.clip(s, self.steer - 9000, self.steer + 9000))
        self.history.append((t, a, self.steer))
        self.report = (
            round(float(yaw), 4),
            round(float(load), 3),
            round(float(dist), 3),
        )
        return self.steer, round(g), round(b)


def calibrate(examples, runs):
    """Use independent arrays for each demonstration. No clock or location as input."""
    coef = fit(nonlinear(examples[:, 5:]), examples[:, 4])
    X, Y = map(np.vstack, zip(*(dataset(run, coef) for run in runs)))
    if len(X) < 9 or not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError("Need at least nine finite demonstration states")
    return coef, X, Y


def validate(examples, guard=6):
    from bend_validation import evaluate

    expanded = np.column_stack([examples[:, :5], nonlinear(examples[:, 5:])])
    old = evaluate(examples, guard)
    new = evaluate(expanded, guard)
    return np.column_stack([old, new[:, 5]])


def correct(x, base, bank):
    """Optional local yaw correction. bank contains training features and residuals."""
    x = np.asarray(x)
    X, r = bank
    dist = np.sum((X - x) ** 2, axis=1)
    idx = np.argpartition(dist, 10)[:10]
    weights = np.exp(-dist[idx] / 0.45)
    return base + weights @ r[idx] / (1 + weights.sum())


def residual_bank(examples, coef):
    X = examples[:, 5:]
    return X, examples[:, 4] - nonlinear(X) @ coef
