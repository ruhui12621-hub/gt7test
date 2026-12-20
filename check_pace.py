"""Extract a local 5 Hz run and validate against a separate run."""

import argparse
from pathlib import Path

import numpy as np

from pace_model import calibrate, kernel, windows


def extract(folder, digit_paths):
    import cv2

    from anticipate import preview
    from hud_speed import Speed

    def read(path):
        im = cv2.imread(str(path))
        if im is None:
            raise FileNotFoundError(path)
        return im

    digits = [read(p) for p in digit_paths]
    reader = Speed(digits, digits[4])
    rows = []
    for line in (folder / "data").read_text().splitlines():
        t, _, _, steer, gas, brake, *_ = line.split()
        if float(t) < 8:
            continue
        frame = read(folder / f"{int(float(t) * 5 + 0.0001):03d}.jpg")
        speed = reader.read(frame)
        rows.append(
            [
                float(t),
                speed if speed is not None else np.nan,
                int(steer),
                int(gas),
                int(brake),
                *(preview(frame) or (np.nan, np.nan)),
            ]
        )
    return np.asarray(rows)


def report(training, test):
    models = [calibrate(training, mode) for mode in (False, True)]
    peak = max(np.nanmax(run[:, 3]) for run in training)
    rows = []
    cases = {t: x for t, _, _, _, x in windows(test, True)}
    for t, v, end, y, x in windows(test):
        if t not in cases:
            continue
        estimates = []
        for (coef, X, w), z in zip(models, [x, cases[t]]):
            estimates.append(v + z @ coef + (kernel(z[None, :], X) @ w)[0])
        i = np.searchsorted(test[:, 0], t)
        outside = np.max(test[i - 3 : i + 5, 3]) > peak
        rows.append([t, v, end, y, v + x[2] * 10, *estimates, int(outside)])
    if not rows:
        raise ValueError("No comparable windows")
    return np.array(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, nargs="+", required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--digits", type=Path, nargs=10, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.test.resolve() in {p.resolve() for p in args.train}:
        ap.error("Keep the entire test run separate")
    data = report(
        [extract(p, args.digits) for p in args.train], extract(args.test, args.digits)
    )
    np.savetxt(
        args.out,
        data,
        delimiter=",",
        fmt="%.5f",
        header="start_s,current_kmh,end_s,actual_kmh,linear_kmh,forecast_kmh,planned_replay_kmh,above_training_gas",
        comments="",
    )
    for name, part in [
        ("all", data),
        ("bridge", data[data[:, 0] >= 34.65]),
        ("higher gas", data[data[:, 7] == 1]),
    ]:
        if len(part):
            print(
                name,
                len(part),
                "MAE hold, slope, forecast, planned replay",
                np.mean(abs(part[:, [1, 4, 5, 6]] - part[:, 3:4]), axis=0),
            )
