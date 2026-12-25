"""Evaluate saved predictions against future live readings, without fitting."""

import argparse
import ast
import csv
from pathlib import Path

import numpy as np


def evaluate(root, output):
    rows = []
    with (root / "events.csv").open() as events, (root / "data").open() as logs:
        for e, line in zip(csv.DictReader(events), logs, strict=True):
            f = line.split(maxsplit=8)
            t = float(e["time"])
            if abs(t - float(f[0])) > 0.001:
                raise ValueError("events and data out of sync")
            info, mode, _bias = f[8].rsplit(" ", 2)
            report = ast.literal_eval(info)
            heading = report[2][0] if report else None
            rows.append(
                [
                    int(t * 5),
                    round(t, 3),
                    int(e["lap"]),
                    round(float(e["pos"]), 1),
                    ast.literal_eval(f[6]),
                    heading,
                    ast.literal_eval(e["prediction"]),
                    int(e["delta"]),
                    int(f[3]),
                    int(f[4]),
                    int(f[5]),
                    mode,
                ]
            )
    errors = []
    with output.open("w", newline="") as out:
        w = csv.writer(out)
        w.writerow(
            [
                "frame",
                "time_s",
                "lap",
                "pos_m",
                "speed",
                "near_deg",
                "forecast_deg",
                "delta_steer",
                "steer",
                "gas",
                "brake",
                "traffic",
                "future_deg",
                "hold_abs_error",
                "model_abs_error",
            ]
        )
        for i, r in enumerate(rows):
            extra = []
            if i + 2 < len(rows):
                future = rows[i + 2]
                if (
                    r[2] == future[2]
                    and 0.33 < future[1] - r[1] < 0.47
                    and None not in [r[4], r[5], r[6], future[5]]
                ):
                    h = future[5]
                    extra = [h, abs(h - r[5]), round(abs(h - r[6]), 4)]
                    errors.append([r[2], r[4], r[7], *extra[1:]])
            w.writerow(r + (extra or ["", "", ""]))
    a = np.asarray(errors).reshape(-1, 5)
    for lap in sorted({r[2] for r in rows}):
        e = a[a[:, 0] == lap]
        for name, part in [
            ("all", e),
            ("slow", e[e[:, 1] < 140]),
            ("fast", e[e[:, 1] >= 140]),
            ("active", e[e[:, 2] != 0]),
        ]:
            if len(part):
                print(lap, name, len(part), part[:, 3:].mean(axis=0).round(3))
        changes = [r for r in rows if r[2] == lap and r[7]]
        print(
            "corrections",
            len(changes),
            "sectors",
            sorted({int(r[3] / 1000) for r in changes}),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.session, args.output)
