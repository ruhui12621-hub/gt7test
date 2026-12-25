"""Compare both controllers at the sampling rate of the archived S42 run."""

import ast
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from lap_curve import Lap
from traffic import TrafficLap


def replay(root, output):
    track = np.load(root / "track42.npy")
    before, after = Lap(182, track, 155), TrafficLap(182, track, 155)
    with output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "frame",
                "time",
                "hud_kmh",
                "recorded_brake",
                "base_steer",
                "base_gas",
                "base_brake",
                "new_steer",
                "new_gas",
                "new_brake",
                "mode",
                "bias_px",
            ]
        )
        for line in (root / "S42" / "data").read_text().splitlines():
            fields = line.split(maxsplit=8)
            t = float(fields[0])
            i = int(t * 5)
            offset, v = (ast.literal_eval(fields[j]) for j in (1, 6))
            report = ast.literal_eval(fields[8])
            a = np.array(report[2]) if report else None
            im = cv2.imread(str(root / "S42" / f"{i:03}.jpg"))
            if im is None:
                raise FileNotFoundError(i)
            b, g, r = cv2.split(im[270:360, 200:760])
            red = int(((cv2.subtract(r, g) > 42) & (cv2.subtract(r, b) > 40)).sum())
            old = before.step(t, v, a, red, offset)
            new = after.step_frame(t, v, a, im, offset)
            if old is None or new is None:
                raise RuntimeError(f"controller stopped at {i}")
            writer.writerow(
                [
                    i,
                    t,
                    v,
                    fields[5],
                    *old,
                    *new,
                    after.traffic.mode,
                    round(after.traffic.bias, 1),
                ]
            )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    replay(Path(sys.argv[1]), Path(sys.argv[2]))
