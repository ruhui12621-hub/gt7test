"""Read an archived run without sending controller input."""

import argparse
import csv
from pathlib import Path

import cv2

from tire_plan import TirePlan, wetness


def review(session, output, tire):
    plan = TirePlan(tire)
    with output.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "session_s", "gauge_fraction", "candidate"])
        for line in (session / "data").read_text().splitlines():
            t = float(line.split()[0])
            i = int(5 * t)
            image = session / f"{i:03}.jpg"
            value = wetness(cv2.imread(str(image))) if image.is_file() else None
            plan.observe(t, value)
            writer.writerow(
                [i, t, None if value is None else round(value, 3), plan.candidate()]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tire", choices=["RH", "IM"], required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    review(args.session, args.output, args.tire)
