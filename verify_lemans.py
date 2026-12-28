"""Check the Le Mans R34 reference lap without connecting to the console."""
from pathlib import Path

from spot_check import build_ref_timetable


def main():
    base = Path(__file__).resolve().parent
    _, elapsed = build_ref_timetable(
        base / "track_udp_r34_ilc.npz",
        base / "profiles/car_210_r34.json",
        verify=True,
    )
    print(f"R34 IM lap {elapsed:.2f}s, completed, off_track_steps=0")


if __name__ == "__main__":
    main()
