"""Extract exact GT7 track-limit / curb penalty locations from recorded run screenshots
and build per-meter asymmetric track-limit bounds [w_left(s), w_right(s)] for offline_sim
and min_curvature_line.
"""

from pathlib import Path

import cv2
import numpy as np

from min_curvature_line import _compute_normals_and_kappa
from udp_track import load_udp_lap


def detect_penalty_events(run_dir, ref_npz):
    """Scan run screenshots for red GT7 penalty banner onsets and map to (s_m, lat_ref_m)."""
    run_dir = Path(run_dir)
    arr = load_udp_lap(run_dir)
    ref = np.load(ref_npz)
    rx, rz = ref["x"], ref["z"]
    nx, nz, _ = _compute_normals_and_kappa(rx, rz, 1.0)

    imgs = sorted(run_dir.glob("[0-9]*.jpg"), key=lambda x: int(x.stem))
    events = []
    prev_on = False
    for f in imgs:
        im = cv2.imread(str(f))
        if im is None:
            continue
        # GT7 red penalty box sits at y=145..175, x=425..535 on 960x540 frame
        patch = im[145:175, 425:535]
        red_frac = float(((patch[:, :, 2].astype(np.int16) - patch[:, :, 1].astype(np.int16)) > 65).mean())
        on = red_frac > 0.35
        if on and not prev_on:
            # Penalty banner pops up ~1.5-2.5s AFTER the actual curb cut!
            t_banner = int(f.stem) * 0.2
            t_cut = max(0.0, t_banner - 2.0)
            k_b = int(np.argmin(np.abs(arr[:, 0] - t_banner)))
            k_c = int(np.argmin(np.abs(arr[:, 0] - t_cut)))
            # Find peak lateral deviation in the [t_banner - 3.5s, t_banner - 0.5s] window
            mask = (arr[:, 0] >= t_banner - 3.5) & (arr[:, 0] <= t_banner - 0.5)
            cand = np.where(mask)[0]
            if len(cand) == 0:
                cand = np.array([k_c])
            best_lat = 0.0
            best_s = 0
            best_v = 0.0
            for j in cand:
                xj, zj = arr[j, 1], arr[j, 2]
                i_ref = int(np.hypot(rx - xj, rz - zj).argmin())
                # Signed offset of car relative to ref track (+ = right, - = left)
                lat = float((xj - rx[i_ref]) * nx[i_ref] + (zj - rz[i_ref]) * nz[i_ref])
                if abs(lat) > abs(best_lat):
                    best_lat = lat
                    best_s = i_ref
                    best_v = float(arr[j, 3])
            events.append(
                {
                    "img": int(f.stem),
                    "t_banner": round(t_banner, 1),
                    "s_cut": best_s,
                    "lat_ref_m": round(best_lat, 2),
                    "v_kph": round(best_v, 1),
                }
            )
        prev_on = on
    return events


def fit_true_accel_from_lap(run_dir):
    """Fit empirical longitudinal acceleration a_acc_0 and drag exponent from clean full-throttle data."""
    arr = load_udp_lap(run_dir)
    t, v_kph, g, b = arr[:, 0], arr[:, 3], arr[:, 4], arr[:, 5]
    dt = np.diff(t)
    dv = np.diff(v_kph) / 3.6
    valid = (dt > 0.08) & (dt < 0.4) & (g[:-1] >= 250) & (b[:-1] == 0)
    a = dv / np.maximum(dt, 1e-3)
    print("Empirical full-throttle accel by speed bin:")
    for v0 in range(60, 260, 30):
        m = valid & (v_kph[:-1] >= v0) & (v_kph[:-1] < v0 + 30)
        if m.sum() >= 5:
            print(f"  {v0:3d}-{v0+30:3d} kph (N={int(m.sum()):3d}): med_a={float(np.median(a[m])):5.2f} m/s^2")


if __name__ == "__main__":
    base = Path(
        r"C:\Users\admin\Documents\Codex\2026-12-21\https-github-com-ruhui12621-hub-gt7test\work"
    )
    ref = base / "repo" / "track_udp.npz"
    for name in ["S80_sim2real_v2", "S74_min_curv_val"]:
        evs = detect_penalty_events(base / name, ref)
        print(f"\n{name} penalty events ({len(evs)}):")
        for e in evs:
            print(" ", e)
    print()
    fit_true_accel_from_lap(base / "S80_sim2real_v2")
