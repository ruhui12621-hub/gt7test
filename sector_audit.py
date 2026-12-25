"""Expected arrival-time split table & Sim-to-Real sector discrepancy auditor.

Generates a 1,000m sector expected arrival timetable from offline_sim.py and compares
every completed PS5 lap against it, flagging any sector with large time or speed error.
"""

from pathlib import Path

import numpy as np

from offline_sim import VehicleParams, simulate_lap
from udp_driver import UDPTrackDriver
from udp_track import load_udp_lap


def build_expected_timetable(opt_npz, ref_npz, mu=0.92, step_m=1000):
    """Run offline_sim and return list of (s0, s1, t_arrive_s, dt_s, v_min_kph)."""
    drv = UDPTrackDriver.from_npz(opt_npz, v_top_kph=274.0, mu=mu, grip_scale=1.00)
    res = simulate_lap(drv, ref_npz, params=VehicleParams())
    ss = res["ss"]
    vs = res["vs"]
    dt = 0.05
    ts = np.arange(len(ss), dtype=np.float64) * dt
    n_max = int(ss.max())
    table = []
    t_prev = 0.0
    for s0 in range(0, n_max - 200, step_m):
        s1 = min(n_max, s0 + step_m)
        m = (ss >= s0) & (ss < s1)
        if not np.any(m):
            continue
        t_arr = float(ts[m][-1])
        table.append((s0, s1, t_arr, t_arr - t_prev, float(vs[m].min())))
        t_prev = t_arr
    return table, res["lap_time_s"]


def audit_real_lap(run_dir, opt_npz, ref_npz, mu=0.92, step_m=1000, flag_dt_s=1.2):
    """Compare a completed PS5 lap against the offline expected arrival timetable."""
    table, t_sim_tot = build_expected_timetable(opt_npz, ref_npz, mu=mu, step_m=step_m)
    arr = load_udp_lap(run_dir)
    ref = np.load(ref_npz)
    rx, rz = ref["x"], ref["z"]
    idxs = np.array([int(np.hypot(rx - x, rz - z).argmin()) for x, z in arr[:, 1:3]])
    ts = arr[:, 0] - arr[0, 0]
    vs = arr[:, 3]

    print(f"=== SECTOR AUDIT: {Path(run_dir).name} (sim_tot={t_sim_tot:.1f}s vs real={ts[-1]:.1f}s) ===")
    print("Sector(m)     | t_sim  t_real | dt_sim dt_real  diff  | vmin(sim/real) | flag")
    t_prev_r = 0.0
    flagged = []
    for s0, s1, t_sim, dt_sim, vmin_sim in table:
        m = (idxs >= s0) & (idxs < s1)
        if not np.any(m):
            continue
        t_r = float(ts[m][-1])
        dt_r = t_r - t_prev_r
        t_prev_r = t_r
        vmin_r = float(vs[m].min())
        diff = dt_r - dt_sim
        flag = "LARGE_GAP" if (abs(diff) > flag_dt_s or vmin_r < vmin_sim - 15.0) else "ok"
        if flag != "ok":
            flagged.append((s0, s1, round(diff, 2), round(vmin_sim, 1), round(vmin_r, 1)))
        print(
            f"{s0:5d}-{s1:5d}m | {t_sim:5.1f}s {t_r:5.1f}s | {dt_sim:5.2f}s {dt_r:6.2f}s {diff:+5.2f}s | "
            f"{vmin_sim:5.1f}/{vmin_r:5.1f}   | {flag}"
        )
    return flagged


if __name__ == "__main__":
    import sys

    base = Path(
        r"C:\Users\admin\Documents\Codex\2026-12-21\https-github-com-ruhui12621-hub-gt7test\work"
    )
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else base / "WIN_L2"
    audit_real_lap(run, base / "repo" / "track_udp_opt.npz", base / "repo" / "track_udp.npz")
