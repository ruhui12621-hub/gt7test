"""Automated Spot-Check Inspector: finds the most suspicious overrun segment of a recorded lap
and extracts synchronized 60 Hz telemetry + matching 1 Hz video frame paths for visual review.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from lap_auditor import _sector_stats, classify_slow_cause
from mpc_driver import MPCTrackDriver
from offline_sim import VehicleParams, simulate_lap
from tire_plan import wet_mu


def build_ref_timetable(track_npz, profile_path, tire="IM", step_m=1000, *, verify=False):
    prof = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    params = VehicleParams.from_profile(profile_path)
    drv = MPCTrackDriver.from_npz(
        track_npz,
        v_top_kph=float(prof["v_top_kph"]),
        mu=wet_mu(tire, 0.0),
        grip_scale=float(prof["grip_scale"]),
        brake_scale=float(prof["brake_scale"]),
        steer_v_knots=prof["steer_v_knots"],
        steer_s_knots=prof["steer_s_knots"],
        acc_v_knots=prof["acc_v_knots"],
        acc_a_knots=prof["acc_a_knots"],
        speed_caps=(),
        latency_s=float(prof["latency_s"]),
    )
    res = simulate_lap(drv, track_npz, params=params, dt=0.05)
    if verify and (not res["completed"] or res["off_track_steps"] != 0):
        raise RuntimeError(
            f"R34 lap completed={res['completed']}, off_track_steps={res['off_track_steps']}"
        )
    ss, vs = res["ss"], res["vs"]
    ts = np.arange(len(ss), dtype=np.float64) * 0.05
    n_max = int(ss.max())
    table = {}
    t_prev = 0.0
    for s0 in range(0, n_max - 200, step_m):
        s1 = min(n_max, s0 + step_m)
        m = (ss >= s0) & (ss < s1)
        if not np.any(m):
            continue
        t_arr = float(ts[m][-1])
        table[s0 // step_m] = {
            "km": s0 // step_m,
            "dt_sim": round(t_arr - t_prev, 2),
            "min_v_sim": round(float(vs[m].min()), 1),
            "avg_v_sim": round(float(vs[m].mean()), 1),
        }
        t_prev = t_arr
    return table, res["lap_time_s"]


def find_suspicious_segments(session_dir, track_npz, profile_path, lap=None, top_k=3):
    session_dir = Path(session_dir)
    csv_path = session_dir / "udp_60hz.csv"
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_lap = defaultdict(list)
    for r in rows:
        lp = int(float(r["lap"]))
        if lp >= 1:
            by_lap[lp].append(r)

    if lap is not None:
        target_laps = [lap] if lap in by_lap else []
    else:
        # Pick completed laps (>= 80% of track length)
        target_laps = [lp for lp, rs in sorted(by_lap.items()) if len(rs) >= 3000]

    table, ref_lap_s = build_ref_timetable(track_npz, profile_path)
    frames = sorted(session_dir.glob("v_*.jpg"))

    reports = []
    for lp in target_laps:
        lrows = by_lap[lp]
        secs = _sector_stats(lrows)
        ranked = []
        for k, c in secs.items():
            if k not in table:
                continue
            b = table[k]
            diff = round(c["dt_s"] - b["dt_sim"], 2)
            # Exclude pit-in km13 negative diffs
            if diff <= 0.0:
                continue
            ranked.append({**c, "lap": lp, "dt_sim": b["dt_sim"], "min_v_sim": b["min_v_sim"], "diff_s": diff, "causes": classify_slow_cause(c)})
        ranked.sort(key=lambda x: -x["diff_s"])
        for seg in ranked[:top_k]:
            t0, t1 = seg["t_start"], seg["t_end"]
            seg_rows = [r for r in lrows if (t0 - 1.5) <= float(r["t"]) <= (t1 + 1.5)]
            # Sample ~0.5s telemetry snapshots
            trace = []
            last_t = -999.0
            for r in seg_rows:
                rt = float(r["t"])
                if rt - last_t >= 0.5:
                    last_t = rt
                    trace.append({
                        "t": round(rt, 2),
                        "s_m": round(float(r["s_m"]), 1),
                        "v": round(float(r["speed_kph"]), 1),
                        "err": round(float(r["lat_err"]), 2),
                        "steer": int(float(r["steer"])),
                        "gas": int(float(r["gas"])),
                        "brake": int(float(r["brake"])),
                        "f_slip": round(float(r["front_slip"]), 3),
                        "r_slip": round(float(r["rear_slip"]), 3),
                        "yaw": round(float(r["yaw_rate"]), 3),
                        "wet": round(float(r["wetness"]), 2),
                        "wear": round(float(r["tire_wear"]), 2),
                        "mode": r["mpc_mode"],
                    })
            # Map t0..t1 (1 Hz video frames: v_0000.jpg ~ t=0s)
            i_start = max(0, int(round(t0)) - 2)
            i_end = min(len(frames) - 1, int(round(t1)) + 2) if frames else -1
            matched_frames = [str(session_dir / f"v_{idx:04d}.jpg") for idx in range(i_start, i_end + 1) if (session_dir / f"v_{idx:04d}.jpg").exists()]
            seg["trace"] = trace
            seg["frames"] = matched_frames
            reports.append(seg)
    return {"ref_lap_s": round(ref_lap_s, 2), "spot_checks": reports}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session_dir", type=Path)
    p.add_argument("--track-map", type=Path, default=Path(__file__).with_name("track_udp_r34_ilc.npz"))
    p.add_argument("--profile", type=Path, default=Path(__file__).with_name("profiles") / "car_210_r34.json")
    p.add_argument("--lap", type=int, default=None)
    p.add_argument("--top", type=int, default=1)
    a = p.parse_args()
    rep = find_suspicious_segments(a.session_dir, a.track_map, a.profile, lap=a.lap, top_k=a.top)
    for sc in rep["spot_checks"]:
        print(
            f"\n=== SPOT-CHECK: LAP {sc['lap']} km{sc['km']:02d} ({sc['km']*1000}-{(sc['km']+1)*1000}m) | "
            f"dt={sc['dt_s']}s vs sim={sc['dt_sim']}s (diff={sc['diff_s']:+.2f}s) | "
            f"t={sc['t_start']}..{sc['t_end']}s | causes={sc['causes']} ==="
        )
        print(f"Frames ({len(sc['frames'])}): {sc['frames'][0] if sc['frames'] else 'none'} .. {sc['frames'][-1] if sc['frames'] else 'none'}")
        for tr in sc["trace"]:
            print(
                f"  t={tr['t']:6.2f} s={tr['s_m']:6.1f} v={tr['v']:5.1f} err={tr['err']:4.2f} "
                f"st={tr['steer']:6d} g={tr['gas']:3d} b={tr['brake']:3d} "
                f"fs={tr['f_slip']:+.3f} rs={tr['r_slip']:+.3f} yaw={tr['yaw']:+.3f} "
                f"w={tr['wet']:.2f} tw={tr['wear']:.2f} {tr['mode']}"
            )


if __name__ == "__main__":
    main()
