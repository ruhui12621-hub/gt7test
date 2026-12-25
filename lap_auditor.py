"""Automated Post-Lap Slow-Segment Auditor & Safe Sim-to-Real ILC Updater.

Compares every 1 km sector of a completed 60 Hz session against a reference lap:
  1. Flags every slow segment (diff > slow_thresh_s, default 1.0 s) and automatically
     classifies its root cause from 60 Hz telemetry:
       - WALL_HIT_OR_OFFTRACK
       - TANK_SLAPPER
       - COLLISION_IMPACT
       - TRAFFIC_OVER_EVASION
       - TIRE_WEAR_OR_WET_GRIP
       - CONSERVATIVE_SPEED (clean tracking -> eligible for Sim-to-Real ILC speedup)
  2. Optionally performs safe per-50 m Sim-to-Real mu_map(s) ILC updates ONLY on clean,
     traffic-free segments (non_clear < 10%, max_lat_err < 2.0 m, dry/light-damp).
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_csv_rows(csv_path):
    with open(csv_path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _sector_stats(rows):
    """Aggregate 60 Hz rows by 1 km sector, handling wrap-around cleanly."""
    sec = defaultdict(list)
    for r in rows:
        k = int(float(r["s_m"]) // 1000)
        sec[k].append(r)
    out = {}
    for k, rs in sorted(sec.items()):
        # Drop isolated wrap-around rows (e.g. km 13 at t=0.0s before crossing S/F)
        if len(rs) < 10:
            continue
        ts = [float(r["t"]) for r in rs]
        # Keep only the longest contiguous time run in this km
        splits = [0] + [i for i in range(1, len(ts)) if ts[i] - ts[i - 1] > 5.0] + [len(ts)]
        best_a, best_b = max(((splits[i], splits[i + 1]) for i in range(len(splits) - 1)), key=lambda ab: ab[1] - ab[0])
        rs = rs[best_a:best_b]
        n = len(rs)
        dt = float(rs[-1]["t"]) - float(rs[0]["t"])
        vs = [float(r["speed_kph"]) for r in rs]
        errs = [abs(float(r["lat_err"])) for r in rs]
        steers = [float(r["steer"]) for r in rs]
        slips = [abs(float(r.get("rear_slip", 0.0))) for r in rs]
        wears = [float(r.get("tire_wear", 0.0)) for r in rs]
        wets = [float(r.get("wetness", 0.0)) for r in rs]

        # Count rapid tank-slapper sign flips (|steer| >= 24000 flipping sign within 1.0s)
        flips = 0
        last_sign = 0
        last_t = -10.0
        for r in rs:
            st = float(r["steer"])
            if abs(st) >= 24000.0:
                sg = 1 if st > 0 else -1
                rt = float(r["t"])
                if last_sign != 0 and sg != last_sign and (rt - last_t) <= 1.0:
                    flips += 1
                last_sign = sg
                last_t = rt

        # Count sudden deceleration impacts (dv < -15 kph in 0.25s without brake)
        impacts = 0
        last_imp = -10.0
        for i in range(15, n):
            dv = vs[i] - vs[i - 15]
            if dv < -15.0 and int(float(rs[i]["brake"])) < 50:
                rt = float(rs[i]["t"])
                if rt - last_imp > 2.5:
                    impacts += 1
                    last_imp = rt

        non_clear = sum(1 for r in rs if r.get("mpc_mode", "clear") != "clear") / n
        blocked = sum(1 for r in rs if r.get("mpc_mode", "clear") == "blocked") / n
        sat = sum(1 for s in steers if abs(s) >= 30500.0) / n

        out[k] = {
            "km": k,
            "dt_s": round(dt, 2),
            "avg_v": round(sum(vs) / n, 1),
            "min_v": round(min(vs), 1),
            "avg_err": round(sum(errs) / n, 2),
            "max_err": round(max(errs), 2),
            "sat_pct": round(sat * 100.0, 1),
            "p95_slip": round(float(np.percentile(slips, 95)), 3),
            "avg_wear": round(sum(wears) / n, 2),
            "avg_wet": round(sum(wets) / n, 2),
            "non_clear_pct": round(non_clear * 100.0, 1),
            "blocked_pct": round(blocked * 100.0, 1),
            "flips": flips,
            "impacts": impacts,
            "t_start": round(float(rs[0]["t"]), 1),
            "t_end": round(float(rs[-1]["t"]), 1),
        }
    return out


def classify_slow_cause(sec):
    """Classify the primary root cause of a slow sector from 60 Hz metrics."""
    causes = []
    if sec["max_err"] >= 5.0 or sec["min_v"] < 25.0:
        causes.append("WALL_HIT_OR_OFFTRACK")
    if sec["flips"] >= 2:
        causes.append("TANK_SLAPPER")
    if sec["impacts"] >= 1:
        causes.append("COLLISION_IMPACT")
    if sec["non_clear_pct"] >= 35.0 or sec["blocked_pct"] >= 8.0:
        causes.append("TRAFFIC_OVER_EVASION")
    if sec["avg_wear"] >= 0.65 or sec["avg_wet"] >= 0.25:
        causes.append("TIRE_WEAR_OR_WET_GRIP")
    if not causes:
        causes.append("CONSERVATIVE_SPEED")
    return causes


def audit_lap(session_csv, baseline_csv, slow_thresh_s=1.0):
    """Compare session_csv vs baseline_csv per km and classify every slow segment."""
    cur_rows = load_csv_rows(session_csv)
    base_rows = load_csv_rows(baseline_csv)
    cur_sec = _sector_stats(cur_rows)
    base_sec = _sector_stats(base_rows)

    sectors = []
    slow_segments = []
    total_diff = 0.0
    for k in sorted(set(cur_sec) & set(base_sec)):
        c, b = cur_sec[k], base_sec[k]
        diff = round(c["dt_s"] - b["dt_s"], 2)
        total_diff += diff
        entry = {**c, "base_dt_s": b["dt_s"], "diff_s": diff, "base_avg_v": b["avg_v"]}
        if diff > slow_thresh_s:
            entry["causes"] = classify_slow_cause(c)
            slow_segments.append(entry)
        sectors.append(entry)

    return {
        "session_csv": str(session_csv),
        "baseline_csv": str(baseline_csv),
        "total_diff_s": round(total_diff, 2),
        "slow_count": len(slow_segments),
        "slow_segments": slow_segments,
        "sectors": sectors,
    }


def apply_clean_sim2real_ilc(session_csv, track_npz, out_npz, bin_m=50.0, mu_min=0.72, mu_max=1.18):
    """Safe Sim-to-Real 50 m mu_map(s) ILC update using ONLY clean, traffic-free segments."""
    rows = load_csv_rows(session_csv)
    d = dict(np.load(track_npz))
    n = len(d["s"])
    mu_map = d["mu_map"].astype(np.float64).copy() if "mu_map" in d else np.ones(n, dtype=np.float64)

    bins = defaultdict(list)
    for r in rows:
        b = int(float(r["s_m"]) // bin_m)
        bins[b].append(r)

    boosted, trimmed, skipped = 0, 0, 0
    for b, rs in bins.items():
        if len(rs) < 8:
            continue
        non_clear = sum(1 for r in rs if r.get("mpc_mode", "clear") != "clear") / len(rs)
        avg_wet = sum(float(r.get("wetness", 0.0)) for r in rs) / len(rs)
        avg_wear = sum(float(r.get("tire_wear", 0.0)) for r in rs) / len(rs)
        if non_clear >= 0.10 or avg_wet >= 0.22 or avg_wear >= 0.65:
            skipped += 1
            continue
        max_err = max(abs(float(r["lat_err"])) for r in rs)
        sat = sum(1 for r in rs if abs(float(r["steer"])) >= 30500.0) / len(rs)
        p95_slip = float(np.percentile([abs(float(r.get("rear_slip", 0.0))) for r in rs], 95))

        i0 = max(0, int(b * bin_m))
        i1 = min(n, int((b + 1) * bin_m))
        if max_err > 2.2 or p95_slip > 0.14 or sat > 0.35:
            mu_map[i0:i1] = np.clip(mu_map[i0:i1] - 0.025, mu_min, mu_max)
            trimmed += 1
        elif max_err < 0.75 and sat < 0.08 and p95_slip < 0.08:
            mu_map[i0:i1] = np.clip(mu_map[i0:i1] + 0.015, mu_min, mu_max)
            boosted += 1

    # Smooth mu_map gently (30 m moving average) so speed profile has no steps
    k = np.ones(31, dtype=np.float64) / 31.0
    pad = np.concatenate([mu_map[-15:], mu_map, mu_map[:15]])
    mu_map = np.convolve(pad, k, mode="valid")
    # Preserve Le Mans heavy-braking & high-speed corner safety caps
    for s0, s1, cap in (
        (3650, 4150, 0.88),   # Chicane 1 heavy braking
        (5650, 6220, 0.85),   # Chicane 2 heavy braking + exit (covers 6050-6200m overshoot)
        (7500, 8050, 0.85),   # Mulsanne downhill heavy braking
        (8800, 9280, 0.84),   # Narrow Mulsanne-to-Indianapolis high-speed kink
        (9300, 9750, 0.84),   # Indianapolis high-speed right + braking into hairpin (dry & wet)
        (9750, 10150, 0.86),  # Arnage
        (11150, 11600, 0.86), # Porsche Curves entry heavy braking
        (11900, 12300, 0.84), # Porsche Curves mid/exit
        (13180, 13480, 0.78), # Ford Chicane 2 sausage curbs
    ):
        if s1 <= n:
            mu_map[s0:s1] = np.minimum(mu_map[s0:s1], cap)
    d["mu_map"] = mu_map.astype(np.float32)
    np.savez(out_npz, **d)
    return {"boosted_bins": boosted, "trimmed_bins": trimmed, "skipped_bins": skipped, "out_npz": str(out_npz)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session_csv", type=Path)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--slow-thresh", type=float, default=1.0)
    p.add_argument("--track-map", type=Path, default=None)
    p.add_argument("--out-map", type=Path, default=None)
    a = p.parse_args()
    rep = audit_lap(a.session_csv, a.baseline, slow_thresh_s=a.slow_thresh)
    if a.track_map is not None and a.out_map is not None:
        rep["ilc"] = apply_clean_sim2real_ilc(a.session_csv, a.track_map, a.out_map)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
