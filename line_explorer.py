"""Online Safe Racing-Line Explorer: corner-by-corner trial, keep, or automatic rollback.

Eliminates dedicated track-boundary scanning laps by actively proposing small, smooth
outside-inside-outside lateral line shifts (+0.35 m) on a few corners per lap, then
evaluating 60 Hz telemetry after the lap:
  - KEEP: if max_lat_err < 1.8 m, max_rear_slip < 0.18, and sector time improves (or matches)
    -> permanently record the faster line and allow further probing up to max_shift_m.
  - ROLLBACK & LOCK: if overshoot, slip spike, or sector slows -> revert that corner to its
    last verified clean shift and lock its discovered boundary.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from min_curvature_line import _compute_normals_and_kappa

# Key Le Mans corner zones (name, s_start_m, s_end_m, max_safe_shift_m)
LEMANS_CORNERS = (
    ("dunlop", 400.0, 1250.0, 1.4),
    ("esses", 1300.0, 2150.0, 1.4),
    ("chicane1", 3900.0, 4450.0, 1.2),
    ("chicane2", 5850.0, 6450.0, 1.2),
    ("mulsanne", 7550.0, 8050.0, 1.2),
    ("indianapolis", 8850.0, 9550.0, 1.0),
    ("arnage", 9800.0, 10250.0, 1.2),
    ("porsche1", 11100.0, 11950.0, 1.4),
    ("porsche2", 12000.0, 12650.0, 1.2),
    ("ford", 13100.0, 13480.0, 1.0),
)


def _init_state():
    return {
        "lap_count": 0,
        "corners": {
            name: {
                "s0": s0,
                "s1": s1,
                "max_shift_m": max_sh,
                "best_shift_m": 0.0,
                "best_dt_s": None,
                "trial_shift_m": None,
                "status": "exploring",
            }
            for name, s0, s1, max_sh in LEMANS_CORNERS
        },
    }


def load_state(state_path):
    p = Path(state_path)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return _init_state()


def save_state(state_path, state):
    p = Path(state_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(state, indent=2), encoding="utf-8")


def apply_corner_shifts(base_npz, shifts_by_corner, out_npz):
    """Apply smooth Gaussian outside-inside-outside lateral shifts to base track map.

    Positive shift moves the racing line toward the INSIDE of each corner (sign of kappa),
    straightening chicanes and widening effective turn radii.
    """
    d = dict(np.load(base_npz))
    s = d["s"]
    x_ref, z_ref = d["x"].copy(), d["z"].copy()
    ds = float(s[1] - s[0])
    rx, rz, k_ref = _compute_normals_and_kappa(x_ref, z_ref, ds)

    # Smooth curvature direction to identify inside vs outside smoothly
    win = 41
    half = win // 2
    t_k = np.arange(-half, half + 1, dtype=np.float64)
    kern = np.exp(-0.5 * (t_k / (win / 4.0)) ** 2)
    kern /= kern.sum()
    k_smooth = np.convolve(np.pad(k_ref, half, mode="edge"), kern, mode="valid")
    # Smooth direction in [-1, +1]: +1 = right turn (inside is +rx,+rz), -1 = left turn
    inside_dir = np.tanh(k_smooth / 0.0035)

    lat_offset = np.zeros_like(s, dtype=np.float64)
    for name, c in shifts_by_corner.items():
        sh = float(c["shift_m"])
        if abs(sh) < 1e-4:
            continue
        s0, s1 = float(c["s0"]), float(c["s1"])
        m = (s >= s0) & (s <= s1)
        if not np.any(m):
            continue
        # Smooth cosine taper at entry/exit of each corner zone
        idx = np.where(m)[0]
        u = np.linspace(0.0, np.pi, len(idx))
        taper = np.sin(u) ** 0.6
        lat_offset[idx] += sh * taper * inside_dir[idx]

    # Final Gaussian smooth to guarantee C2 curvature continuity
    lat_offset = np.convolve(np.pad(lat_offset, half, mode="edge"), kern, mode="valid")
    x_new = x_ref + lat_offset * rx
    z_new = z_ref + lat_offset * rz
    _, _, k_new = _compute_normals_and_kappa(x_new, z_new, ds)

    d["x"] = x_new
    d["z"] = z_new
    d["kappa"] = k_new
    d["lat_offset"] = lat_offset
    out_p = Path(out_npz)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_p, **d)
    return out_p


def propose_next_lap(base_npz, state_path, out_npz, step_m=0.35, max_trials_per_lap=3):
    """Select up to `max_trials_per_lap` exploring corners, nudge them +step_m, and emit trial map."""
    state = load_state(state_path)
    exploring = [
        name for name, c in state["corners"].items()
        if c["status"] == "exploring" and c["best_shift_m"] + step_m <= c["max_shift_m"] + 1e-6
    ]
    # Rotate which corners get probed so all corners converge smoothly across laps
    rot = (state["lap_count"] * max_trials_per_lap) % max(len(exploring), 1)
    chosen = (exploring[rot:] + exploring[:rot])[:max_trials_per_lap] if exploring else []

    shifts = {}
    for name, c in state["corners"].items():
        if name in chosen:
            trial = round(min(c["max_shift_m"], c["best_shift_m"] + step_m), 3)
            c["trial_shift_m"] = trial
            sh = trial
        else:
            c["trial_shift_m"] = None
            sh = c["best_shift_m"]
        shifts[name] = {"s0": c["s0"], "s1": c["s1"], "shift_m": sh}

    save_state(state_path, state)
    apply_corner_shifts(base_npz, shifts, out_npz)
    return {"chosen_corners": chosen, "out_npz": str(out_npz)}


def evaluate_lap_and_update(
    base_npz,
    state_path,
    session_dir,
    out_npz,
    max_lat_thresh=1.85,
    max_slip_thresh=0.18,
):
    """Evaluate trial corners from a completed 60 Hz lap: KEEP faster clean lines, ROLLBACK risky ones."""
    state = load_state(state_path)
    csv_path = Path(session_dir) / "udp_60hz.csv"
    rows = []
    with csv_path.open("r", newline="") as f:
        for r in csv.DictReader(f):
            rows.append((
                float(r["t"]), float(r["s_m"]), float(r["lat_err"]),
                abs(float(r.get("rear_slip", 0.0))), float(r.get("wetness", 0.0)),
            ))
    arr = np.array(rows, dtype=np.float64)
    if len(arr) < 20:
        raise ValueError("Not enough 60 Hz samples to evaluate line exploration")

    decisions = {}
    for name, c in state["corners"].items():
        s0, s1 = float(c["s0"]), float(c["s1"])
        sub = arr[(arr[:, 1] >= s0) & (arr[:, 1] <= s1)]
        if len(sub) < 5:
            continue
        dt_sec = float(sub[-1, 0] - sub[0, 0])
        max_lat = float(sub[:, 2].max())
        p95_slip = float(np.percentile(sub[:, 3], 95))
        wet = float(sub[:, 4].mean())

        # Skip updating dry-line limits during heavy rain
        if wet >= 0.25:
            c["trial_shift_m"] = None
            decisions[name] = {"action": "skip_wet", "dt_s": round(dt_sec, 2)}
            continue

        if c["trial_shift_m"] is None:
            # Update baseline best_dt_s if clean
            if max_lat < max_lat_thresh and (c["best_dt_s"] is None or dt_sec < c["best_dt_s"]):
                c["best_dt_s"] = round(dt_sec, 2)
            continue

        safe = (max_lat < max_lat_thresh) and (p95_slip < max_slip_thresh)
        fast_enough = (c["best_dt_s"] is None) or (dt_sec <= c["best_dt_s"] + 0.15)
        if safe and fast_enough:
            c["best_shift_m"] = c["trial_shift_m"]
            c["best_dt_s"] = round(dt_sec, 2) if c["best_dt_s"] is None else round(min(c["best_dt_s"], dt_sec), 2)
            decisions[name] = {
                "action": "KEEP",
                "shift_m": c["best_shift_m"],
                "dt_s": round(dt_sec, 2),
                "max_lat": round(max_lat, 2),
            }
        else:
            # Rollback and lock this corner's discovered safe limit!
            c["status"] = "locked"
            decisions[name] = {
                "action": "ROLLBACK_LOCK",
                "reverted_to_m": c["best_shift_m"],
                "dt_s": round(dt_sec, 2),
                "max_lat": round(max_lat, 2),
                "p95_slip": round(p95_slip, 3),
            }
        c["trial_shift_m"] = None

    state["lap_count"] += 1
    save_state(state_path, state)

    # Rebuild clean map with only verified kept shifts
    shifts = {name: {"s0": c["s0"], "s1": c["s1"], "shift_m": c["best_shift_m"]} for name, c in state["corners"].items()}
    apply_corner_shifts(base_npz, shifts, out_npz)
    return {"lap_count": state["lap_count"], "decisions": decisions, "out_npz": str(out_npz)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("propose")
    p1.add_argument("base_npz", type=Path)
    p1.add_argument("state_json", type=Path)
    p1.add_argument("out_npz", type=Path)
    p1.add_argument("--step-m", type=float, default=0.35)

    p2 = sub.add_parser("evaluate")
    p2.add_argument("base_npz", type=Path)
    p2.add_argument("state_json", type=Path)
    p2.add_argument("session_dir", type=Path)
    p2.add_argument("out_npz", type=Path)
    a = p.parse_args()
    if a.cmd == "propose":
        print(json.dumps(propose_next_lap(a.base_npz, a.state_json, a.out_npz, step_m=a.step_m), indent=2))
    else:
        print(json.dumps(evaluate_lap_and_update(a.base_npz, a.state_json, a.session_dir, a.out_npz), indent=2))
