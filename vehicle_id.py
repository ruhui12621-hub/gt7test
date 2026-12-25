"""1-Lap Online Vehicle System Identification for any GT7 car.

Automatically extracts per-car physical parameters from a single recorded lap
(`udp_60hz.csv` from async_runner.py or legacy `data` log from run_traffic.py):
  1. Full-speed-range steering gain curve K_steer(v) across 50-350 km/h
  2. Top speed v_top_kph
  3. Braking deceleration multiplier brake_scale
  4. Cornering grip scale grip_scale
  5. Nominal FM1 fuel consumption per lap (fuel_per_lap_fm1)

Saves a reusable JSON profile (`profiles/car_<id>.json`) so switching cars requires
zero manual parameter tuning.
"""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from udp_driver import _STEER_S_KNOTS, _STEER_V_KNOTS, gt7_steer_scale


def load_session_telemetry(session_dir):
    """Load telemetry arrays from either `udp_60hz.csv` or legacy `data` log."""
    root = Path(session_dir)
    csv_path = root / "udp_60hz.csv"
    if csv_path.exists():
        rows = []
        car_id = 0
        with csv_path.open("r", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                car_id = int(float(r.get("car_id", 0) or 0))
                rows.append((
                    float(r["t"]), float(r["x"]), float(r["z"]),
                    float(r["speed_kph"]), float(r["steer"]),
                    float(r["gas"]), float(r["brake"]), float(r["fuel_pct"]),
                    float(r.get("s_m", 0.0)), float(r.get("lat_err", 0.0)),
                    max(abs(float(r.get("front_slip", 0.0))), abs(float(r.get("rear_slip", 0.0)))),
                    float(r.get("yaw_rate", 0.0)),
                ))
        return np.array(rows, dtype=np.float64), car_id

    data_path = root / "data"
    if not data_path.exists():
        raise FileNotFoundError(f"No udp_60hz.csv or data found in {root}")
    rows = []
    for ln in data_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m_xz = re.search(r"xz=\(([-\d.]+),([-\d.]+)\)", ln)
        if not m_xz:
            continue
        m_f = re.search(r"fuel=([\d.]+)", ln)
        p = ln.split()
        rows.append((
            float(p[0]), float(m_xz.group(1)), float(m_xz.group(2)),
            float(p[6]), float(p[3]), float(p[4]), float(p[5]),
            float(m_f.group(1)) if m_f else 0.0, 0.0, 0.0, 0.0, 0.0,
        ))
    return np.array(rows, dtype=np.float64), 0


def identify_vehicle(session_dir, out_json=None, track_len_m=13525.0):
    """Identify per-car steering curve, braking, grip, top speed, and fuel burn from 1 lap."""
    arr, car_id = load_session_telemetry(session_dir)
    if len(arr) < 30:
        raise ValueError("Not enough telemetry samples for vehicle identification")

    t, x, z, v_kph, steer, gas, brk, fuel = (
        arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5], arr[:, 6], arr[:, 7]
    )

    # 1. Top speed
    v_top = round(float(np.percentile(v_kph, 99.8)) + 3.0, 1)

    # 2. Braking deceleration (m/s^2) under heavy braking (brk >= 210)
    decs = []
    for i in range(1, len(arr)):
        dt = t[i] - t[i - 1]
        if 0.01 <= dt <= 0.30 and brk[i - 1] >= 210 and brk[i] >= 210 and v_kph[i - 1] > 75.0:
            a = (v_kph[i - 1] - v_kph[i]) / 3.6 / dt
            if 3.0 < a < 18.0:
                decs.append(a)
    if len(decs) >= 5:
        a_brk_med = float(np.median(decs))
        brake_scale = round(float(np.clip(a_brk_med / 10.5, 0.68, 1.12)), 3)
    else:
        a_brk_med = 9.5
        brake_scale = 0.85

    # 3. Empirical full-speed steering gain curve K_steer(v) across 50-350 km/h
    dx = np.gradient(x)
    dz = np.gradient(z)
    ds = np.hypot(dx, dz)
    yaw = np.unwrap(np.arctan2(dx, dz))
    dyaw = np.gradient(yaw)
    kappa = np.where(ds > 0.3, dyaw / np.maximum(ds, 1e-6), 0.0)

    valid = (np.abs(steer) > 2000) & (np.abs(steer) < 30500) & (np.abs(kappa) > 0.001) & (v_kph > 50)
    sign = -1.0
    if valid.sum() >= 10:
        c = np.corrcoef(steer[valid], kappa[valid])[0, 1]
        if np.isfinite(c):
            sign = 1.0 if c > 0 else -1.0
    delta = np.arctan(2.8 * sign * kappa)

    # Global fallback multiplier from all valid samples
    ratios = []
    for idx in np.where(valid & (steer * delta > 0) & (np.abs(delta) > 0.003))[0]:
        s_meas = steer[idx] / delta[idx]
        s_ref = gt7_steer_scale(v_kph[idx])
        if 0.5 < s_meas / s_ref < 3.0:
            ratios.append(s_meas / s_ref)
    global_mult = float(np.median(ratios)) if len(ratios) >= 8 else 1.0

    knots_v = [0.0, 62.5, 87.5, 112.5, 137.5, 162.5, 187.5, 212.5, 237.5, 262.5, 290.0, 320.0]
    knots_s = []
    for kv in knots_v:
        if kv == 0.0:
            knots_s.append(round(220000.0 * global_mult, 1))
            continue
        m = valid & (v_kph >= kv - 14.0) & (v_kph < kv + 14.0) & (steer * delta > 0) & (np.abs(delta) > 0.003)
        ref = gt7_steer_scale(min(kv, 262.5)) * (1.0 + max(0.0, kv - 262.5) * 0.006)
        if m.sum() >= 5:
            med = float(np.median(steer[m] / delta[m]))
            # Blend 70% empirical + 30% scaled prior for smoothness
            val = 0.70 * med + 0.30 * (ref * global_mult)
        else:
            val = ref * global_mult
        # Enforce non-decreasing curve
        if knots_s and val < knots_s[-1]:
            val = knots_s[-1] * 1.02
        knots_s.append(round(float(val), 1))

    # 4. Fuel consumption per lap
    total_dist = float(ds.sum())
    fuel_valid = fuel[fuel > 0.5]
    if len(fuel_valid) >= 10 and total_dist > 3000.0 and fuel_valid[0] > fuel_valid[-1] + 2.0:
        fpl = (float(fuel_valid[0]) - float(fuel_valid[-1])) / (total_dist / track_len_m)
        fpl = round(float(np.clip(fpl, 10.0, 55.0)), 2)
    else:
        fpl = 25.0

    # 5. Cornering lateral G -> grip_scale estimate
    a_lat = (v_kph / 3.6) ** 2 * np.abs(kappa)
    a_lat_clean = a_lat[(v_kph > 70) & (a_lat > 5.0) & (a_lat < 25.0)]
    if len(a_lat_clean) >= 20:
        p95_lat = float(np.percentile(a_lat_clean, 95))
        grip_scale = round(float(np.clip(p95_lat / 13.8, 0.85, 1.05)), 3)
    else:
        grip_scale = 0.96

    # 6. Empirical full-throttle acceleration curve a_acc(v) for generalized offline digital twin
    accs = []
    for i in range(1, len(arr)):
        dt_i = t[i] - t[i - 1]
        if 0.01 <= dt_i <= 0.30 and gas[i - 1] >= 250 and gas[i] >= 250 and brk[i] == 0 and abs(steer[i]) < 9000:
            a_i = (v_kph[i] - v_kph[i - 1]) / 3.6 / dt_i
            if 0.05 < a_i < 14.0:
                accs.append((0.5 * (v_kph[i - 1] + v_kph[i]), a_i))
    acc_v_knots = [0.0, 75.0, 105.0, 135.0, 165.0, 195.0, 225.0, 255.0, 285.0, max(300.0, v_top)]
    acc_a_knots = []
    if len(accs) >= 20:
        acc_arr = np.array(accs)
        for kv in acc_v_knots:
            if kv >= v_top - 1.0:
                acc_a_knots.append(0.0)
                continue
            m = (acc_arr[:, 0] >= kv - 18.0) & (acc_arr[:, 0] < kv + 18.0)
            if m.sum() >= 4:
                val = float(np.percentile(acc_arr[m, 1], 75))
            else:
                val = acc_a_knots[-1] * 0.82 if acc_a_knots else 6.0
            acc_a_knots.append(round(float(np.clip(val, 0.2, 11.0)), 2))
    else:
        acc_a_knots = [6.5, 6.2, 5.8, 5.2, 4.5, 3.6, 2.7, 1.8, 1.0, 0.0]

    # 7. End-to-end actuation latency auto-calibration via steer(t) vs yaw_rate(t + lag)
    latency_s = 0.16
    yaw_rate = arr[:, 11] if arr.shape[1] > 11 else np.zeros(len(arr))
    dt_med = float(np.median(np.diff(t))) if len(t) > 10 else 0.2
    if dt_med < 0.05 and np.std(yaw_rate) > 0.05 and np.std(steer) > 1000:
        best_corr, best_lag = -1.0, 0.16
        s_norm = (steer - steer.mean()) / (steer.std() + 1e-6)
        y_norm = (yaw_rate - yaw_rate.mean()) / (yaw_rate.std() + 1e-6)
        for lag_steps in range(max(2, int(0.06 / dt_med)), min(len(arr) // 4, int(0.28 / dt_med)) + 1):
            c = abs(float(np.mean(s_norm[:-lag_steps] * y_norm[lag_steps:])))
            if c > best_corr:
                best_corr = c
                best_lag = lag_steps * dt_med
        if best_corr > 0.25:
            latency_s = round(float(np.clip(best_lag, 0.09, 0.26)), 3)

    profile = {
        "car_id": int(car_id),
        "v_top_kph": v_top,
        "brake_scale": brake_scale,
        "brake_decel_med_ms2": round(a_brk_med, 2),
        "grip_scale": grip_scale,
        "latency_s": latency_s,
        "steer_global_mult": round(global_mult, 3),
        "steer_v_knots": knots_v,
        "steer_s_knots": knots_s,
        "acc_v_knots": acc_v_knots,
        "acc_a_knots": acc_a_knots,
        "fuel_per_lap_fm1": fpl,
        "samples": int(len(arr)),
        "distance_m": round(total_dist, 1),
    }

    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    p.add_argument("-o", "--out", type=Path, default=None)
    a = p.parse_args()
    prof = identify_vehicle(a.session, out_json=a.out)
    print(json.dumps(prof, indent=2))
