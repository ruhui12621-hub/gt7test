"""Calibrated offline closed-loop vehicle simulator for GT7 Le Mans (R92CP '92).

Simulates UDPTrackDriver in closed loop against a G-G traction-circle bicycle model
with Chiaki/GT7 actuation latency, enabling 100% offline self-iteration (20-50 laps
in seconds on CPU) so PS5 runs are used strictly for sim-to-real validation.
"""

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from udp_track import load_udp_lap


# Empirically measured GT7 DualSense speed-sensitive steering scale from 3,838
# real PS5 UDP samples across S69_L2, S74, S76, S77, S78, S79 (50-265 km/h).
_STEER_V_KNOTS = np.array([0.0, 62.5, 87.5, 112.5, 137.5, 162.5, 187.5, 212.5, 237.5, 262.5])
_STEER_S_KNOTS = np.array(
    [220000.0, 310275.0, 421270.0, 677550.0, 1040856.0, 1281607.0, 1810754.0, 1996322.0, 2497315.0, 2586416.0]
)


def gt7_steer_scale(v_kph):
    """Return GT7 DualSense effective steering scale at speed v_kph."""
    return float(np.interp(v_kph, _STEER_V_KNOTS, _STEER_S_KNOTS))


# Empirically measured R92CP '92 (487 PS, 750/2000 aero) full-throttle accel (m/s^2)
# from S80_sim2real_v2 (1,078 clean full-throttle UDP samples).
_ACC_V_KNOTS = np.array([0.0, 75.0, 105.0, 135.0, 165.0, 195.0, 225.0, 255.0, 273.0])
_ACC_A_KNOTS = np.array([5.0, 4.84, 4.75, 4.44, 3.56, 2.37, 1.48, 0.45, 0.0])

# Empirically measured Ferrari 330 P4 '67 (571 PS, 792 kg, 50/75 low-drag aero)
# from P4_L1_calib (703 clean full-throttle UDP samples).
_P4_ACC_V_KNOTS = np.array([0.0, 75.0, 105.0, 135.0, 165.0, 195.0, 225.0, 255.0, 290.0, 325.0])
_P4_ACC_A_KNOTS = np.array([6.2, 5.91, 5.91, 5.91, 5.91, 3.97, 3.23, 1.61, 0.85, 0.0])

# Strict GT7 Le Mans curb / white-line track-limit zones identified from S74 & S80 penalties.
STRICT_CURB_ZONES = (
    (400, 1500),    # Dunlop Curve, Chicane, Esses & Tertre Rouge
    (4300, 4850),   # Mulsanne Chicane 1
    (6100, 6650),   # Mulsanne Chicane 2
    (8750, 9300),   # Narrow Mulsanne-to-Indianapolis kink
    (9300, 10350),  # Indianapolis & Arnage
    (11400, 12550), # Porsche Curves
    (12800, 13526), # Ford Chicanes 1 & 2
)


def gt7_accel(v_kph, profile="r92cp"):
    """Return empirical full-throttle acceleration (m/s^2) at speed v_kph."""
    if profile == "330p4":
        return float(np.interp(max(float(v_kph), 0.0), _P4_ACC_V_KNOTS, _P4_ACC_A_KNOTS))
    return float(np.interp(max(float(v_kph), 0.0), _ACC_V_KNOTS, _ACC_A_KNOTS))


def build_curb_limit_map(n, strict_m=1.25, open_m=3.5):
    """Build per-meter track-limit half-width (m from proven zero-penalty reference line)."""
    lim = np.full(n, float(open_m), dtype=np.float64)
    for s0, s1 in STRICT_CURB_ZONES:
        lim[max(0, s0) : min(n, s1)] = float(strict_m)
    return lim


@dataclass
class VehicleParams:
    wheelbase_m: float = 2.8
    v_top_kph: float = 273.0
    use_gt7_accel_curve: bool = True
    accel_profile: str = "r92cp"
    a_acc_0: float = 5.0
    a_brk_base: float = 11.4
    aero_brk_k: float = 0.0011
    a_lat_base: float = 13.2
    aero_lat_k: float = 0.0010
    use_gt7_steer_curve: bool = True
    steer_scale_const: float = 310000.0
    latency_s: float = 0.18
    corridor_half_w_m: float = 3.8
    strict_curb_m: float = 1.25
    steer_v_knots: tuple = ()
    steer_s_knots: tuple = ()
    acc_v_knots: tuple = ()
    acc_a_knots: tuple = ()

    @classmethod
    def from_profile(cls, profile_path):
        """Construct generalized VehicleParams from any vehicle_id.py JSON profile."""
        import json
        prof = json.loads(Path(profile_path).read_text(encoding="utf-8"))
        return cls(
            v_top_kph=float(prof.get("v_top_kph", 273.0)),
            a_brk_base=11.4 * float(prof.get("brake_scale", 1.0)),
            a_lat_base=13.8 * float(prof.get("grip_scale", 0.96)),
            latency_s=float(prof.get("latency_s", 0.16)),
            steer_v_knots=tuple(prof.get("steer_v_knots", ())),
            steer_s_knots=tuple(prof.get("steer_s_knots", ())),
            acc_v_knots=tuple(prof.get("acc_v_knots", ())),
            acc_a_knots=tuple(prof.get("acc_a_knots", ())),
        )


def fit_longitudinal_params(run_dirs):
    """Estimate empirical v_top_kph, a_acc_0, and a_brk_base from real PS5 UDP logs."""
    v_tops, accs, brks = [], [], []
    for rd in run_dirs:
        p = Path(rd)
        if not (p / "data").exists():
            continue
        arr = load_udp_lap(p)
        if len(arr) < 20:
            continue
        t, v_kph, g, b = arr[:, 0], arr[:, 3], arr[:, 4], arr[:, 5]
        dt = np.diff(t)
        dv = np.diff(v_kph) / 3.6
        valid = (dt > 0.05) & (dt < 0.6)
        a = np.where(valid, dv / np.maximum(dt, 1e-3), 0.0)
        v_tops.append(float(np.percentile(v_kph, 99.5)))
        # Full-throttle mid-speed acceleration (80-160 kph)
        m_acc = valid & (g[:-1] >= 250) & (b[:-1] == 0) & (v_kph[:-1] >= 80) & (v_kph[:-1] <= 160)
        if np.any(m_acc):
            # Undo drag factor (1 - (v/v_top)^1.8)
            v_mid = v_kph[:-1][m_acc] / 274.0
            a_est = a[m_acc] / np.maximum(1.0 - v_mid ** 1.8, 0.25)
            accs.append(float(np.median(a_est)))
        # Heavy braking (brake >= 200, v >= 90 kph)
        m_brk = valid & (b[:-1] >= 200) & (v_kph[:-1] >= 90)
        if np.any(m_brk):
            v_ms = v_kph[:-1][m_brk] / 3.6
            a_brk_est = -a[m_brk] - 0.0011 * v_ms * v_ms
            brks.append(float(np.median(a_brk_est)))

    return VehicleParams(
        v_top_kph=float(np.clip(np.median(v_tops), 260.0, 290.0)) if v_tops else 274.0,
        a_acc_0=float(np.clip(np.median(accs), 6.5, 11.5)) if accs else 9.5,
        a_brk_base=float(np.clip(np.median(brks), 10.0, 15.0)) if brks else 12.6,
    )


def simulate_lap(
    driver,
    ref_track_npz,
    params=None,
    dt=0.05,
    start_idx=0,
    start_v_kph=150.0,
    max_time_s=360.0,
    start_lat_offset_m=0.0,
    mu_override=None,
    bias_fn=None,
    s_target_m=None,
):
    """Run UDPTrackDriver / MPCTrackDriver in closed loop in offline physics (full lap or scenario)."""
    if params is None:
        params = VehicleParams()
    ref = np.load(ref_track_npz)
    rx_ref, rz_ref = ref["x"], ref["z"]
    n_ref = len(rx_ref)

    # Initial state on reference track (with optional lateral offset for pit-exit scenarios)
    dx0 = float(rx_ref[(start_idx + 3) % n_ref] - rx_ref[start_idx])
    dz0 = float(rz_ref[(start_idx + 3) % n_ref] - rz_ref[start_idx])
    dn0 = max(float(np.hypot(dx0, dz0)), 1e-6)
    tfx0, tfz0 = dx0 / dn0, dz0 / dn0
    trx0, trz0 = -tfz0, tfx0  # right normal
    x = float(rx_ref[start_idx]) + float(start_lat_offset_m) * trx0
    z = float(rz_ref[start_idx]) + float(start_lat_offset_m) * trz0
    psi = float(np.arctan2(dx0, dz0))  # heading: fx=sin(psi), fz=cos(psi)
    v = float(start_v_kph) / 3.6

    # Reset driver index
    driver.idx = None
    delay_steps = max(1, int(round(params.latency_s / dt)))
    cmd_q = deque([(0, 0, 0)] * delay_steps, maxlen=delay_steps)

    v_top = params.v_top_kph / 3.6
    t = 0.0
    s_prog = 0.0
    prev_i = start_idx
    ref_idx = start_idx

    xs, zs, vs, ss, errs_opt, errs_ref = [], [], [], [], [], []
    curb_lim = build_curb_limit_map(n_ref, strict_m=params.strict_curb_m, open_m=params.corridor_half_w_m)
    off_track_steps = 0
    curb_violation_steps = 0
    curb_penalty_events = 0
    in_curb_violation = False
    completed = False
    last_brk = 0
    tank_slapper_flips = 0
    last_st_sign = 0
    last_st_t = -10.0
    eff_mu = 1.0 if mu_override is None else float(mu_override)
    target_prog = float(s_target_m) if s_target_m is not None else float(n_ref - 20)

    while t < max_time_s:
        fx, fz = float(np.sin(psi)), float(np.cos(psi))
        vx, vz = v * fx, v * fz
        lat_bias = float(bias_fn(float(ref_idx), v * 3.6, last_brk)) if bias_fn is not None else 0.0
        # Mirror async_runner heavy-braking bias clamp
        if last_brk >= 150:
            lat_bias = float(np.clip(lat_bias, -1.1, 1.1))
        step_kw = {"lat_bias_m": lat_bias}
        if mu_override is not None:
            step_kw["mu"] = eff_mu
        steer_cmd, gas_cmd, brk_cmd, info = driver.step(x, z, vx, vz, v * 3.6, **step_kw)
        last_brk = int(brk_cmd)
        if abs(steer_cmd) >= 24000:
            sg = 1 if steer_cmd > 0 else -1
            if last_st_sign != 0 and sg != last_st_sign and (t - last_st_t) <= 1.0:
                tank_slapper_flips += 1
            last_st_sign = sg
            last_st_t = t

        # Apply actuation latency queue
        steer_act, gas_act, brk_act = cmd_q[0]
        cmd_q.append((steer_cmd, gas_cmd, brk_cmd))

        # Steering angle & yaw-rate with per-car or default GT7 nonlinear steering + G-G saturation
        if params.steer_v_knots and params.steer_s_knots:
            eff_scale = float(np.interp(v * 3.6, params.steer_v_knots, params.steer_s_knots))
        else:
            eff_scale = (
                gt7_steer_scale(v * 3.6) if params.use_gt7_steer_curve else params.steer_scale_const
            )
        delta = float(steer_act) / eff_scale
        # Positive steer turns right in (x, z) where rx=-fz, rz=fx
        # For fx=sin(psi), fz=cos(psi), right vector is (-cos(psi), sin(psi)) -> d(psi)/dt < 0
        yaw_des = -(v / params.wheelbase_m) * float(np.tan(np.clip(delta, -0.55, 0.55)))
        a_lat_max = (params.a_lat_base + params.aero_lat_k * v * v) * eff_mu
        # Steering saturation understeer realism: pinning full lock reduces effective front grip
        if abs(steer_act) >= 30500:
            a_lat_max *= 0.90
        max_yaw = a_lat_max / max(v, 2.0)
        understeer = abs(yaw_des) > max_yaw
        yaw_rate = float(np.clip(yaw_des, -max_yaw, max_yaw))

        # Longitudinal dynamics with traction-circle coupling
        lat_usage = min(1.0, abs(yaw_rate * v) / max(a_lat_max, 1e-3))
        long_avail = float(np.sqrt(max(0.15, 1.0 - 0.65 * lat_usage * lat_usage)))

        if brk_act > 0:
            a_brk = (params.a_brk_base + params.aero_brk_k * v * v) * eff_mu * (brk_act / 255.0) * long_avail
            a_long = -a_brk
        elif gas_act > 0:
            if params.acc_v_knots and params.acc_a_knots:
                a_acc = float(np.interp(v * 3.6, params.acc_v_knots, params.acc_a_knots))
            else:
                a_acc = (
                    gt7_accel(v * 3.6, profile=params.accel_profile)
                    if params.use_gt7_accel_curve
                    else max(0.25, params.a_acc_0 * max(0.0, 1.0 - (v / v_top) ** 1.8))
                )
            a_long = a_acc * (gas_act / 255.0) * long_avail
        else:
            a_long = -0.4 - 0.0004 * v * v

        if understeer:
            a_long -= 1.2  # tire scrub

        # Integrate state
        psi += yaw_rate * dt
        v = float(np.clip(v + a_long * dt, 1.0, v_top))
        x += v * float(np.sin(psi)) * dt
        z += v * float(np.cos(psi)) * dt
        t += dt

        # Measure distance to proven asphalt centerline (local window)
        offs = np.arange(-25, 86)
        cand = (ref_idx + offs) % n_ref
        d_ref = np.hypot(rx_ref[cand] - x, rz_ref[cand] - z)
        best_k = int(np.argmin(d_ref))
        ref_idx = int(cand[best_k])
        e_ref = float(d_ref[best_k])
        if e_ref > params.corridor_half_w_m:
            off_track_steps += 1
        if e_ref > curb_lim[ref_idx]:
            curb_violation_steps += 1
            if not in_curb_violation:
                curb_penalty_events += 1
                in_curb_violation = True
        else:
            in_curb_violation = False

        # Track progress
        ds_step = (ref_idx - prev_i) % n_ref
        if ds_step < 500:
            s_prog += ds_step
        prev_i = ref_idx

        xs.append(x)
        zs.append(z)
        vs.append(v * 3.6)
        ss.append(float(ref_idx))
        errs_opt.append(info["dist_err"])
        errs_ref.append(e_ref)

        if s_prog >= target_prog:
            completed = True
            break

    return {
        "completed": completed,
        "lap_time_s": float(t),
        "s_prog": float(s_prog),
        "v_mean": float(np.mean(vs)),
        "v_min": float(np.min(vs)),
        "v_max": float(np.max(vs)),
        "med_err_opt": float(np.median(errs_opt)),
        "max_err_opt": float(np.max(errs_opt)),
        "med_err_ref": float(np.median(errs_ref)),
        "max_err_ref": float(np.max(errs_ref)),
        "off_track_steps": int(off_track_steps),
        "curb_violation_steps": int(curb_violation_steps),
        "curb_penalty_events": int(curb_penalty_events),
        "tank_slapper_flips": int(tank_slapper_flips),
        "xs": np.array(xs, dtype=np.float64),
        "zs": np.array(zs, dtype=np.float64),
        "vs": np.array(vs, dtype=np.float64),
        "ss": np.array(ss, dtype=np.float64),
        "errs_ref": np.array(errs_ref, dtype=np.float64),
    }


if __name__ == "__main__":
    from udp_driver import UDPTrackDriver

    base = Path(
        r"C:\Users\admin\Documents\Codex\2026-12-21\https-github-com-ruhui12621-hub-gt7test\work"
    )
    params = fit_longitudinal_params(
        [base / "S74_min_curv_val", base / "S76_ilc_v2", base / "S77_ilc_v3"]
    )
    print("Fitted VehicleParams:", params)
    drv = UDPTrackDriver.from_npz(base / "repo" / "track_udp_opt.npz")
    res = simulate_lap(drv, base / "repo" / "track_udp.npz", params=params)
    m, s = divmod(res["lap_time_s"], 60.0)
    print(
        f"OFFLINE_SIM completed={res['completed']} lap={int(m)}'{s:05.2f} ({res['lap_time_s']:.2f}s) | "
        f"v_mean={res['v_mean']:.1f} v_min={res['v_min']:.1f} | "
        f"err_opt(med/max)={res['med_err_opt']:.2f}/{res['max_err_opt']:.2f}m | "
        f"err_ref(med/max)={res['med_err_ref']:.2f}/{res['max_err_ref']:.2f}m | "
        f"off_track_steps={res['off_track_steps']}"
    )
