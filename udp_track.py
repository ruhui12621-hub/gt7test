"""High-precision 1m UDP track model, empirical G-G envelope, and minimum-time speed solver.

Built directly from 60 Hz GT7 UDP (x, z, v) telemetry to replace noisy odometer maps
and quantify exact per-corner time loss vs theoretical physics limits.
"""

import re
from pathlib import Path

import numpy as np

_XZ_RE = re.compile(r"xz=\(([-\d.]+),([-\d.]+)\)")


def load_udp_lap(run_dir):
    """Load (t, x, z, v_kph, g, b, mu) arrays from a --telemetry run directory."""
    rows = []
    p = Path(run_dir) / "data"
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = _XZ_RE.search(line)
        if not m:
            continue
        parts = line.split()
        try:
            t = float(parts[0])
            g, b = int(parts[4]), int(parts[5])
            v = float(parts[6])
            x, z = float(m.group(1)), float(m.group(2))
            mu = 1.0
            for tok in parts[-5:]:
                if tok.startswith("mu="):
                    mu = float(tok[3:])
            rows.append((t, x, z, v, g, b, mu))
        except (ValueError, IndexError):
            continue
    return np.array(rows, dtype=np.float64)


def build_1m_track(xs, zs, vs_kph, step_m=1.0, smooth_win=9):
    """Resample (x, z, v) to uniform 1m arc-length grid and compute curvature kappa(s)."""
    ds = np.hypot(np.diff(xs), np.diff(zs))
    keep = np.concatenate(([True], ds > 0.2))
    xs, zs, vs_kph = xs[keep], zs[keep], vs_kph[keep]
    ds = np.hypot(np.diff(xs), np.diff(zs))
    cum = np.concatenate(([0.0], np.cumsum(ds)))
    s_grid = np.arange(0.0, cum[-1], step_m)
    xg = np.interp(s_grid, cum, xs)
    zg = np.interp(s_grid, cum, zs)
    vg = np.interp(s_grid, cum, vs_kph)

    # Smooth (x, z) lightly with boxcar before curvature to suppress 5Hz quantization.
    k = np.ones(smooth_win) / smooth_win
    xs_s = np.convolve(np.pad(xg, smooth_win // 2, mode="edge"), k, mode="valid")
    zs_s = np.convolve(np.pad(zg, smooth_win // 2, mode="edge"), k, mode="valid")
    dx = np.gradient(xs_s, step_m)
    dz = np.gradient(zs_s, step_m)
    ddx = np.gradient(dx, step_m)
    ddz = np.gradient(dz, step_m)
    denom = np.maximum((dx * dx + dz * dz) ** 1.5, 1e-6)
    kappa = (dx * ddz - dz * ddx) / denom
    return s_grid, xg, zg, kappa, vg


def compute_slope_from_elevation(s_grid, y_grid, smooth_win=25):
    """Compute smooth longitudinal road grade sin(theta) = dy/ds (+ uphill, - downhill)."""
    s_arr = np.asarray(s_grid, dtype=np.float64)
    y_arr = np.asarray(y_grid, dtype=np.float64)
    if len(s_arr) < 3 or len(y_arr) != len(s_arr):
        return np.zeros_like(s_arr, dtype=np.float64)
    win = max(3, int(smooth_win) | 1)
    k = np.ones(win, dtype=np.float64) / win
    y_s = np.convolve(np.pad(y_arr, win // 2, mode="edge"), k, mode="valid")
    ds = float(s_arr[1] - s_arr[0]) if len(s_arr) > 1 else 1.0
    grade = np.gradient(y_s, max(ds, 1e-3))
    return np.clip(grade, -0.18, 0.18)


def solve_min_time_profile(
    s_grid,
    kappa,
    v_top_kph=274.0,
    a_lat_base=13.5,
    aero_lat_k=0.0010,
    a_brk_base=14.5,
    aero_brk_k=0.0011,
    a_acc_0=9.5,
    kappa_scale=1.0,
    mu_map=None,
    slope=None,
    steer_scale_fn=None,
    max_steer_cmd=27500.0,
    wheelbase_m=2.8,
):
    """Classic backward-forward minimum-time speed profile v*(s) in km/h.

    Optionally incorporates:
      - 3D longitudinal road grade `slope(s) = dy/ds` (+ uphill, - downhill) via g * sin(theta)
      - DualSense speed-sensitive steering saturation limit `steer_scale_fn(v_kph)` so the
        planned speed never demands more steering authority than `max_steer_cmd`.
    """
    n = len(s_grid)
    ds = float(s_grid[1] - s_grid[0])
    v_top = v_top_kph / 3.6
    absk = np.abs(kappa) * kappa_scale
    if mu_map is None:
        mm = np.ones(n, dtype=np.float64)
    else:
        mm = np.asarray(mu_map, dtype=np.float64)
    if slope is None:
        sl = np.zeros(n, dtype=np.float64)
    else:
        sl = np.clip(np.asarray(slope, dtype=np.float64), -0.18, 0.18)

    # 1. Steady-state cornering speed limit with aero downforce:
    #    v^2 * |k| <= (a_lat_base + aero_lat_k * v^2) * mm
    denom = np.maximum(absk - aero_lat_k * mm, 1e-6)
    v_lim = np.minimum(v_top, np.sqrt((a_lat_base * mm) / denom))

    # 1b. Optional DualSense steering-saturation speed limit (HIGH-SPEED ONLY, v >= 160 kph):
    #     Low-speed hairpins have full mechanical steering lock; DualSense speed-sensitive
    #     attenuation only restricts high-speed curves (e.g. Porsche Curves / 9050m kink).
    if steer_scale_fn is not None and max_steer_cmd > 0:
        v_sat_min_ms = 160.0 / 3.6
        delta_req = np.arctan(wheelbase_m * absk)
        curved = np.nonzero((delta_req > 1e-4) & (v_lim > v_sat_min_ms))[0]
        if len(curved) > 0:
            v_lo = np.full(len(curved), v_sat_min_ms, dtype=np.float64)
            v_hi = v_lim[curved].copy()
            d_c = delta_req[curved]
            scale_hi = np.array([float(steer_scale_fn(v * 3.6)) for v in v_hi], dtype=np.float64)
            need = (d_c * scale_hi) > max_steer_cmd
            if np.any(need):
                idx_need = curved[need]
                lo = v_lo[need]
                hi = v_hi[need]
                dn = d_c[need]
                for _ in range(8):
                    mid = 0.5 * (lo + hi)
                    sc_mid = np.array([float(steer_scale_fn(v * 3.6)) for v in mid], dtype=np.float64)
                    over = (dn * sc_mid) > max_steer_cmd
                    hi = np.where(over, mid, hi)
                    lo = np.where(over, lo, mid)
                v_lim[idx_need] = np.minimum(v_lim[idx_need], lo)

    # 2. Backward braking pass (gravity helps uphill braking, hurts downhill braking)
    v_b = v_lim.copy()
    for i in range(n - 2, -1, -1):
        vn = v_b[i + 1]
        a_brk = max(2.0, (a_brk_base + aero_brk_k * vn * vn) * mm[i] + 9.81 * sl[i])
        v_b[i] = min(v_b[i], np.sqrt(vn * vn + 2.0 * a_brk * ds))

    # 3. Forward acceleration pass (power-limited drag curve + gravity grade)
    v_f = v_b.copy()
    for i in range(n - 1):
        vc = v_f[i]
        a_acc = max(0.25, a_acc_0 * max(0.0, 1.0 - (vc / v_top) ** 1.8) - 9.81 * sl[i])
        v_f[i + 1] = min(v_f[i + 1], np.sqrt(vc * vc + 2.0 * a_acc * ds))

    lap_time_s = float(np.sum(ds / np.maximum(v_f, 1.0)))
    return v_f * 3.6, lap_time_s


def analyze_lap(run_dir):
    arr = load_udp_lap(run_dir)
    s, x, z, kappa, v_act = build_1m_track(arr[:, 1], arr[:, 2], arr[:, 3])
    t_act = float(np.sum(1.0 / np.maximum(v_act / 3.6, 1.0)))
    v_opt_cur, t_opt_cur = solve_min_time_profile(s, kappa, v_top_kph=274.0, kappa_scale=1.0)
    v_opt_line, t_opt_line = solve_min_time_profile(s, kappa, v_top_kph=274.0, kappa_scale=0.78)
    v_opt_alien, t_opt_alien = solve_min_time_profile(s, kappa, v_top_kph=320.0, kappa_scale=0.78)

    print(f"Track length: {s[-1]:.1f} m ({len(s)} pts)")
    print(f"Actual lap (integrated):                 {t_act:6.1f}s ({int(t_act//60)}'{t_act%60:05.2f})")
    print(f"Physics opt (current line, 274 kph):     {t_opt_cur:6.1f}s ({int(t_opt_cur//60)}'{t_opt_cur%60:05.2f})  delta={t_opt_cur-t_act:+.1f}s")
    print(f"Physics opt (min-curv line, 274 kph):    {t_opt_line:6.1f}s ({int(t_opt_line//60)}'{t_opt_line%60:05.2f})  delta={t_opt_line-t_act:+.1f}s")
    print(f"Physics opt (min-curv + low-drag 320):   {t_opt_alien:6.1f}s ({int(t_opt_alien//60)}'{t_opt_alien%60:05.2f})  delta={t_opt_alien-t_act:+.1f}s")

    # Top 8 time-loss 500m sectors vs current-line physics opt
    print("\nTop time-loss sectors (vs current-line physics opt):")
    losses = []
    for p0 in range(0, int(s[-1]) - 400, 500):
        m = (s >= p0) & (s < p0 + 500)
        dt_a = float(np.sum(1.0 / np.maximum(v_act[m] / 3.6, 1.0)))
        dt_o = float(np.sum(1.0 / np.maximum(v_opt_cur[m] / 3.6, 1.0)))
        losses.append((dt_a - dt_o, p0, p0 + 500, float(v_act[m].mean()), float(v_opt_cur[m].mean())))
    losses.sort(reverse=True)
    for dl, p0, p1, va, vo in losses[:8]:
        print(f"  {p0:5d}-{p1:5d}m: loss={dl:+5.2f}s  actual_avg={va:5.1f}  opt_avg={vo:5.1f} kph")


if __name__ == "__main__":
    analyze_lap(r"C:\Users\admin\Documents\Codex\2026-12-21\https-github-com-ruhui12621-hub-gt7test\work\S69_L2")
