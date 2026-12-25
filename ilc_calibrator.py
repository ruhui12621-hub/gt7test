"""Iterative Learning Control (ILC) per-meter grip/brake calibrator for UDPTrackDriver.

Reads a completed --udp-driver telemetry lap, measures per-50m lateral tracking error,
and updates a smooth per-meter empirical grip scale array mu_map(s) in track_udp_opt.npz:
  - Where tracking is clean (p90 |e_ct| < 1.3m): nudge mu_map UP (+0.04) to push faster.
  - Where overshoot/drift occurred (p90 |e_ct| > 3.2m): nudge mu_map DOWN (-0.06)
    including the 100m upstream braking zone so braking starts earlier next lap.
"""

from pathlib import Path

import numpy as np

from udp_track import load_udp_lap, solve_min_time_profile


def _gaussian_smooth_circular(arr, sigma_m=45.0):
    half = int(round(3.0 * sigma_m))
    t = np.arange(-half, half + 1, dtype=np.float64)
    kern = np.exp(-0.5 * (t / sigma_m) ** 2)
    kern /= kern.sum()
    padded = np.concatenate([arr[-half:], arr, arr[:half]])
    return np.convolve(padded, kern, mode="valid")


def update_mu_map_from_trace(
    s,
    tx,
    tz,
    xs,
    zs,
    mu_map=None,
    bin_m=50.0,
    clean_err_m=1.3,
    wide_err_m=3.2,
    step_up=0.04,
    step_down=0.06,
    mu_min=0.65,
    mu_max=1.18,
    upstream_m=100,
):
    """Update per-meter mu_map(s) from a recorded (xs, zs) trajectory."""
    n = len(s)
    mm = np.ones(n, dtype=np.float64) if mu_map is None else np.array(mu_map, dtype=np.float64)

    # Project each telemetry point to nearest track index
    errs = np.empty(len(xs), dtype=np.float64)
    idxs = np.empty(len(xs), dtype=np.int64)
    for k in range(len(xs)):
        d = np.hypot(tx - xs[k], tz - zs[k])
        j = int(np.argmin(d))
        idxs[k] = j
        errs[k] = float(d[j])

    delta = np.zeros(n, dtype=np.float64)
    n_up = 0
    n_down = 0
    step = int(max(1, round(bin_m)))
    for i0 in range(0, n, step):
        i1 = min(n, i0 + step)
        mask = (idxs >= i0) & (idxs < i1)
        if not np.any(mask):
            continue
        e90 = float(np.percentile(errs[mask], 90))
        if e90 > wide_err_m:
            # Pull down both the corner and its upstream braking zone
            u0 = max(0, i0 - upstream_m)
            delta[u0:i1] = np.minimum(delta[u0:i1], -step_down)
            n_down += 1
        elif e90 < clean_err_m:
            delta[i0:i1] = np.where(delta[i0:i1] < 0, delta[i0:i1], step_up)
            n_up += 1

    mm_new = np.clip(mm + delta, mu_min, mu_max)
    mm_smooth = np.clip(_gaussian_smooth_circular(mm_new, sigma_m=45.0), mu_min, mu_max)
    stats = {
        "n_up": n_up,
        "n_down": n_down,
        "med_err": float(np.median(errs)),
        "max_err": float(np.max(errs)),
        "mu_min": float(mm_smooth.min()),
        "mu_mean": float(mm_smooth.mean()),
        "mu_max": float(mm_smooth.max()),
    }
    return mm_smooth, stats


def calibrate_track_npz(run_dir, track_npz, out_npz=None):
    """Run one ILC calibration step from run_dir onto track_npz."""
    track_npz = Path(track_npz)
    out_npz = track_npz if out_npz is None else Path(out_npz)
    d = np.load(track_npz)
    s, tx, tz, kappa = d["s"], d["x"], d["z"], d["kappa"]
    old_mm = d["mu_map"] if "mu_map" in d.files else np.ones(len(s), dtype=np.float64)

    arr = load_udp_lap(run_dir)
    new_mm, stats = update_mu_map_from_trace(s, tx, tz, arr[:, 1], arr[:, 2], mu_map=old_mm)

    _, t_before = solve_min_time_profile(
        s, kappa, v_top_kph=274.0, a_lat_base=13.8 * 0.94, a_brk_base=13.8 * 0.94, mu_map=old_mm
    )
    _, t_after = solve_min_time_profile(
        s, kappa, v_top_kph=274.0, a_lat_base=13.8 * 0.94, a_brk_base=13.8 * 0.94, mu_map=new_mm
    )

    payload = {k: d[k] for k in d.files}
    payload["mu_map"] = new_mm
    np.savez(out_npz, **payload)
    print(
        f"ILC_CALIB {Path(run_dir).name}: med_err={stats['med_err']:.2f}m max_err={stats['max_err']:.2f}m | "
        f"bins up={stats['n_up']} down={stats['n_down']} | "
        f"mu_map=[{stats['mu_min']:.3f}, {stats['mu_mean']:.3f}, {stats['mu_max']:.3f}] | "
        f"pred_lap: {t_before:.2f}s -> {t_after:.2f}s ({t_after - t_before:+.2f}s)"
    )
    return new_mm, stats


if __name__ == "__main__":
    import sys

    base = Path(
        r"C:\Users\admin\Documents\Codex\2026-12-21\https-github-com-ruhui12621-hub-gt7test\work"
    )
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else base / "S74_min_curv_val"
    npz = Path(sys.argv[2]) if len(sys.argv) > 2 else base / "repo" / "track_udp_opt.npz"
    calibrate_track_npz(run, npz)
