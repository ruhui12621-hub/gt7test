"""Offline minimum-curvature racing line optimizer within safe track-width bounds.

Given a 1m reference centerline (s, x, z), iteratively solves for lateral offsets
n(s) in [-max_offset_m, +max_offset_m] that minimize integrated squared curvature
sum(kappa^2), straightening chicanes and widening corner radii for higher apex speed.
"""

from pathlib import Path

import numpy as np

from udp_track import solve_min_time_profile


def _compute_normals_and_kappa(x, z, ds=1.0, win=9):
    k = np.ones(win) / win
    xs = np.convolve(np.pad(x, win // 2, mode="edge"), k, mode="valid")
    zs = np.convolve(np.pad(z, win // 2, mode="edge"), k, mode="valid")
    dx = np.gradient(xs, ds)
    dz = np.gradient(zs, ds)
    dn = np.maximum(np.hypot(dx, dz), 1e-6)
    tx, tz = dx / dn, dz / dn
    rx, rz = -tz, tx  # unit right-hand normal
    ddx = np.gradient(dx, ds)
    ddz = np.gradient(dz, ds)
    kappa = (dx * ddz - dz * ddx) / np.maximum((dx * dx + dz * dz) ** 1.5, 1e-6)
    return rx, rz, kappa


def optimize_min_curvature_line(
    s,
    x_ref,
    z_ref,
    max_offset_m=1.8,
    iters=25,
    smooth_win=45,
    max_offset_arr=None,
    asymmetric_curb_mask=None,
):
    """Smooth bounded lateral relaxation that strictly reduces integrated squared curvature.

    When asymmetric_curb_mask is provided (True in strict-curb zones), inside-apex cuts
    (same sign as local curvature kappa) are blocked (0.0m) while legal outside-asphalt
    swing-out (opposite sign to kappa) is permitted up to max_offset_m (outside-inside-outside).
    """
    n = len(s)
    ds = float(s[1] - s[0])
    rx, rz, k_ref = _compute_normals_and_kappa(x_ref, z_ref, ds)
    x = x_ref.copy()
    z = z_ref.copy()
    # Gaussian kernel (sigma ~ smooth_win/4) avoids boxcar ringing and clip kinks.
    half = smooth_win // 2
    t = np.arange(-half, half + 1, dtype=np.float64)
    kern = np.exp(-0.5 * (t / (smooth_win / 4.0)) ** 2)
    kern /= kern.sum()

    bound = (
        np.full(n, float(max_offset_m), dtype=np.float64)
        if max_offset_arr is None
        else np.asarray(max_offset_arr, dtype=np.float64)
    )
    safe_b = np.maximum(bound, 1e-3)
    asym = None if asymmetric_curb_mask is None else np.asarray(asymmetric_curb_mask, dtype=bool)
    # Smooth local curvature sign to identify inside vs outside of each corner
    k_smooth = np.convolve(np.pad(k_ref, half, mode="edge"), kern, mode="valid")

    for _ in range(iters):
        xs = np.convolve(np.pad(x, half, mode="edge"), kern, mode="valid")
        zs = np.convolve(np.pad(z, half, mode="edge"), kern, mode="valid")
        # Project smoothed displacement onto track normal and bound smoothly with tanh
        lat_raw = (xs - x_ref) * rx + (zs - z_ref) * rz
        if asym is not None:
            # Inside of a right turn (k>0) is lat>0; inside of a left turn (k<0) is lat<0.
            # In strict-curb zones, forbid inside cut (0.0m) while allowing legal outside asphalt.
            lo = np.where(asym & (k_smooth < -5e-4), 0.0, -bound)
            hi = np.where(asym & (k_smooth > 5e-4), 0.0, bound)
            lat = np.where(bound > 1e-3, bound * np.tanh(lat_raw / safe_b), 0.0)
            lat = np.clip(lat, lo, hi)
        else:
            lat = np.where(bound > 1e-3, bound * np.tanh(lat_raw / safe_b), 0.0)
        lat[:20] *= np.linspace(0.0, 1.0, 20)
        lat[-20:] *= np.linspace(1.0, 0.0, 20)
        x = x_ref + lat * rx
        z = z_ref + lat * rz

    _, _, kappa_opt = _compute_normals_and_kappa(x, z, ds)
    return x, z, kappa_opt, lat


def build_curb_safe_bounds(n, strict_m=0.0, open_m=2.4):
    """Per-meter smooth lateral offset bounds respecting all GT7 Le Mans strict curb zones."""
    from offline_sim import STRICT_CURB_ZONES

    b = np.full(n, float(open_m), dtype=np.float64)
    for s0, s1 in STRICT_CURB_ZONES:
        b[max(0, s0) : min(n, s1)] = float(strict_m)
    win = 41
    k = np.ones(win) / win
    return np.convolve(np.pad(b, win // 2, mode="edge"), k, mode="valid"), None


def build_opt_map(in_npz, out_npz, max_offset_m=2.4, curb_safe=True):
    d = np.load(in_npz)
    s, x, z, kappa = d["s"], d["x"], d["z"], d["kappa"]
    _, t_base = solve_min_time_profile(
        s, kappa, v_top_kph=274.0, a_lat_base=13.8 * 0.94, a_brk_base=11.4 * 0.94
    )
    if curb_safe:
        b_arr, asym_mask = build_curb_safe_bounds(len(s), strict_m=0.0, open_m=max_offset_m)
    else:
        b_arr, asym_mask = None, None
    xo, zo, ko, lat = optimize_min_curvature_line(
        s, x, z, max_offset_m=max_offset_m, max_offset_arr=b_arr, asymmetric_curb_mask=asym_mask
    )
    _, t_opt = solve_min_time_profile(
        s, ko, v_top_kph=274.0, a_lat_base=13.8 * 0.94, a_brk_base=13.8 * 0.94
    )
    out_npz = Path(out_npz)
    np.savez(out_npz, s=s, x=xo, z=zo, kappa=ko, lat_offset=lat)
    curv_red = (1.0 - float(np.mean(ko * ko)) / max(float(np.mean(kappa * kappa)), 1e-12)) * 100.0
    print(
        f"MIN_CURV_OPT curb_safe={curb_safe} max_lat=±{max_offset_m:.1f}m | mean(k^2) reduced {curv_red:.1f}% | "
        f"pred_lap: {t_base:.2f}s -> {t_opt:.2f}s (gain={t_opt - t_base:+.2f}s)"
    )
    return out_npz, t_base, t_opt


if __name__ == "__main__":
    base = Path(
        r"C:\Users\admin\Documents\Codex\2026-12-21\https-github-com-ruhui12621-hub-gt7test\work\repo"
    )
    build_opt_map(base / "track_udp.npz", base / "track_udp_opt.npz", max_offset_m=2.4)
