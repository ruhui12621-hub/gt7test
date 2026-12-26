"""Unattended Automatic Iterative Learning Control (Auto-ILC) lap-time optimizer.

After every completed lap (`udp_60hz.csv` or legacy `data`), evaluates every 50m track
segment for lateral tracking error and 4-wheel slip ratio:
  - Clean segment (max_lat < 1.15m and max_slip < 0.14): raise mu_map +2.5%
  - Overshoot / slip segment (max_lat > 2.2m or max_slip > 0.22): cut mu_map -4.5%
    and also pull the 80m upstream braking approach down -3.0% so braking starts earlier.
All Le Mans hard safety caps are strictly preserved on every iteration.
"""

import argparse
from pathlib import Path

import numpy as np

from udp_driver import UDPTrackDriver
from udp_track import compute_slope_from_elevation
from vehicle_id import load_session_telemetry

# Hard Le Mans safety caps (never exceeded by automated ILC; 3D slope now handles downhill grade)
HARD_MU_CAPS = (
    (7500.0, 8050.0, 1.12),   # Mulsanne downhill heavy braking
    (9750.0, 10150.0, 1.12),  # Arnage
    (12100.0, 12500.0, 1.10), # Maison Blanche
    (13180.0, 13480.0, 0.50), # Ford Chicane 2 strict Time-Trial anti-reset cap
)


def ilc_update_from_samples(
    s_map,
    mu_old,
    samples,
    seg_len_m=30.0,
    gain_up=0.025,
    gain_up_fast=0.060,
    gain_dn=0.045,
    mu_min=0.35,
    mu_max=1.45,
    y_old=None,
    slope_old=None,
):
    """In-memory 4-signal Auto-ILC update + automatic 3D elevation/slope learning.

    `samples` is an (N, 8) array or sequence of tuples:
      (s_m, lat_err_m, abs_steer, front_slip, rear_slip, brake, speed_kph, y_m)
    Returns `(mu_new, y_new, slope_new, stats)`.
    """
    s = np.asarray(s_map, dtype=np.float64)
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 30 or arr.shape[1] < 7:
        raise ValueError("Need at least 30 samples with >= 7 columns for ILC update")

    mu_new = np.ones_like(s, dtype=np.float64) if mu_old is None else np.asarray(mu_old, dtype=np.float64).copy()
    s_samples = arr[:, 0]
    lat_samples = np.abs(arr[:, 1])
    steer_samples = np.abs(arr[:, 2])
    fslip_samples = arr[:, 3]
    rslip_samples = arr[:, 4]

    n_up, n_dn, n_hold = 0, 0, 0
    s_max = float(s[-1])
    edges = np.arange(0.0, s_max + seg_len_m, seg_len_m)
    for a, b in zip(edges[:-1], edges[1:]):
        m_samp = (s_samples >= a) & (s_samples < b)
        if m_samp.sum() < 2:
            continue
        max_lat = float(lat_samples[m_samp].max())
        max_steer = float(steer_samples[m_samp].max())
        min_fslip = float(fslip_samples[m_samp].min())
        max_rslip = float(rslip_samples[m_samp].max())

        m_track = (s >= a) & (s < b)
        wide_err = max_lat > 2.0
        steer_sat = (max_steer >= 29500.0) and (max_lat > 1.35)
        slip_err = (min_fslip < -0.18) or (max_rslip > 0.22)

        if wide_err or steer_sat or slip_err:
            cut = gain_dn if wide_err else 0.78 * gain_dn
            mu_new[m_track] *= (1.0 - cut)
            m_pre = (s >= max(0.0, a - 90.0)) & (s < a)
            mu_new[m_pre] *= (1.0 - 0.65 * cut)
            n_dn += 1
        elif max_lat < 0.80 and max_steer < 24500.0 and min_fslip > -0.10 and max_rslip < 0.12:
            mu_new[m_track] *= (1.0 + gain_up_fast)
            n_up += 1
        elif max_lat < 1.05 and max_steer < 26000.0 and min_fslip > -0.12 and max_rslip < 0.14:
            mu_new[m_track] *= (1.0 + gain_up)
            n_up += 1
        else:
            n_hold += 1

    mu_new = np.clip(mu_new, mu_min, mu_max)
    kernel = np.ones(35, dtype=np.float64) / 35.0
    mu_new = np.convolve(np.pad(mu_new, 17, mode="edge"), kernel, mode="valid")
    for s0, s1, cap in HARD_MU_CAPS:
        m = (s >= s0) & (s <= s1)
        mu_new[m] = np.minimum(mu_new[m], cap)

    # Automatic 3D elevation y(s) and road grade slope(s) learning from live UDP y
    y_new = y_old
    slope_new = slope_old
    learned_3d = False
    if arr.shape[1] >= 8:
        y_samp = arr[:, 7]
        if float(np.ptp(y_samp)) > 0.5:
            order = np.argsort(s_samples)
            s_ord = s_samples[order]
            y_ord = y_samp[order]
            y_lap = np.interp(s, s_ord, y_ord)
            if y_old is not None and len(y_old) == len(s):
                y_new = 0.5 * np.asarray(y_old, dtype=np.float64) + 0.5 * y_lap
            else:
                y_new = y_lap
            slope_new = compute_slope_from_elevation(s, y_new)
            learned_3d = True

    stats = {
        "segments_up": n_up,
        "segments_down": n_dn,
        "segments_hold": n_hold,
        "max_lat_m": round(float(lat_samples.max()), 2),
        "learned_3d_slope": learned_3d,
    }
    return mu_new, y_new, slope_new, stats


def save_track_npz_atomic(track_npz, mu_map, y=None, slope=None, out_npz=None):
    """Persist updated mu_map (and optional 3D y/slope) to a track .npz file safely."""
    src = Path(track_npz)
    with np.load(src) as f:
        d = {k: f[k] for k in f.files}
    d["mu_map"] = np.asarray(mu_map, dtype=np.float64)
    if y is not None and len(y) == len(d["s"]):
        d["y"] = np.asarray(y, dtype=np.float64)
    if slope is not None and len(slope) == len(d["s"]):
        d["slope"] = np.asarray(slope, dtype=np.float64)
    target = Path(out_npz) if out_npz is not None else src
    tmp = target.with_name(target.stem + ".tmp.npz")
    np.savez(tmp, **d)
    tmp.replace(target)
    return target


def ilc_update_track_map(
    track_npz,
    session_dir,
    out_npz=None,
    seg_len_m=50.0,
    gain_up=0.025,
    gain_dn=0.045,
    mu_min=0.35,
    mu_max=1.24,
):
    """Update mu_map(s) from one completed lap and return summary stats."""
    d = dict(np.load(track_npz))
    s = d["s"]
    x_map, z_map = d["x"], d["z"]
    mu_old = d["mu_map"].copy() if "mu_map" in d else np.ones_like(s)
    mu_new = mu_old.copy()

    arr, _ = load_session_telemetry(session_dir)
    if len(arr) < 30:
        raise ValueError("Too few samples for ILC update")

    # Map every sample to nearest track index & compute lateral error
    x_s, z_s, slip_s = arr[:, 1], arr[:, 2], arr[:, 10]
    s_samples = np.empty(len(arr), dtype=np.float64)
    lat_samples = np.empty(len(arr), dtype=np.float64)
    for i in range(len(arr)):
        dist = np.hypot(x_map - x_s[i], z_map - z_s[i])
        idx = int(np.argmin(dist))
        s_samples[i] = s[idx]
        lat_samples[i] = float(dist[idx])

    n_up, n_dn, n_hold = 0, 0, 0
    s_max = float(s[-1])
    edges = np.arange(0.0, s_max + seg_len_m, seg_len_m)
    for a, b in zip(edges[:-1], edges[1:]):
        m_samp = (s_samples >= a) & (s_samples < b)
        if m_samp.sum() < 2:
            continue
        max_lat = float(lat_samples[m_samp].max())
        max_slip = float(slip_s[m_samp].max())
        m_track = (s >= a) & (s < b)
        if max_lat > 2.2 or max_slip > 0.22:
            mu_new[m_track] *= (1.0 - gain_dn)
            # Also trim 80m upstream approach so braking starts slightly earlier
            m_pre = (s >= max(0.0, a - 80.0)) & (s < a)
            mu_new[m_pre] *= (1.0 - 0.65 * gain_dn)
            n_dn += 1
        elif max_lat < 1.15 and max_slip < 0.14:
            mu_new[m_track] *= (1.0 + gain_up)
            n_up += 1
        else:
            n_hold += 1

    mu_new = np.clip(mu_new, mu_min, mu_max)
    # Smooth 35m window to prevent abrupt speed-profile steps
    kernel = np.ones(35) / 35.0
    mu_new = np.convolve(np.pad(mu_new, 17, mode="edge"), kernel, mode="valid")
    for s0, s1, cap in HARD_MU_CAPS:
        m = (s >= s0) & (s <= s1)
        mu_new[m] = np.minimum(mu_new[m], cap)

    d["mu_map"] = mu_new
    target = Path(out_npz) if out_npz is not None else Path(track_npz)
    np.savez(target, **d)

    est_old = UDPTrackDriver(s, x_map, z_map, d["kappa"], v_top_kph=315, mu=0.92, grip_scale=0.96, mu_map=mu_old).lap_time_est
    est_new = UDPTrackDriver(s, x_map, z_map, d["kappa"], v_top_kph=315, mu=0.92, grip_scale=0.96, mu_map=mu_new).lap_time_est
    return {
        "segments_up": n_up,
        "segments_down": n_dn,
        "segments_hold": n_hold,
        "est_old_s": round(float(est_old), 2),
        "est_new_s": round(float(est_new), 2),
        "delta_s": round(float(est_new - est_old), 2),
        "out_npz": str(target),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("track_npz", type=Path)
    p.add_argument("session", type=Path)
    p.add_argument("-o", "--out", type=Path, default=None)
    a = p.parse_args()
    res = ilc_update_track_map(a.track_npz, a.session, out_npz=a.out)
    print(res)
