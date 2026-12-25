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
from vehicle_id import load_session_telemetry

# Hard Le Mans safety caps (never exceeded by automated ILC)
HARD_MU_CAPS = (
    (7500.0, 8050.0, 0.85),   # Mulsanne downhill heavy braking
    (9750.0, 10150.0, 0.86),  # Arnage
    (12100.0, 12500.0, 0.84), # Maison Blanche
    (13180.0, 13480.0, 0.72), # Ford Chicane 2 red sausage curbs
)


def ilc_update_track_map(
    track_npz,
    session_dir,
    out_npz=None,
    seg_len_m=50.0,
    gain_up=0.025,
    gain_dn=0.045,
    mu_min=0.72,
    mu_max=1.14,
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
