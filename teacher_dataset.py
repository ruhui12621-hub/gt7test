"""UDP-supervised dataset builder for pure-vision ego-frame trajectory prediction.

Converts recorded GT7 runs (frames + UDP world x,z telemetry) into road-only
crops (zero HUD) paired with exact future ego-frame lateral waypoints (meters)
at fixed lookahead distances [5, 12, 22, 35, 55, 80] m.
"""

import re
from pathlib import Path

import cv2
import numpy as np

LOOKAHEAD_M = (5.0, 12.0, 22.0, 35.0, 55.0, 80.0)
# Road-only crop from 960x540 (excludes top mirror, bottom HUD, and sideboards).
CROP_Y0, CROP_Y1 = 180, 360
CROP_X0, CROP_X1 = 160, 800
IMG_W, IMG_H = 192, 64

_XZ_RE = re.compile(r"xz=\(([-\d.]+),([-\d.]+)\)")
_TUP_RE = re.compile(r"\(([^)]+)\)")


def crop_road(frame):
    """Extract road-only RGB crop resized to (IMG_H, IMG_W, 3)."""
    roi = frame[CROP_Y0:CROP_Y1, CROP_X0:CROP_X1]
    small = cv2.resize(roi, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


def load_udp_trajectory(run_dir):
    """Parse (frame_idx, t, x, z, v_kph, steer) from a run_traffic.py session."""
    run_dir = Path(run_dir)
    data_path = run_dir / "data"
    if not data_path.exists():
        return []
    rows = []
    for line in data_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m_xz = _XZ_RE.search(line)
        if not m_xz:
            continue
        parts = line.split()
        try:
            t = float(parts[0])
            steer = int(parts[3])
            v = float(parts[6]) if parts[6] != "None" else None
            x, z = float(m_xz.group(1)), float(m_xz.group(2))
        except (ValueError, IndexError):
            continue
        fid = int(t * 5)
        img_path = run_dir / f"{fid:03d}.jpg"
        if not img_path.exists():
            continue
        rows.append((fid, t, x, z, v, steer, img_path))
    return rows


def compute_ego_waypoints(xs, zs, lookahead_m=LOOKAHEAD_M):
    """Compute ego-frame lateral offsets (meters, positive=right) at lookahead distances.

    Uses finite-difference tangent heading along the trajectory. Returns an
    (N, len(lookahead_m)) array with NaN where future arc-length is insufficient
    or the car is stationary.
    """
    n = len(xs)
    out = np.full((n, len(lookahead_m)), np.nan, dtype=np.float32)
    if n < 5:
        return out
    dx = np.diff(xs)
    dz = np.diff(zs)
    ds = np.hypot(dx, dz)
    cum = np.concatenate(([0.0], np.cumsum(ds)))

    for i in range(n - 2):
        # Local heading over ~3-8 m forward segment for low-noise tangent.
        j = i + 1
        while j < n - 1 and cum[j] - cum[i] < 4.0:
            j += 1
        hdx, hdz = xs[j] - xs[i], zs[j] - zs[i]
        hlen = np.hypot(hdx, hdz)
        if hlen < 1.5:
            continue
        fx, fz = hdx / hlen, hdz / hlen
        # Right-hand perpendicular vector in GT7 (x, z) ground plane:
        # verified against steering sign on Le Mans corners.
        rx, rz = -fz, fx
        s0 = cum[i]
        if cum[-1] - s0 < lookahead_m[-1]:
            break
        for k, dist in enumerate(lookahead_m):
            target_s = s0 + dist
            tx = float(np.interp(target_s, cum, xs))
            tz = float(np.interp(target_s, cum, zs))
            rel_x, rel_z = tx - xs[i], tz - zs[i]
            out[i, k] = rel_x * rx + rel_z * rz
    return out


def build_dataset(run_dirs, max_lat_m=35.0):
    """Build (images_uint8_NHWC, targets_float32_NK, speeds_float32_N) from runs."""
    imgs, tgts, spds = [], [], []
    for rd in run_dirs:
        rows = load_udp_trajectory(rd)
        if len(rows) < 20:
            continue
        xs = np.array([r[2] for r in rows], dtype=np.float64)
        zs = np.array([r[3] for r in rows], dtype=np.float64)
        wps = compute_ego_waypoints(xs, zs)
        for i, (_, _, _, _, v, _, img_path) in enumerate(rows):
            if np.isnan(wps[i]).any() or np.abs(wps[i]).max() > max_lat_m:
                continue
            if v is None or v < 15.0:
                continue
            im = cv2.imread(str(img_path))
            if im is None:
                continue
            imgs.append(crop_road(im))
            tgts.append(wps[i])
            spds.append(float(v))
    if not imgs:
        return (
            np.empty((0, IMG_H, IMG_W, 3), dtype=np.uint8),
            np.empty((0, len(LOOKAHEAD_M)), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )
    return (
        np.stack(imgs, axis=0),
        np.stack(tgts, axis=0),
        np.array(spds, dtype=np.float32),
    )
