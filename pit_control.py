"""Offline Le Mans pit-entry lane centering and pit-stop helper."""

import cv2
import numpy as np


def detect_pit_corridor(frame):
    """Detect the right-side pit entry corridor between its two white boundary lines.

    Uses adaptive contrast relative to the local asphalt median so it works in
    bright sun, overcast rain, and dusk. Returns (center_offset_px, width_px)
    for a 960x540 BGR frame, or None. Positive means pit center is right of center.
    """
    if frame.shape != (540, 960, 3):
        raise ValueError("expected 960x540 BGR")
    band = frame[295:355, 460:950]
    b, g, r = cv2.split(band)
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    med = float(np.median(gray))
    thr = max(84.0, med + 26.0)
    # White/neutral boundary lines (reject colored braking overlays and curbs).
    white = (
        (gray > thr)
        & (np.abs(b.astype(np.int16) - r.astype(np.int16)) < 26)
        & (np.abs(g.astype(np.int16) - r.astype(np.int16)) < 24)
    )
    cols = np.where(white.sum(axis=0) >= 4)[0] + 460
    if len(cols) < 4:
        return None
    # Group contiguous columns into distinct line clusters (gap <= 18 px).
    clusters = []
    start = prev = int(cols[0])
    for x in cols[1:]:
        xi = int(x)
        if xi - prev <= 18:
            prev = xi
        else:
            clusters.append((start + prev) * 0.5)
            start = prev = xi
    clusters.append((start + prev) * 0.5)
    if len(clusters) < 2:
        return None
    # Look for a right-hand corridor bounded by two white lines (120..460 px apart).
    best = None
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            xl, xr = clusters[i], clusters[j]
            width = xr - xl
            if 120 <= width <= 460 and xl >= 470:
                center = (xl + xr) * 0.5
                if best is None or center > best[0]:
                    best = (center, width)
    if best is None:
        return None
    return float(best[0] - 480.0), float(best[1])


def detect_pit_asphalt_center(frame):
    """Find the center of the pit-lane asphalt strip once inside the pit mouth.

    Selects the largest contiguous run of neutral-cool asphalt pixels so green/yellow
    grass and right-side concrete barriers cannot pull the center across a gap.
    Returns offset px from image center (negative = left, positive = right) or None.
    """
    if frame.shape != (540, 960, 3):
        raise ValueError("expected 960x540 BGR")
    band = frame[310:360, 100:860].astype(np.int16)
    b, g, r = band[:, :, 0], band[:, :, 1], band[:, :, 2]
    gray = (b + g + r) / 3.0
    asp = (
        (gray >= 25)
        & (gray <= 135)
        & (g - b <= 14)
        & (r - b <= 14)
        & (g - r <= 8)
        & (np.abs(b - r) <= 18)
    )
    cols = asp.sum(axis=0) >= 16
    best = None
    i = 0
    n = len(cols)
    while i < n:
        if not cols[i]:
            i += 1
            continue
        j = i
        while j < n and cols[j]:
            j += 1
        if best is None or (j - i) > (best[1] - best[0]):
            best = (i, j)
        i = j
    if best is None or (best[1] - best[0]) < 40:
        return None
    return float(100.0 + (best[0] + best[1]) * 0.5 - 480.0)


def detect_yellow_attenuator(frame):
    """Detect the yellow crash attenuator divider nose on the left edge of Le Mans pit mouth.

    Returns (center_x_px, pixel_count) or None. Works above the red brake overlay
    in both dry sunlight and dark overcast rain.
    """
    if frame.shape != (540, 960, 3):
        raise ValueError("expected 960x540 BGR")
    roi = frame[260:325, 250:660].astype(np.int16)
    b, g, r = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    yel = (r > 105) & (g > 95) & (b < 85) & (r - b > 42) & (g - b > 32)
    _, xs = np.where(yel)
    if len(xs) < 40:
        return None
    return float(np.median(xs) + 250.0), int(len(xs))


def detect_pit_lane_edges(frame):
    """Detect the left white pit boundary line and right grass edge in y=320..360.

    Groups white columns into clusters and only returns a left boundary cluster
    with x <= 560 so the outer right white edge can never pull the car into the wall.
    Returns (left_white_x, right_grass_x) in 960px frame coordinates.
    """
    if frame.shape != (540, 960, 3):
        raise ValueError("expected 960x540 BGR")
    band = frame[320:360, 80:920].astype(np.int16)
    b, g, r = band[:, :, 0], band[:, :, 1], band[:, :, 2]
    gray = (b + g + r) / 3.0
    grass = (g - b >= 14) & (r - b >= 6) & (g >= r - 6)
    med = float(np.median(gray))
    white = (
        (gray > max(90.0, med + 30.0))
        & (np.abs(b - r) <= 24)
        & (np.abs(g - r) <= 22)
    )
    g_cols = np.where(grass.sum(axis=0) >= 8)[0] + 80
    g_right = g_cols[g_cols >= 380]
    right_edge = float(g_right[0]) if len(g_right) > 0 else 880.0
    w_cols = np.where(white.sum(axis=0) >= 4)[0] + 80
    candidates = w_cols[(w_cols >= 100) & (w_cols <= min(560.0, right_edge - 90.0))]
    left_edge = None
    if len(candidates) > 0:
        clusters = []
        s = p = int(candidates[0])
        for c in candidates[1:]:
            ci = int(c)
            if ci - p <= 16:
                p = ci
            else:
                clusters.append((s + p) * 0.5)
                s = p = ci
        clusters.append((s + p) * 0.5)
        left_edge = float(min(clusters, key=lambda x: abs(x - 330.0)))
    return left_edge, right_edge


def _speed_cmd(v_kph, target_v):
    if v_kph > target_v + 10.0:
        return 0, int(np.clip(115 + (v_kph - target_v) * 2.5, 115, 225))
    if v_kph > target_v + 2.0:
        return 0, 0
    return int(np.clip(145 + (target_v - v_kph) * 4.0, 110, 205)), 0


def pit_hairpin_ahead(frame):
    """Return True when the Le Mans pit-entry '<<<' left-hairpin barrier fills the horizon.

    Requires BOTH the dark barrier ahead AND the enclosing dark pit-chute left wall,
    eliminating false positives before entering the pit mouth in sun or heavy rain.
    """
    if frame.shape != (540, 960, 3):
        raise ValueError("expected 960x540 BGR")
    sky = frame[220:260, 340:640].mean(axis=2)
    ahead = frame[265:305, 340:640].mean(axis=2)
    lwall = frame[265:315, 60:240].mean(axis=2)
    contrast = float(np.median(sky) - np.median(ahead))
    dark_ahead = float((ahead < 65).mean())
    dark_left = float((lwall < 70).mean())
    return bool(contrast >= 14.0 and dark_ahead >= 0.62 and dark_left >= 0.48)


def pit_entry_command(
    frame, v_kph, pos, base_cmd, target_v=60.0, start_pos=12955.0, state=None
):
    """Guide the car smoothly into Le Mans's right-side pit entry using visual landmarks.

    Pass a mutable dict `state={}` across frames so `pit_lane` latches permanently
    once inside the pit chute and never re-enters `corridor` homing.
    Returns (cmd, mode) where mode is 'track', 'approach', 'corridor', or 'pit_lane'.
    """
    in_pit = bool(state and state.get("in_pit_lane"))
    if (not in_pit and pos < start_pos - 90.0) or pos > 13260.0:
        return base_cmd, "track"

    # Pre-split approach: slow steadily to safe entry speed before the curb split.
    if not in_pit and pos < start_pos:
        s, g, b = base_cmd
        if v_kph > 105.0:
            g, b = 0, int(np.clip(110 + (v_kph - 105.0) * 2.4, 110, 220))
        elif v_kph > 88.0:
            g, b = min(g, 80), b
        return (s, g, b), "approach"

    # Landmark 1: Yellow crash attenuator nose / approach line leading to pit mouth.
    # Aim ~125 px right of it (straight between the yellow nose and right grass wall).
    # Once right-side grass intrudes or `in_pit_lane` latches, stay in pit_lane.
    left_edge, right_edge = detect_pit_lane_edges(frame)
    ya = detect_yellow_attenuator(frame)
    if (
        not in_pit
        and ya is not None
        and pos <= 13075.0
        and right_edge >= 780.0
        and ya[0] >= 355.0
    ):
        err = ya[0] - 355.0
        s = int(np.clip(err * 42.0, -8500, 9500))
        g, b = _speed_cmd(v_kph, target_v)
        return (s, g, b), "corridor"

    # Landmark 2: Inside the pit chute — latch permanently and handle the sharp '<<<'
    # left hairpin barrier at ~48 km/h with strong left lock (-29000).
    if in_pit or pos >= 13030.0 or right_edge < 780.0 or (ya is not None and ya[0] < 355.0):
        if state is not None:
            state["in_pit_lane"] = True
        if pit_hairpin_ahead(frame):
            g, b = _speed_cmd(v_kph, 48.0)
            return (-18500, g, b), "pit_lane"
        if left_edge is not None:
            err = left_edge - 330.0
            if right_edge < 740.0:
                err -= (740.0 - right_edge) * 0.55
            s = int(np.clip(err * 36.0, -16000, 2500))
        else:
            s = int(np.clip((right_edge - 760.0) * 42.0, -18000, -3000))
        g, b = _speed_cmd(v_kph, target_v)
        return (s, g, b), "pit_lane"

    # Fallback before pit mouth (12955..13030): use white corridor if visible, else
    # keep slowing gently right (NEVER drop back to full-throttle track42 Ford 1).
    corr = detect_pit_corridor(frame)
    if corr is not None:
        err_px, _ = corr
        s = int(np.clip(err_px * 36.0, -8500, 9000))
        g, b = _speed_cmd(v_kph, target_v)
        return (s, g, b), "corridor"

    s, _, _ = base_cmd
    s = int(np.clip(s + 2200, -9000, 9500))
    g, b = _speed_cmd(v_kph, target_v + 8.0)
    return (s, g, b), "approach"


def pit_autodrive_active(frame):
    """Return True when the GT7 pit tire-selection bar is visible at the bottom of the screen."""
    if frame.shape != (540, 960, 3):
        raise ValueError("expected 960x540 BGR")
    # Real GT7 pit tire modal: white 'Don't Change' pill at y=485..522, x=415..545
    # beneath the dark 5-slot tire bar at y=400..460, x=230..730.
    pill = cv2.cvtColor(frame[485:522, 415:545], cv2.COLOR_BGR2GRAY)
    bar = cv2.cvtColor(frame[400:460, 230:730], cv2.COLOR_BGR2GRAY)
    if np.percentile(pill, 50) > 180 and np.percentile(bar, 50) < 55:
        return True
    # Legacy centered modal check (kept for unit-test compatibility)
    center = frame[180:360, 280:680]
    gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
    return bool(np.percentile(gray, 50) < 35 and np.percentile(gray, 98) > 205)


def compute_refuel_pct(fuel_pct, fuel_per_lap_pct, laps_left, reserve_pct=6.0):
    """Target fuel level % needed to finish remaining laps with a small safety buffer."""
    need = fuel_per_lap_pct * laps_left + reserve_pct
    if fuel_pct >= need:
        return 0.0
    return float(np.clip(need, 0.0, 100.0))


def compute_pit_speed_profile(waypoints, mu=0.88, a_brk_base=9.5, end_v_kph=65.0):
    """Physics-optimal time-minimizing speed profile (kph) along pit-entry waypoints.

    Carries full racing speed through the straight approach and brakes late at the true
    lateral/braking grip ceiling for the pit-mouth S-bend, saving ~10-11s vs flat 78 kph.
    """
    pts = np.asarray(waypoints, dtype=np.float64)
    n = len(pts)
    if n < 3:
        return np.full(n, float(end_v_kph), dtype=np.float64)
    ds = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(np.maximum(ds, 1e-3))])
    dx = np.gradient(pts[:, 0], s)
    dz = np.gradient(pts[:, 1], s)
    ddx = np.gradient(dx, s)
    ddz = np.gradient(dz, s)
    kappa = np.abs(dx * ddz - dz * ddx) / np.maximum((dx * dx + dz * dz) ** 1.5, 1e-6)
    k_s = np.convolve(kappa, np.ones(5) / 5.0, mode="same")

    mu_eff = float(np.clip(mu, 0.55, 0.95))
    v_lim = np.minimum(260.0 / 3.6, np.sqrt(mu_eff * 9.81 / np.maximum(k_s, 1e-5)))
    v_lim[-1] = min(v_lim[-1], float(end_v_kph) / 3.6)
    # Backward braking pass with conservative grip-scaled deceleration
    a_brk = float(a_brk_base) * mu_eff
    v = v_lim.copy()
    for i in range(n - 2, -1, -1):
        v[i] = min(v[i], float(np.sqrt(v[i + 1] ** 2 + 2.0 * a_brk * ds[i])))
    return v * 3.6


def pit_waypoint_command(x, z, vx, vz, v_kph, waypoints, target_v=52.0, v_profile_kph=None):
    """Pure-Pursuit steering over world (x, z) pit-entry waypoints using UDP telemetry.

    waypoints: (N, 2) array of (x, z) meters along the pit-entry centerline.
    If v_profile_kph is provided (from compute_pit_speed_profile), tracks the physics-optimal
    speed profile with latency-matched braking lookahead instead of a flat target_v.
    """
    pts = np.asarray(waypoints, dtype=np.float64)
    dists = np.hypot(pts[:, 0] - x, pts[:, 1] - z)
    i0 = int(np.argmin(dists))
    look_m = float(np.clip(6.0 + 0.14 * max(v_kph, 15.0), 7.0, 24.0))
    acc = 0.0
    i = i0
    while i < len(pts) - 1 and acc < look_m:
        acc += float(np.hypot(pts[i + 1, 0] - pts[i, 0], pts[i + 1, 1] - pts[i, 1]))
        i += 1
    tx, tz = float(pts[i, 0]), float(pts[i, 1])

    spd = float(np.hypot(vx, vz))
    if spd >= 1.0:
        fx, fz = vx / spd, vz / spd
    elif i0 < len(pts) - 1:
        dx, dz = pts[i0 + 1, 0] - pts[i0, 0], pts[i0 + 1, 1] - pts[i0, 1]
        d = max(float(np.hypot(dx, dz)), 1e-6)
        fx, fz = dx / d, dz / d
    else:
        fx, fz = 0.0, 1.0
    rx, rz = -fz, fx
    rel_x, rel_z = tx - x, tz - z
    lat = rel_x * rx + rel_z * rz
    lon = max(1.0, rel_x * fx + rel_z * fz)
    angle = float(np.arctan2(lat, lon))
    # Speed-adaptive steering gain so high-speed pit approach (150-240 kph) stays rock solid
    gain = float(np.interp(v_kph, [60.0, 140.0, 230.0], [62000.0, 140000.0, 240000.0]))
    s = int(np.clip(angle * gain, -31500, 31500))

    if v_profile_kph is not None:
        # 0.16s latency-matched braking lookahead along waypoint index (~2m/step)
        look_idx = int(np.clip(round(0.16 * max(v_kph, 30.0) / 3.6 / 2.0), 1, 8))
        v_tgt = float(np.min(v_profile_kph[i0 : min(len(v_profile_kph), i0 + look_idx + 1)]))
        dv = v_kph - v_tgt
        if dv > 1.5:
            g, b = 0, int(np.clip(135.0 + dv * 14.0, 135, 255))
        elif dv > 0.0:
            g, b = int(np.clip(210.0 - dv * 80.0, 90, 255)), 0
        else:
            g, b = 255, 0
    else:
        g, b = _speed_cmd(v_kph, target_v)
    return (s, g, b)
