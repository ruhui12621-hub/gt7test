"""60 Hz UDP closed-loop racing driver: Pure-Pursuit + minimum-time speed profile.

Tracks a 1m resolution (x, z, kappa) track map with dynamically scaled G-G physics
v*(s, mu), completely replacing noisy odometer maps and pixel heuristics.
"""

from pathlib import Path

import numpy as np

from udp_track import build_1m_track, compute_slope_from_elevation, load_udp_lap, solve_min_time_profile

# Empirically measured GT7 DualSense speed-sensitive steering scale from 3,838
# real PS5 UDP samples (50-265 km/h).
_STEER_V_KNOTS = np.array([0.0, 62.5, 87.5, 112.5, 137.5, 162.5, 187.5, 212.5, 237.5, 262.5])
_STEER_S_KNOTS = np.array(
    [220000.0, 310275.0, 421270.0, 677550.0, 1040856.0, 1281607.0, 1810754.0, 1996322.0, 2497315.0, 2586416.0]
)


def gt7_steer_scale(v_kph):
    """Return GT7 DualSense effective steering scale at speed v_kph."""
    return float(np.interp(max(float(v_kph), 0.0), _STEER_V_KNOTS, _STEER_S_KNOTS))


def save_udp_track_map(run_dir, out_npz):
    """Build and save a 1m resolution UDP track map (.npz) from a recorded lap."""
    arr = load_udp_lap(run_dir)
    s, x, z, kappa, v_act = build_1m_track(arr[:, 1], arr[:, 2], arr[:, 3])
    out_npz = Path(out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, s=s, x=x, z=z, kappa=kappa, v_ref=v_act)
    return out_npz, len(s)


class UDPTrackDriver:
    """Closed-loop Pure-Pursuit + optimal speed-profile tracker over 60 Hz UDP."""

    def __init__(
        self,
        s,
        x,
        z,
        kappa,
        v_top_kph=274.0,
        mu=1.0,
        grip_scale=0.94,
        brake_scale=1.0,
        steer_scale=1.0,
        mu_map=None,
        y=None,
        slope=None,
        steer_v_knots=None,
        steer_s_knots=None,
        speed_caps=None,
        latency_s=0.16,
        max_steer_cmd=32500.0,
    ):
        self.s = np.asarray(s, dtype=np.float64)
        self.x = np.asarray(x, dtype=np.float64)
        self.z = np.asarray(z, dtype=np.float64)
        self.kappa = np.asarray(kappa, dtype=np.float64)
        self.n = len(self.s)
        self.mu_map = None if mu_map is None else np.asarray(mu_map, dtype=np.float64)
        self.y = None if y is None else np.asarray(y, dtype=np.float64)
        if slope is not None:
            self.slope = np.asarray(slope, dtype=np.float64)
        elif self.y is not None and len(self.y) == self.n:
            self.slope = compute_slope_from_elevation(self.s, self.y)
        else:
            self.slope = None
        self.v_top_kph = float(v_top_kph)
        self.grip_scale = float(grip_scale)
        self.brake_scale = float(brake_scale)
        self.steer_scale = float(steer_scale)
        self.steer_v_knots = None if steer_v_knots is None else np.asarray(steer_v_knots, dtype=np.float64)
        self.steer_s_knots = None if steer_s_knots is not None else None
        if steer_s_knots is not None:
            self.steer_s_knots = np.asarray(steer_s_knots, dtype=np.float64)
        self.speed_caps = self.SPEED_CAPS if speed_caps is None else tuple(speed_caps)
        self.latency_s = float(np.clip(latency_s, 0.08, 0.30))
        self.max_steer_cmd = float(max_steer_cmd)
        self.mu = float(mu)
        self.idx = None
        self.v_opt = None
        self.lap_time_est = 0.0
        self._slip_int = 0.0
        self.set_mu(self.mu, force=True)

    def _steer_scale_at(self, v_kph):
        if self.steer_v_knots is not None and self.steer_s_knots is not None:
            return float(np.interp(max(float(v_kph), 0.0), self.steer_v_knots, self.steer_s_knots))
        return gt7_steer_scale(v_kph) * self.steer_scale

    @classmethod
    def from_npz(cls, npz_path, **kwargs):
        with np.load(npz_path) as d:
            s, x, z, kappa = d["s"].copy(), d["x"].copy(), d["z"].copy(), d["kappa"].copy()
            mu_map = d["mu_map"].copy() if "mu_map" in d.files else None
            y = d["y"].copy() if "y" in d.files else None
            slope = d["slope"].copy() if "slope" in d.files else None
        return cls(s, x, z, kappa, mu_map=mu_map, y=y, slope=slope, **kwargs)

    def update_mu_map(self, mu_map, y=None, slope=None):
        """Hot-reload mu_map (and optional 3D elevation/slope) live between laps (< 2 ms)."""
        self.mu_map = np.asarray(mu_map, dtype=np.float64)
        if y is not None and len(y) == self.n:
            self.y = np.asarray(y, dtype=np.float64)
        if slope is not None and len(slope) == self.n:
            self.slope = np.asarray(slope, dtype=np.float64)
        elif y is not None and len(y) == self.n:
            self.slope = compute_slope_from_elevation(self.s, self.y)
        self.set_mu(self.mu, force=True)

    def set_mu(self, mu, force=False):
        """Recompute optimal speed profile v*(s) when track wetness/mu changes."""
        mu = float(np.clip(mu, 0.45, 1.15))
        if not force and self.v_opt is not None and abs(mu - self.mu) < 0.015:
            return
        self.mu = mu
        # Smooth wet-weather stability margin starting at mu < 0.90 (fixes w=0.30-0.45 transitional overshoots)
        if self.mu < 0.90:
            wet_frac = min(1.0, (0.90 - self.mu) / 0.14)
            wet_extra = 1.0 - 0.14 * wet_frac
            wet_brk = 1.0 - 0.12 * wet_frac
        else:
            wet_extra = 1.0
            wet_brk = 1.0
        eff = self.mu * self.grip_scale * wet_extra
        self.v_opt, self.lap_time_est = solve_min_time_profile(
            self.s,
            self.kappa,
            v_top_kph=self.v_top_kph,
            a_lat_base=13.8 * eff,
            aero_lat_k=0.0010 * eff,
            a_brk_base=11.4 * eff * self.brake_scale * wet_brk,
            aero_brk_k=0.00045 * eff * self.brake_scale * wet_brk,
            a_acc_0=9.5 * min(1.0, eff + 0.15),
            mu_map=self.mu_map,
            slope=self.slope,
            steer_scale_fn=self._steer_scale_at,
            max_steer_cmd=self.max_steer_cmd,
        )
        self._apply_speed_caps()
        # At Le Mans an aggressive learned straight-line grip multiplier can
        # demand more braking than the R34 delivers before Indianapolis.
        if 13520 <= self.s[-1] <= 13530 and self.v_top_kph >= 300:
            decel = 13.0 * min(1.0, self.mu / 0.96) * wet_brk
            # Leave room for lateral grip before the tightening Mulsanne
            # right. The uncapped profile still carried 199 km/h at 7548 m.
            for start, apex, speed in (
                (245, 425, 213), (400, 528, 156), (510, 766, 84), (865, 1028, 156), (1000, 1148, 136), (1190, 1362, 86),
                (1580, 1814, 108), (3500, 3965, 86),
                (5500, 5940, 92),
                # Avoid a full-throttle burst between chicane apexes
                # followed by full braking on the kerb alongside traffic.
                (5950, 5993, 87), (7100, 7545, 152), (7460, 7640, 78),
                (9100, 9575, 97), (9790, 10059, 78),
                # Porsche right: finish most braking before steering lock.
                # Simultaneous full brake and lock caused a snap onto grass.
                (11910, 12022, 129), (12022, 12049, 123),
            ):
                zone = (self.s >= start) & (self.s <= apex)
                distance = apex - self.s[zone]
                # Measured deceleration above 240 km/h exceeds 14 m/s².
                # Keep the conservative last 140 m for turn-in.
                extra = np.maximum(0, distance - 140) if self.mu >= .94 and apex == 3965 else 0
                limit = 3.6 * np.sqrt((speed / 3.6)**2 + 2 * decel * distance + 2 * extra)
                self.v_opt[zone] = np.minimum(self.v_opt[zone], limit)

    # Steering-scale table is only measured up to ~265 km/h. Faster cars (330 P4, R34)
    # reset at the 9,050 m fast kink when arriving at 280-296 km/h, so cap those zones.
    SPEED_CAPS = ((8850.0, 9300.0, 245.0),)

    def _apply_speed_caps(self):
        if self.v_top_kph <= 265.0 or not self.speed_caps:
            return
        v = np.asarray(self.v_opt, dtype=np.float64).copy()
        for s0, s1, cap in self.speed_caps:
            m = (self.s >= s0) & (self.s <= s1)
            v[m] = np.minimum(v[m], cap)
        ds = np.maximum(np.diff(self.s), 1e-3)
        a_brk = 8.0 * self.brake_scale
        for i in range(len(v) - 2, -1, -1):
            vn = v[i + 1] / 3.6
            v[i] = min(v[i], 3.6 * float(np.sqrt(vn * vn + 2.0 * a_brk * ds[i])))
        self.v_opt = v

    def _locate(self, x, z):
        if self.idx is None:
            d = np.hypot(self.x - x, self.z - z)
            self.idx = int(np.argmin(d))
            return self.idx, float(d[self.idx])
        # Local window [-25, +85] m with circular wrap-around
        offs = np.arange(-25, 86)
        cand = (self.idx + offs) % self.n
        d = np.hypot(self.x[cand] - x, self.z[cand] - z)
        best_k = int(np.argmin(d))
        min_d = float(d[best_k])
        if min_d > 60.0:
            all_d = np.hypot(self.x - x, self.z - z)
            self.idx = int(np.argmin(all_d))
            return self.idx, float(all_d[self.idx])
        self.idx = int(cand[best_k])
        return self.idx, min_d

    def step(
        self,
        x,
        z,
        vx,
        vz,
        v_kph,
        mu=None,
        lat_bias_m=0.0,
        front_slip=0.0,
        rear_slip=0.0,
        yaw_rate=0.0,
        tire_wear=0.0,
    ):
        """Compute (steer, gas, brake, info) from live 60 Hz UDP telemetry with slip stabilization."""
        # Adaptive tire-wear grip reduction (steeper drop past 50% red wear on dry IM)
        if mu is not None:
            wear_factor = 1.0 - 0.34 * max(0.0, float(tire_wear) - 0.50) / 0.50
            self.set_mu(float(mu) * wear_factor)
        i0, dist_err = self._locate(x, z)

        # 1. Stanley + Curvature Feedforward steering (sub-0.5m lateral precision!)
        spd = float(np.hypot(vx, vz))
        i_prev = (i0 - 2) % self.n
        i_next = (i0 + 4) % self.n
        tdx, tdz = self.x[i_next] - self.x[i_prev], self.z[i_next] - self.z[i_prev]
        tdn = max(float(np.hypot(tdx, tdz)), 1e-6)
        tfx, tfz = tdx / tdn, tdz / tdn  # Track unit tangent
        trx, trz = -tfz, tfx  # Track unit right vector

        if spd >= 1.5:
            fx, fz = vx / spd, vz / spd
        else:
            fx, fz = tfx, tfz

        # Signed cross-track error: positive = car is LEFT of track -> steer RIGHT (+)
        rel_x, rel_z = self.x[i0] - x, self.z[i0] - z
        e_ct = rel_x * trx + rel_z * trz + float(lat_bias_m)

        # Signed heading error: angle from car heading (fx, fz) to track tangent (tfx, tfz)
        # Positive = track tangent is RIGHT of car nose -> steer RIGHT (+)
        h_dot = fx * tfx + fz * tfz
        h_cross = tfx * (-fz) + tfz * fx
        psi_err = float(np.arctan2(h_cross, h_dot))

        # Lookahead curvature feedforward scaled by measured end-to-end latency
        t_ff = max(0.20, self.latency_s + 0.09)
        i_ff = (i0 + int(np.clip(t_ff * max(v_kph, 30.0) / 3.6, 4, 24))) % self.n
        k_ff = float(self.kappa[i_ff])
        # Wheelbase ~2.8m; positive kappa curves right in our verified (x,z) frame
        delta_ff = float(np.arctan(2.8 * k_ff))

        # Tightened Stanley cross-track correction
        v_ms = max(v_kph / 3.6, 5.0)
        delta_ct = float(np.arctan2(3.6 * e_ct, v_ms + 5.0))

        # Exact nonlinear GT7 speed-sensitive steering compensation (per-car or default)
        ff_scale_eff = self._steer_scale_at(v_kph)
        base_ff = gt7_steer_scale(v_kph)
        fb_scale = 54000.0 * (base_ff / 310275.0) ** 0.55
        # Reserve >= 7,500 units of steering headroom for closed-loop feedback & oversteer countersteer
        steer_ff_raw = delta_ff * ff_scale_eff
        steer_ff = float(np.clip(steer_ff_raw, -24000.0, 24000.0))
        steer_fb = (1.10 * psi_err + delta_ct) * fb_scale

        # Yaw-rate oversteer damping: if rear is breaking loose (rear_slip > 0.10), damp yaw rate
        slip_stab = 0.0
        if rear_slip > 0.10 and v_kph > 55.0 and abs(yaw_rate) > 0.12:
            yaw_err = yaw_rate - (-v_ms * k_ff)
            slip_stab = float(np.clip(yaw_err * 10500.0, -9500.0, 9500.0))
        steer = int(np.clip(steer_ff + steer_fb + slip_stab, -31500, 31500))

        # 2. Predictive longitudinal tracking (dynamic latency lookahead + friction-circle Trail-Braking)
        look_brk = int(np.clip(self.latency_s * max(v_kph, 30.0) / 3.6, 3, 16))
        win = (i0 + np.arange(0, look_brk + 1)) % self.n
        v_tgt = float(self.v_opt[win].min())
        # Steering-saturation entry speed coupling: trim target speed if feedforward alone saturates
        if abs(steer_ff_raw) > 25000.0 and v_kph > 75.0:
            sat_ratio = min(1.0, (abs(steer_ff_raw) - 25000.0) / 15000.0)
            v_tgt *= (1.0 - 0.12 * sat_ratio)

        dv = v_kph - v_tgt
        if dv > 1.2:
            gas = 0
            brake = int(np.clip(135.0 + dv * 15.0, 135, 255))
            # Friction-circle Trail-Braking: when already turning in (high lateral demand),
            # smoothly bleed brake pressure so front tires retain cornering authority
            a_lat_req = (v_ms * v_ms) * abs(k_ff)
            a_lat_lim = max(8.0, 13.8 * self.mu * self.grip_scale)
            lat_frac = min(0.92, a_lat_req / a_lat_lim)
            if lat_frac > 0.55 and dv < 14.0:
                trail_mult = float(np.sqrt(max(0.25, 1.0 - 0.65 * (lat_frac ** 2))))
                brake = int(max(105, brake * trail_mult))
            # Closed-loop ABS modulation: ease brake slightly if front wheels lock up (>15% slip)
            if front_slip < -0.15 and v_kph > 55.0:
                brake = int(max(105, brake * 0.80))
            self._slip_int *= 0.85
        elif dv > 0.0:
            brake = 0
            gas = int(np.clip(215.0 - dv * 90.0, 90, 255))
        else:
            brake = 0
            gas = 255

        # Closed-loop PI slip-ratio traction control targeting optimal rear_slip ~ 0.055
        if gas > 0 and v_kph > 40.0:
            target_slip = 0.045 if self.mu < 0.84 else 0.060
            slip_err = max(0.0, float(rear_slip) - target_slip)
            if slip_err > 0.0:
                self._slip_int = min(0.45, self._slip_int + slip_err * 0.35)
            else:
                self._slip_int = max(0.0, self._slip_int - 0.04)
            cut = min(0.62, slip_err * 3.2 + self._slip_int)
            if front_slip > 0.12:
                cut = max(cut, min(0.45, (front_slip - 0.12) * 2.4))
            if cut > 0.02:
                gas = int(max(75, gas * (1.0 - cut)))
        else:
            self._slip_int *= 0.80

        # 3. Low/mid-speed (and wet-track) traction-circle throttle cap under heavy steering lock
        lock_thr = 19000 if self.mu < 0.84 else 26000
        v_cap_hi = 180.0 if self.mu < 0.84 else 140.0
        if gas > 0 and abs(steer) >= lock_thr and 55.0 < v_kph < v_cap_hi:
            lock_frac = min(1.0, (abs(steer) - lock_thr) / max(31500.0 - lock_thr, 1.0))
            g_cap = int(np.clip(255.0 * (1.0 - 0.42 * lock_frac) * min(1.0, self.mu), 105, 255))
            gas = min(gas, g_cap)

        info = {
            "s_m": float(self.s[i0]),
            "dist_err": dist_err,
            "v_tgt": v_tgt,
            "v_kph": float(v_kph),
            "mu": self.mu,
            "kappa": float(self.kappa[i0]),
        }
        return steer, gas, brake, info


def slipstream_adjust(traffic_mode, traffic_bias, v_kph, kappa, gas, brake, evade_m=0.0):
    """Maximize straight-line slipstream drafting and take aggressive full-throttle evasion lines.

    - On fast straights (v >= 185 kph, |kappa| < 0.0018):
      * 'approach' (far): hold tow behind lead car (lat_bias_m = 0.0) at full throttle to draft +15-25 kph.
      * close / 'pass' / 'follow' / 'alongside': pop out cleanly at full throttle to pass.
    - In corners / slower sections:
      * If an open passing corridor exists (evade_m != 0): swing onto the open evasion line at FULL gas
        (never slow down unnecessarily when we can carve cleanly around the car!).
      * Only cap throttle at 150 when directly behind with both sides blocked (evade_m == 0).
    """
    on_straight = (v_kph >= 185.0) and (abs(kappa) < 0.0018)
    ev = float(np.clip(evade_m, -3.8, 3.8))
    if traffic_mode == "clear" and abs(ev) < 0.05:
        return 0.0, gas
    if on_straight:
        if traffic_mode == "approach" and abs(ev) < 2.6:
            return 0.0, gas  # Stay tucked in the slipstream until close enough to pop out!
        bias_m = float(np.clip(traffic_bias * 0.08, -1.8, 1.8))
        return (ev if abs(ev) > abs(bias_m) else bias_m), gas
    # Corner / slower section: prioritize aggressive full-throttle evasion around slow/spun cars
    if abs(ev) >= 0.1:
        return ev, gas
    lat_b = float(np.clip(traffic_bias * 0.06, -1.2, 1.2))
    g_out = min(gas, 150) if (traffic_mode == "follow" and brake == 0) else gas
    return lat_b, g_out
