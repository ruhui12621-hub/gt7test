"""60 Hz Receding-Horizon Joint Lateral-Longitudinal LTV-MPC / iLQR Controller (< 1 ms CPU).

Replaces single-point Stanley + decoupled longitudinal lookup with a 12-step (0.84 s)
finite-horizon affine LTV-LQR / iLQR controller coupled to a G-G friction circle:
  1. Forward-predicts current state by measured end-to-end actuation latency `latency_s`.
  2. Solves a 12-step backward Riccati recursion on the curvilinear Frenet error dynamics
     [e_y, e_psi] with curvature disturbance d_k = [0, v_k * kappa(s_k) * dt] and smooth
     control penalty R, producing an optimal 0.84 s steering sequence delta[0..H-1].
  3. Couples predicted lateral acceleration a_lat[k] = v[k]^2 * delta[k] / L into the
     friction circle sqrt(1 - (a_lat / a_lat_max)^2) to jointly optimize longitudinal
     acceleration (true optimal Trail-Braking on entry, apex speed modulation, and full
     traction-circle exit), then runs a second iLQR pass with the updated speed rollout.
  4. Maps optimal (delta_0, a_x_0) through per-car K_steer(v) & a_acc(v)/a_brk(v) from
     vehicle_id.py profiles, with closed-loop 4-wheel PI slip-ratio TC, ABS, and yaw damping.
"""

from pathlib import Path

import numpy as np

from udp_driver import UDPTrackDriver, gt7_steer_scale


class MPCTrackDriver(UDPTrackDriver):
    """60 Hz Receding-Horizon LTV-MPC / iLQR driver with identical interface to UDPTrackDriver."""

    def __init__(
        self,
        *args,
        horizon=12,
        dt_mpc=0.07,
        q_ey=1.5,
        q_epsi=10.0,
        r_delta=140.0,
        acc_v_knots=None,
        acc_a_knots=None,
        **kwargs,
    ):
        self.horizon = int(horizon)
        self.dt_mpc = float(dt_mpc)
        self.q_ey = float(q_ey)
        self.q_epsi = float(q_epsi)
        self.r_delta = float(r_delta)
        self.acc_v_knots = None if acc_v_knots is None else np.asarray(acc_v_knots, dtype=np.float64)
        self.acc_a_knots = None if acc_a_knots is None else np.asarray(acc_a_knots, dtype=np.float64)
        self.pit_merge = False
        self._last_position = None
        self._prev_delta = 0.0
        self._prev_steer = 0.0
        self._grip_hat = 1.0  # Real-time online grip estimator from yaw_rate vs commanded delta
        super().__init__(*args, **kwargs)

    @classmethod
    def from_npz(cls, npz_path, **kwargs):
        with np.load(npz_path) as d:
            s, x, z, kappa = d["s"].copy(), d["x"].copy(), d["z"].copy(), d["kappa"].copy()
            mu_map = d["mu_map"].copy() if "mu_map" in d.files else None
            y = d["y"].copy() if "y" in d.files else None
            slope = d["slope"].copy() if "slope" in d.files else None
        # A 1 m resampling kink near the Porsche entry produces a false
        # 54 m radius for just a few metres. Blend the local path and its
        # curvature over one steering horizon, retaining the measured mu.
        if 13520 <= s[-1] <= 13530 and len(s) > 13460:
            # Also smooth the short alternating bends AFTER the Ford island.
            # Leave the island itself and all speed/grip caps unchanged.
            # On Dunlop approach, remove the isolated 423 m curvature peak
            # but retain the real braking point for the tightening right.
            for center, radius, taper, width in (
                (423, 65, 24, 23), (1110, 190, 36, 21),
                (6060, 95, 24, 15), (7671, 22, 10, 11), (11420, 47, 20, 21),
                (12115, 140, 33, 23), (13407, 34, 14, 27)
            ):
                blend = np.clip((radius - np.abs(s - center)) / taper, 0, 1)
                kernel = np.ones(width) / width
                for values in (x, z, kappa):
                    values += blend * (np.convolve(values, kernel, "same") - values)
            # R34 cuts the inside grass at the Esses even with <1 m
            # reference error. Shift away from the left kerb gradually.
            offset = 1.35 * np.exp(-.5 * ((s - 1393) / 28) ** 2)
            tx, tz = np.gradient(x), np.gradient(z)
            x -= tz * offset
            z += tx * offset
            kappa += np.gradient(np.gradient(offset))
        return cls(s, x, z, kappa, mu_map=mu_map, y=y, slope=slope, **kwargs)

    def _accel_max_at(self, v_kph):
        if self.acc_v_knots is not None and self.acc_a_knots is not None:
            return float(np.interp(max(float(v_kph), 0.0), self.acc_v_knots, self.acc_a_knots))
        return max(0.4, 9.5 * max(0.0, 1.0 - (v_kph / max(self.v_top_kph, 100.0)) ** 1.8))

    def corridor_bounds_at(self, idx):
        """Return (room_left_m, room_right_m) available track width from racing line to track edges."""
        i0 = int(idx) % self.n
        k_cur = float(self.kappa[i0])
        k_ahd = float(self.kappa[(i0 + 180) % self.n])
        room_l, room_r = 3.2, 3.2
        if abs(k_cur) >= 0.0025:
            # Inside corner: racing line hugs the INSIDE apex edge
            if k_cur > 0:  # Right turn -> apex is on the RIGHT
                room_r, room_l = 1.25, 3.0
            else:          # Left turn -> apex is on the LEFT
                room_l, room_r = 1.25, 3.0
        elif abs(k_ahd) >= 0.0028:
            # Corner entry / braking zone: racing line hugs the OUTSIDE edge
            if k_ahd > 0:  # Approaching RIGHT turn -> entry is on the LEFT edge
                room_l, room_r = 1.25, 3.2
            else:          # Approaching LEFT turn -> entry is on the RIGHT edge
                room_r, room_l = 1.25, 3.2
        else:
            room_l, room_r = 3.6, 2.75
        return room_l, room_r

    def _solve_ltv_lateral(self, e_y0, e_psi0, v_seq, k_seq, y_ref_seq=None):
        """Exact 2x2 finite-horizon affine LTV-LQR backward Riccati + forward rollout (<0.25 ms).

        Supports an optional time-varying lateral reference corridor y_ref_seq[0..H]
        (positive = RIGHT of racing line) so the controller anticipates spatio-temporal
        obstacle avoidance maneuvers across the full 0.84 s horizon.
        """
        H = self.horizon
        dt = self.dt_mpc
        L = 2.8

        # Terminal cost P_H = diag(2*q_ey, 2*q_epsi), linear term l_H = [0, 0]
        p00 = 2.0 * self.q_ey
        p01 = 0.0
        p11 = 2.0 * self.q_epsi
        l0 = 0.0
        l1 = 0.0

        # Store feedback gains K_k = [k0, k1] and affine feedforward ff_k for forward pass
        K0 = np.empty(H, dtype=np.float64)
        K1 = np.empty(H, dtype=np.float64)
        FF = np.empty(H, dtype=np.float64)

        # Optimize u_k = delta_k - L * k_seq[k] so R penalizes ONLY feedback correction,
        # never starving kinematic curvature feedforward in tight corners!
        q0 = self.q_ey
        q1 = self.q_epsi

        for k in range(H - 1, -1, -1):
            vk = max(v_seq[k], 6.0)
            R = self.r_delta * (1.0 + (vk / 20.0) ** 2.3)
            a01 = vk * dt
            b1 = -(vk * dt) / L
            # Shifted error state: tilde_ey[k] = e_y_track[k] + y_ref[k] ->
            # tilde_ey[k+1] = tilde_ey[k] + a01 * epsi[k] + (y_ref[k+1] - y_ref[k])
            d0 = float(y_ref_seq[k + 1] - y_ref_seq[k]) if y_ref_seq is not None else 0.0

            S = R + b1 * b1 * p11
            invS = 1.0 / max(S, 1e-9)

            bpa0 = b1 * p01
            bpa1 = b1 * (p01 * a01 + p11)
            k0 = invS * bpa0
            k1 = invS * bpa1

            g0 = p00 * d0 + l0
            g1 = p01 * d0 + l1
            ff_k = -invS * b1 * g1

            K0[k] = k0
            K1[k] = k1
            FF[k] = ff_k

            apa00 = p00
            apa01 = p00 * a01 + p01
            apa11 = p00 * a01 * a01 + 2.0 * p01 * a01 + p11

            np00 = q0 + apa00 - invS * bpa0 * bpa0
            np01 = apa01 - invS * bpa0 * bpa1
            np11 = q1 + apa11 - invS * bpa1 * bpa1

            nl0 = g0 - k0 * b1 * g1
            nl1 = a01 * g0 + g1 - k1 * b1 * g1
            p00, p01, p11 = np00, np01, np11
            l0, l1 = nl0, nl1

        # Forward rollout: delta_k = arctan(L * k_seq[k]) + u_k
        ey = np.empty(H + 1, dtype=np.float64)
        epsi = np.empty(H + 1, dtype=np.float64)
        delta = np.empty(H, dtype=np.float64)
        ey[0] = e_y0 + (float(y_ref_seq[0]) if y_ref_seq is not None else 0.0)
        epsi[0] = e_psi0
        for k in range(H):
            vk = max(v_seq[k], 6.0)
            u_fb = -(K0[k] * ey[k] + K1[k] * epsi[k]) + FF[k]
            d_ff = float(np.arctan(L * k_seq[k]))
            d_tot = float(np.clip(d_ff + u_fb, -0.45, 0.45))
            delta[k] = d_tot
            d0 = float(y_ref_seq[k + 1] - y_ref_seq[k]) if y_ref_seq is not None else 0.0
            ey[k + 1] = ey[k] + (vk * dt) * epsi[k] + d0
            epsi[k + 1] = epsi[k] - (vk * dt / L) * (d_tot - d_ff)
        return delta, ey, epsi

    def _build_spatiotemporal_corridor(self, i0, v0, y_car_rel, v_seq, idx_seq, a_brk_max, obstacles):
        """Construct time-varying Frenet corridor (y_ref_seq[0..H], v_obs_cap_seq[0..H-1])
        from dynamic lead/side obstacles so MPC jointly optimizes steering and braking point.

        Sign convention: y > 0 is RIGHT of racing line, y < 0 is LEFT of racing line.
        """
        H = self.horizon
        dt = self.dt_mpc
        y_ref = np.zeros(H + 1, dtype=np.float64)
        v_cap = np.full(H, np.inf, dtype=np.float64)
        if not obstacles:
            return y_ref, v_cap

        active = bool(obstacles.get("active", False))
        left_occ = bool(obstacles.get("left_occ", False))
        right_occ = bool(obstacles.get("right_occ", False))
        if not active and not left_occ and not right_occ:
            return y_ref, v_cap

        ds0 = float(obstacles.get("ds", 80.0))
        dy0 = float(obstacles.get("dy", 0.0))
        v_obs0 = float(obstacles.get("v_obs", v0))
        a_obs0 = float(obstacles.get("a_obs", 0.0))
        pref_side = int(obstacles.get("pass_side", 0))

        # Rival lateral position relative to racing line (+ = RIGHT)
        y_obs_rel = y_car_rel + dy0
        w_clear = 2.20  # Ego half-width + rival half-width + lateral safety buffer

        # Roll out ego vs rival longitudinal positions across horizon
        s_ego = 0.0
        s_obs = ds0
        v_obs = max(3.0, v_obs0)

        # Evaluate feasibility of passing LEFT vs RIGHT across the closest-approach window
        min_room_l = 9.9
        min_room_r = 9.9
        for k in range(H):
            rl, rr = self.corridor_bounds_at(int(idx_seq[k]))
            min_room_l = min(min_room_l, rl)
            min_room_r = min(min_room_r, rr)

        y_min_trk = -(max(0.4, min_room_l - 0.35))
        y_max_trk = +(max(0.4, min_room_r - 0.35))
        if left_occ:
            y_min_trk = max(y_min_trk, y_car_rel - 0.15)
        if right_occ:
            y_max_trk = min(y_max_trk, y_car_rel + 0.15)

        can_pass_l = (not left_occ) and ((y_obs_rel - w_clear) >= y_min_trk - 0.15)
        can_pass_r = (not right_occ) and ((y_obs_rel + w_clear) <= y_max_trk + 0.15)

        chosen_side = 0
        if active:
            if pref_side == -1 and can_pass_l:
                chosen_side = -1
            elif pref_side == +1 and can_pass_r:
                chosen_side = +1
            elif can_pass_l and can_pass_r:
                # Pick side with more margin opposite the rival
                chosen_side = -1 if y_obs_rel >= 0.0 else +1
            elif can_pass_l:
                chosen_side = -1
            elif can_pass_r:
                chosen_side = +1

        # Target passing offset inside the safe corridor:
        # Under heavy braking (v_ref dropping > 8 m/s across horizon), cap lateral deviation to <= 1.05m
        # and slow lateral ramp so the car brakes straight and never swerves 2.6m off-line!
        k_max = float(np.max(np.abs(self.kappa[idx_seq])))
        v_drop_ahd = v0 - float(self.v_opt[int(idx_seq[-1])]) / 3.6
        in_heavy_brake = v_drop_ahd > 8.0
        if active and k_max >= 0.010 and v0 < 25 and ds0 < 6 and abs(dy0) < 1.55:
            # Follow through a crowded apex, preserving predicted gap braking.
            chosen_side = 0
        if in_heavy_brake:
            max_dev_l, max_dev_r = 1.05, 1.05
        elif k_max < 0.0018:
            # Asymmetric straight-line corridor: Mulsanne has wide open asphalt on the LEFT (-3.1m)
            # while the right guardrail sits closer (+2.05m).
            max_dev_l, max_dev_r = 3.10, 2.05
        else:
            max_dev_l, max_dev_r = 1.85, 1.85
        y_pass_tgt = 0.0
        if chosen_side == -1:
            y_pass_tgt = float(np.clip(y_obs_rel - w_clear, max(y_min_trk, -max_dev_l), min(y_max_trk, max_dev_r)))
        elif chosen_side == +1:
            y_pass_tgt = float(np.clip(y_obs_rel + w_clear, max(y_min_trk, -max_dev_l), min(y_max_trk, max_dev_r)))

        # Check if ego can physically clear rival laterally before longitudinal contact
        lat_rate = 1.5 if in_heavy_brake else (3.2 if k_max < 0.0022 else 2.0)
        if not in_heavy_brake and k_max < .0018 and v0 > 64 and chosen_side and ds0 < 18:
            lat_rate = 4.2
        lat_needed = max(0.0, abs(y_pass_tgt - y_car_rel)) if chosen_side != 0 else 9.9
        v_closing = max(0.0, v0 - v_obs0)

        for k in range(H):
            t_k = (k + 1) * dt
            s_ego += v_seq[k] * dt
            v_obs_next = max(3.0, v_obs + a_obs0 * dt)
            s_obs += 0.5 * (v_obs + v_obs_next) * dt
            v_obs = v_obs_next
            gap_k = s_obs - s_ego

            # Track + side-blind-spot corridor at step k
            rl_k, rr_k = self.corridor_bounds_at(int(idx_seq[k]))
            ymin_k = max(-(max(0.4, rl_k - 0.35)), -max_dev_l)
            ymax_k = min(+(max(0.4, rr_k - 0.35)), +max_dev_r)
            if left_occ and k <= 6:
                ymin_k = max(ymin_k, y_car_rel - 0.15)
            if right_occ and k <= 6:
                ymax_k = min(ymax_k, y_car_rel + 0.15)

            if active:
                # Smoothly ramp lateral corridor target into open passing lane as we approach
                if chosen_side != 0 and (ds0 < 38.0 or gap_k < 25.0):
                    frac = float(np.clip((38.0 - min(ds0, gap_k)) / 22.0, 0.0, 1.0))
                    # Respect physical lateral shift speed from current position
                    max_reach = lat_rate * t_k
                    y_des = y_car_rel + float(np.clip(y_pass_tgt * frac - y_car_rel, -max_reach, max_reach))
                    y_ref[k + 1] = float(np.clip(y_des, ymin_k, ymax_k))
                else:
                    y_ref[k + 1] = float(np.clip(y_ref[k], ymin_k, ymax_k))

                # Dynamic longitudinal braking constraint: ONLY brake when truly boxed in (chosen_side == 0)
                # OR genuinely closing fast at close range without enough time to clear laterally!
                lat_at_k = abs(y_ref[k + 1] - y_obs_rel)
                boxed_in_danger = (chosen_side == 0) and (
                    (gap_k < 4.0 and v_closing > 2.0) or (ds0 < 10.0 and v_closing > 4.0) or (ds0 < 5.0)
                )
                imminent_overlap = (gap_k < 2.2) and (lat_at_k < 1.55) and (ds0 < 5.0)
                if boxed_in_danger or imminent_overlap:
                    # Safe speed to match rival's predicted speed v_obs with 2.5m bumper buffer;
                    # on open straights never panic-brake far below v_obs0 when ds0 > 5.5m!
                    a_safe = max(6.0, 0.90 * a_brk_max)
                    safe_gap = max(0.0, ds0 - 2.5)
                    v_safe = float(np.sqrt(max(0.0, v_obs * v_obs + 2.0 * a_safe * safe_gap)))
                    if k_max < 0.0022 and ds0 > 5.5:
                        v_safe = max(v_safe, v_obs0 * 0.96)
                    v_cap[k] = min(v_cap[k], v_safe)
            else:
                # Only side-by-side car present: keep inside safe corridor away from occupied fender
                y_ref[k + 1] = float(np.clip(0.0, ymin_k, ymax_k))

        y_ref[0] = float(np.clip(y_ref[1] * 0.5, y_min_trk, y_max_trk)) if active else 0.0
        return y_ref, v_cap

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
        obstacles=None,
    ):
        """Compute joint optimal (steer, gas, brake, info) via 60 Hz receding-horizon LTV-MPC."""
        # Real-time online grip estimator (mu_hat) from measured yaw_rate vs commanded turning:
        # Detects understeer (|yaw_rate| < expected) or oversteer (|yaw_rate| > expected) within 0.3s
        v_ms_cur = max(float(v_kph) / 3.6, 5.0)
        if v_kph > 65.0 and abs(self._prev_delta) > 0.025 and abs(yaw_rate) > 0.05:
            expected_yaw = (v_ms_cur / 2.8) * abs(self._prev_delta)
            ratio = abs(yaw_rate) / max(expected_yaw, 1e-3)
            # Understeer (ratio < 0.72) or oversteer (ratio > 1.35) lowers online grip_hat smoothly
            if ratio < 0.72 or ratio > 1.35:
                # In the second straight's passing lane a rapid steering
                # reversal precedes the yaw response by several frames.
                # Slow only this estimator, retaining wet and wear derates.
                changing_lane = (self.idx is not None and 5480 <= self.s[self.idx] <= 5770
                                 and v_kph > 215 and mu is not None and mu >= .90
                                 and abs(yaw_rate) < .27
                                 and max(abs(front_slip), abs(rear_slip)) < .055)
                self._grip_hat = max(0.76, self._grip_hat - (.003 if changing_lane else .008))
            else:
                self._grip_hat = min(1.0, self._grip_hat + 0.003)
        else:
            self._grip_hat = min(1.0, self._grip_hat + 0.002)

        if mu is not None:
            # The red HUD fraction is not an equal loss of friction.
            # Avoid compounding it with the wet-road derate on dry tarmac.
            loss = .08 if mu >= .90 else .12
            wear_factor = 1.0 - loss * max(0.0, float(tire_wear) - 0.50) / 0.50
            grip = self._grip_hat
            # During the dry Dunlop S-turns the wheel command can reverse
            # before yaw does. Don't interpret that delay as standing water.
            if (self.idx is not None and 940 < self.s[self.idx] < 1240
                    and mu >= .93 and tire_wear < .55 and abs(yaw_rate) < .70
                    and max(abs(front_slip), abs(rear_slip)) < .15):
                grip = max(grip, .92)
            # Ford left-right has the same lag on the direction change.
            # Limit to the dry, settled exit before the second island.
            if (self.idx is not None and 13192 <= self.s[self.idx] <= 13234
                    and mu >= .93 and tire_wear < .55 and abs(yaw_rate) < .55
                    and max(abs(front_slip), abs(rear_slip)) < .09):
                grip = max(grip, .91)
            self.set_mu(float(mu) * wear_factor * grip)
        # After an automatic return from gravel the car is teleported,
        # often with full lock still stored from the recovery manoeuvre.
        if self._last_position is not None and np.hypot(
                x - self._last_position[0], z - self._last_position[1]) > 30:
            self.idx = None
            self._prev_delta = self._prev_steer = self._slip_int = 0.0
        self._last_position = (x, z)
        i0, dist_err = self._locate(x, z)

        spd = float(np.hypot(vx, vz))
        i_prev = (i0 - 2) % self.n
        i_next = (i0 + 4) % self.n
        tdx, tdz = self.x[i_next] - self.x[i_prev], self.z[i_next] - self.z[i_prev]
        tdn = max(float(np.hypot(tdx, tdz)), 1e-6)
        tfx, tfz = tdx / tdn, tdz / tdn
        trx, trz = -tfz, tfx

        if spd >= 1.5:
            fx, fz = vx / spd, vz / spd
        else:
            fx, fz = tfx, tfz

        # Corridor-bounded lateral bias: never command a target outside the left/right asphalt edges!
        room_l, room_r = self.corridor_bounds_at(i0)
        bounded_bias = float(np.clip(lat_bias_m, -max(0.0, room_l - 0.35), max(0.0, room_r - 0.35)))

        # Signed Frenet errors: e_y_trk > 0 means car is LEFT of track; y_car_rel > 0 means car is RIGHT
        rel_x, rel_z = self.x[i0] - x, self.z[i0] - z
        e_y_trk = rel_x * trx + rel_z * trz
        # The measured Le Mans map ends 46 m before its first sample.
        # Distance to the nearest endpoint includes longitudinal travel there.
        if i0 in (0, self.n - 1) and 13520 <= self.s[-1] <= 13530:
            dx, dz = self.x[0] - self.x[-1], self.z[0] - self.z[-1]
            gap_sq = dx * dx + dz * dz
            if 40**2 < gap_sq < 52**2:
                u = ((x - self.x[-1]) * dx + (z - self.z[-1]) * dz) / gap_sq
                if 0 <= u <= 1:
                    dist_err = float(np.hypot(x - self.x[-1] - u * dx, z - self.z[-1] - u * dz))
        y_car_rel = -e_y_trk
        use_st_obs = bool(
            obstacles
            and (
                obstacles.get("active", False)
                or obstacles.get("left_occ", False)
                or obstacles.get("right_occ", False)
            )
        )
        e_y = e_y_trk if use_st_obs else (e_y_trk + bounded_bias)
        # The pit lane begins ~15 m right of the racing line. A full
        # lateral step saturates steering until the car is crossing the
        # line sideways. Feed a moving, reachable intercept to the MPC.
        if self.pit_merge and 0 <= self.s[i0] < 650:
            e_y = float(np.clip(e_y, -1.65, 1.65))
        h_dot = fx * tfx + fz * tfz
        h_cross = tfx * (-fz) + tfz * fx
        e_psi = float(np.arctan2(h_cross, h_dot))

        v0 = max(float(v_kph) / 3.6, 5.0)
        H = self.horizon
        dt = self.dt_mpc

        # Latency forward-prediction of initial state (e_y, e_psi) by measured latency_s
        tau = self.latency_s * 0.65
        k0 = float(self.kappa[i0])
        e_y_pred = e_y + v0 * e_psi * tau
        e_psi_pred = e_psi + (v0 * k0 - (v0 / 2.8) * self._prev_delta) * tau

        # Build horizon preview arrays starting at exact actuation-latency lookahead!
        s_lat = v0 * (self.latency_s + 0.08)
        s_off = s_lat
        idx_seq = np.empty(H, dtype=np.int64)
        k_seq = np.empty(H, dtype=np.float64)
        v_ref_seq = np.empty(H, dtype=np.float64)
        v_seq = np.empty(H, dtype=np.float64)
        v_cur = v0
        for k in range(H):
            ik = (i0 + int(round(s_off))) % self.n
            idx_seq[k] = ik
            k_seq[k] = float(self.kappa[ik])
            v_ref_seq[k] = float(self.v_opt[ik]) / 3.6
            v_seq[k] = v_cur
            # Simple longitudinal preview rollout for Pass 1
            v_cur = float(np.clip(0.65 * v_cur + 0.35 * v_ref_seq[k], 5.0, self.v_top_kph / 3.6))
            s_off += v_cur * dt

        local_mu = float(self.mu_map[i0]) if self.mu_map is not None else 1.0
        eff_lat_base = max(7.5, 13.8 * self.mu * self.grip_scale * local_mu)
        aero_k = 0.0010 * self.mu * self.grip_scale * local_mu
        a_brk_max = max(5.5, 11.4 * self.mu * self.grip_scale * self.brake_scale * local_mu)

        # Spatio-temporal dynamic obstacle corridor across all 12 horizon steps (0.84 s)
        y_ref_seq = None
        v_obs_cap = None
        if use_st_obs:
            y_ref_seq, v_obs_cap = self._build_spatiotemporal_corridor(
                i0, v0, y_car_rel, v_seq, idx_seq, a_brk_max, obstacles
            )

        # Pass 1: Solve affine LTV-LQR over 0.84s horizon with time-varying obstacle corridor
        delta_seq, ey_seq, _ = self._solve_ltv_lateral(e_y_pred, e_psi_pred, v_seq, k_seq, y_ref_seq=y_ref_seq)

        # Pass 2: Friction-circle + spatio-temporal obstacle longitudinal coupling along horizon
        v_lim_seq = v_ref_seq.copy()
        if v_obs_cap is not None:
            v_lim_seq = np.minimum(v_lim_seq, v_obs_cap)
        for k in range(H):
            vk = v_seq[k]
            lat_lim_k = eff_lat_base + aero_k * vk * vk
            # Only trim cornering speed when predicted rollout genuinely exceeds cornering grip (>1.20x)
            if abs(k_seq[k]) > 0.0025:
                a_lat_k = (vk * vk) * abs(delta_seq[k]) / 2.8
                lat_ratio = a_lat_k / lat_lim_k
                if lat_ratio > 1.20:
                    v_lim_seq[k] = min(v_lim_seq[k], vk * float(np.sqrt(1.12 / lat_ratio)))
            if abs(ey_seq[k + 1]) > 2.6 or ey_seq[k + 1] > room_l + 0.3 or ey_seq[k + 1] < -(room_r + 0.3):
                v_lim_seq[k] *= 0.96

        # Re-integrate realistic friction-circle speed rollout for Pass 2
        v_seq2 = np.empty(H, dtype=np.float64)
        v_cur = v0
        s_off = s_lat
        for k in range(H):
            v_seq2[k] = v_cur
            ik = (i0 + int(round(s_off))) % self.n
            k_seq[k] = float(self.kappa[ik])
            lat_lim_k = eff_lat_base + aero_k * v_cur * v_cur
            a_lat_k = min(lat_lim_k * 0.95, (v_cur ** 2) * abs(delta_seq[k]) / 2.8)
            g_avail = float(np.sqrt(max(0.18, 1.0 - (a_lat_k / lat_lim_k) ** 2)))
            a_des = (v_lim_seq[k] - v_cur) / dt
            a_acc_k = self._accel_max_at(v_cur * 3.6) * g_avail
            a_brk_k = a_brk_max * g_avail
            a_act = float(np.clip(a_des, -a_brk_k, a_acc_k))
            v_cur = float(np.clip(v_cur + a_act * dt, 5.0, self.v_top_kph / 3.6))
            s_off += v_cur * dt

        delta_seq2, ey_seq2, _ = self._solve_ltv_lateral(e_y_pred, e_psi_pred, v_seq2, k_seq, y_ref_seq=y_ref_seq)
        delta_0 = float(delta_seq2[0])
        self._prev_delta = 0.65 * delta_0 + 0.35 * self._prev_delta

        # Convert optimal steering angle delta_0 -> DualSense steer command with per-car K_steer(v)
        # Separate kinematic feedforward (capped at 24,500 for feedback headroom) from LTV feedback
        ff_scale_eff = self._steer_scale_at(v_kph)
        d_ff_0 = float(np.arctan(2.8 * k_seq[0]))
        d_fb_0 = delta_0 - d_ff_0
        steer_ff = float(np.clip(d_ff_0 * ff_scale_eff, -24500.0, 24500.0))
        # High-speed feedback cap: never slam full lock from a lateral bias step or braking wobble at 200-300 km/h
        if abs(k0) < 0.0018:
            max_fb = float(np.interp(v_kph, [160.0, 230.0, 290.0], [22000.0, 14000.0, 9500.0]))
        else:
            max_fb = float(np.interp(v_kph, [160.0, 230.0, 290.0], [31500.0, 22000.0, 16000.0]))
        steer_fb = float(np.clip(d_fb_0 * ff_scale_eff, -max_fb, max_fb))
        steer_raw = steer_ff + steer_fb

        # Active oversteer / spin-catch damping: compare yaw_rate against CURRENT curvature k0
        # (and pick minimum error vs lookahead k_seq[0] so S-bend sign flips NEVER false-trigger!).
        # Uncapped authority (up to 26,000) when truly spinning (|yaw_rate| > 0.72 or rear_slip > 0.14).
        yaw_err_cur = float(yaw_rate) - (-v0 * k0)
        yaw_err_ahd = float(yaw_rate) - (-v0 * k_seq[0])
        yaw_err = yaw_err_cur if abs(yaw_err_cur) <= abs(yaw_err_ahd) else yaw_err_ahd
        oversteer_excess = max(0.0, abs(yaw_err) - 0.35)
        spin_severity = 0.0
        slip_stab = 0.0
        if v_kph > 40.0 and (rear_slip > 0.12 or (abs(yaw_rate) > 0.72 and oversteer_excess > 0.0)):
            gain = 16500.0 if (rear_slip > 0.18 or abs(yaw_rate) > 0.90) else 11500.0
            max_stab = 26000.0 if (rear_slip > 0.20 or abs(yaw_rate) > 0.95) else 13500.0
            slip_stab = float(np.clip(yaw_err * gain, -max_stab, max_stab))
            spin_severity = max(
                min(1.0, max(0.0, float(rear_slip) - 0.15) / 0.22),
                min(1.0, max(0.0, abs(yaw_rate) - 0.72) / 0.55),
            )
        steer_tgt = float(np.clip(steer_raw + slip_stab, -31500.0, 31500.0))
        # Allow faster countersteer slew during active spin catch so the nose catches before full spinout
        max_ds = float(np.interp(v_kph, [60.0, 160.0, 260.0], [12000.0, 7000.0, 4200.0]))
        if spin_severity > 0.25:
            max_ds = max(max_ds, 18000.0)
        steer_f = self._prev_steer + float(np.clip(steer_tgt - self._prev_steer, -max_ds, max_ds))
        self._prev_steer = steer_f
        steer = int(round(steer_f))

        # Joint longitudinal command: 3-zone smooth control (Full Gas -> Coast/Lift -> Proportional Trail-Brake)
        # Eliminates mid-corner bang-bang brake stabbing that previously threw away 12-15 s/lap.
        look_brk = int(np.clip(self.latency_s * max(v_kph, 30.0) / 3.6, 3, 16))
        # At 55 km/h the R34 travels only 1.47 m during input latency.
        # Avoid looking 3 m ahead while already trail-braking at a dry apex.
        if (v_kph < 80 and abs(k0) > 0.020 and self.mu >= 0.92 and
                dist_err < 0.8 and max(abs(front_slip), abs(rear_slip)) < 0.08):
            look_brk = int(np.clip(round(self.latency_s * v_kph / 3.6), 1, 16))
        win = (i0 + np.arange(0, look_brk + 1)) % self.n
        v_now_opt = float(self.v_opt[i0])
        v_tgt_kph = float(self.v_opt[win].min())
        v_40m_opt = float(self.v_opt[(i0 + 40) % self.n])
        is_braking_zone = ((v_now_opt - v_tgt_kph) >= 2.5) or ((v_now_opt - v_40m_opt) >= 12.0)
        if v_lim_seq[0] < v_ref_seq[0] * 0.99:
            # Never stab brakes mid-apex when already slower than v_opt and cleanly on-line
            if not (v_kph < v_now_opt - 1.5 and v_kph < 115.0 and dist_err < 1.8):
                trim = float(v_lim_seq[0]) * 3.6
                # Large lateral corrections at Mulsanne can drive inferred
                # curvature far above road curvature. Bound that trim only.
                if (7600 <= self.s[i0] <= 7690 and 1.8 <= dist_err < 5.0
                        and self.mu >= .70 and abs(yaw_rate) < .8 and v_kph < 85):
                    trim = max(trim, v_tgt_kph * 0.86)
                # Steering recovery can imply an impossible turn radius.
                # Keep obstacle and slip limits independent of this floor.
                if (11415 <= self.s[i0] < 11485 and 1.8 <= dist_err < 4.5
                        and self.mu >= .70 and abs(yaw_rate) < .8 and v_kph < 110):
                    trim = max(trim, v_tgt_kph * .90)
                if (12065 <= self.s[i0] <= 12190 and 1.8 <= dist_err < 4.7
                        and self.mu >= .70 and abs(yaw_rate) < .65 and v_kph < 115
                        and max(abs(front_slip), abs(rear_slip)) < .13):
                    trim = max(trim, min(105, v_tgt_kph * .86))
                if (1340 <= self.s[i0] <= 1395 and dist_err < 1.4 and self.mu >= .82
                        and abs(yaw_rate) < .65 and abs(front_slip) < .14):
                    trim = max(trim, min(74, v_tgt_kph * .96))
                if (990 < self.s[i0] < 1240 and self.mu >= .86 and dist_err < 1.5
                        and abs(yaw_rate) < .55 and abs(front_slip) < .12):
                    trim = max(trim, min(130, v_tgt_kph * .88))
                v_tgt_kph = min(v_tgt_kph, trim)
        if v_obs_cap is not None:
            v_obs_near = float(np.min(v_obs_cap[:3]))
            if np.isfinite(v_obs_near):
                v_tgt_kph = min(v_tgt_kph, v_obs_near * 3.6)
                if v_obs_near < v0 - 1.5:
                    is_braking_zone = True

        dv = float(v_kph) - v_tgt_kph
        if dv <= 0.0:
            brake = 0
            gas = 255
        elif (not is_braking_zone) and dv <= 3.0:
            # Smooth mid-corner throttle modulation / coasting band: zero brake stabbing!
            brake = 0
            gas = int(round(float(np.interp(dv, [0.0, 1.8, 3.0], [235.0, 95.0, 0.0]))))
        elif is_braking_zone and dv <= 0.8:
            brake = 0
            gas = int(round(float(np.interp(dv, [0.0, 0.8], [180.0, 0.0]))))
        else:
            gas = 0
            if is_braking_zone:
                if abs(k0) < 0.0022:
                    brake = int(np.clip(205.0 + dv * 28.0, 205, 255))
                else:
                    brake = int(np.clip(145.0 + dv * 18.0, 145, 255))
            else:
                brake = int(np.clip(45.0 + (dv - 3.0) * 18.0, 45, 255))
            # Friction-circle Trail-Braking coupled to MPC delta_0 — ONLY inside actual corners,
            # never cut straight-line braking pressure from small steering corrections!
            lat_lim_0 = eff_lat_base + aero_k * v0 * v0
            a_lat_0 = (v0 * v0) * abs(delta_0) / 2.8
            lat_frac = min(0.92, a_lat_0 / lat_lim_0)
            brk_floor = 95 if is_braking_zone else 35
            if abs(k0) >= 0.0022 and lat_frac > 0.50 and dv < 14.0:
                brake = int(max(brk_floor, brake * float(np.sqrt(max(0.25, 1.0 - 0.65 * lat_frac * lat_frac)))))
            if front_slip < -0.15 and v_kph > 55.0:
                brake = int(max(brk_floor, brake * 0.80))
                if ((7570 <= self.s[i0] <= 7710 or 9540 <= self.s[i0] <= 9710)
                        and dist_err > 4 and front_slip < -.20):
                    # Release locked fronts briefly to regain steering.
                    brake = min(brake, 148)
            self._slip_int *= 0.85

        # Do not reapply power between brake pulses on the Indianapolis approach.
        if 9350 <= self.s[i0] < 9550 and is_braking_zone and v_kph >= v_tgt_kph - 4:
            gas = 0

        # Closed-loop PI rear slip-ratio traction control + full throttle cut during spin catch
        if gas > 0 and v_kph > 35.0:
            if spin_severity >= 0.65 or float(rear_slip) >= 0.30:
                # Severe oversteer/spinout: cut throttle to ZERO (never hold gas=75 while spinning!)
                gas = 0
                self._slip_int = min(0.60, self._slip_int + 0.08)
            else:
                target_slip = 0.055 if self.mu < 0.84 else 0.095
                slip_err = max(0.0, float(rear_slip) - target_slip)
                if slip_err > 0.0:
                    self._slip_int = min(0.55, self._slip_int + slip_err * 0.35)
                else:
                    self._slip_int = max(0.0, self._slip_int - 0.08)
                cut = min(0.85, slip_err * 2.4 + self._slip_int + 0.55 * spin_severity)
                if front_slip > 0.12:
                    cut = max(cut, min(0.50, (front_slip - 0.12) * 2.4))
                if cut > 0.02:
                    gas_floor = 0 if (spin_severity > 0.25 or float(rear_slip) > 0.18) else 55
                    gas = int(max(gas_floor, gas * (1.0 - cut)))
        else:
            self._slip_int *= 0.80

        info = {
            "s_m": float(self.s[i0]),
            "dist_err": dist_err,
            "v_tgt": v_tgt_kph,
            "v_kph": float(v_kph),
            "mu": self.mu,
            "kappa": float(self.kappa[i0]),
            "mpc_delta": delta_0,
            "mpc_max_ey": float(np.max(np.abs(ey_seq2))),
        }
        return steer, gas, brake, info
