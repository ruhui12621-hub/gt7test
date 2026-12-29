import time
import unittest
from pathlib import Path

import numpy as np

from mpc_driver import MPCTrackDriver
from offline_sim import VehicleParams, simulate_lap


class TestMPCDriver(unittest.TestCase):
    def test_step_latency_under_2ms_and_correct_sign(self):
        # Straight track along +z with a right turn ahead
        s = np.arange(0, 500, dtype=np.float64)
        x = np.zeros_like(s)
        z = s.copy()
        kappa = np.where(s > 100, 0.006, 0.0)
        drv = MPCTrackDriver(s, x, z, kappa, v_top_kph=280.0, mu=0.95)

        # Car 2m to the LEFT of centerline (in +z frame, rx=-1, so x=+2m is LEFT -> steer RIGHT > 0)
        # Wait: tdx=0, tdz=1 -> tfx=0, tfz=1 -> trx=-1, trz=0 -> rel_x = 0 - x = -x -> e_y = (-x)*(-1) = +x
        steer, gas, brake, info = drv.step(2.0, 50.0, 0.0, 40.0, 144.0)
        self.assertGreater(steer, 0)  # Steers right back toward centerline

        # Benchmark 200 steps CPU time -> must be well under 2.0 ms/step
        t0 = time.perf_counter()
        for i in range(200):
            drv.step(0.5, float(50 + i), 0.0, 45.0, 162.0)
        ms_per_step = (time.perf_counter() - t0) * 1000.0 / 200.0
        self.assertLess(ms_per_step, 2.0)

    def test_second_straight_grip_filter_is_local_and_slip_limited(self):
        s = np.arange(5200, 6000, dtype=float)
        zeros = np.zeros_like(s)
        for pos, mu, slip, expected in (
            (5600, .92, .01, .997),
            (5400, .92, .01, .992),
            (5600, .84, .01, .992),
            (5600, .92, .09, .992),
        ):
            with self.subTest(pos=pos, mu=mu, slip=slip):
                drv = MPCTrackDriver(s, zeros, s, zeros, v_top_kph=318, mu=mu)
                drv.idx = pos - 5200
                drv._prev_delta = .04
                drv.step(0, pos, 0, 75, 270, mu=mu, yaw_rate=.12, front_slip=slip)
                self.assertAlmostEqual(drv._grip_hat, expected)

    def test_offline_lemans_simulation_r34(self):
        repo = Path(__file__).resolve().parent
        tmap = repo / "track_udp_r34_ilc.npz"
        prof = repo / "profiles" / "car_210_r34.json"
        if not tmap.exists() or not prof.exists():
            self.skipTest("R34 track map or profile not present")
        import json
        p = json.loads(prof.read_text(encoding="utf-8"))
        vp = VehicleParams.from_profile(prof)
        drv = MPCTrackDriver.from_npz(
            tmap,
            v_top_kph=vp.v_top_kph,
            mu=0.92,
            grip_scale=p["grip_scale"],
            brake_scale=p["brake_scale"],
            steer_v_knots=p["steer_v_knots"],
            steer_s_knots=p["steer_s_knots"],
            acc_v_knots=p["acc_v_knots"],
            acc_a_knots=p["acc_a_knots"],
            speed_caps=(),
            latency_s=vp.latency_s,
        )
        res = simulate_lap(drv, tmap, params=vp, dt=0.05, max_time_s=380.0)
        self.assertTrue(res["completed"])
        self.assertEqual(res["off_track_steps"], 0)
        self.assertLess(res["lap_time_s"], 275.0)

    def test_severe_oversteer_countersteers_and_cuts_throttle_to_zero(self):
        # Gentle left corner (kappa = -0.004) where the car is spinning wildly left (yaw_rate = +1.25, rear_slip = 0.35)
        s = np.arange(0, 500, dtype=np.float64)
        x = np.zeros_like(s)
        z = s.copy()
        kappa = np.full_like(s, -0.004)
        drv = MPCTrackDriver(s, x, z, kappa, v_top_kph=300.0, mu=0.95)
        # Prime _prev_steer at left turn-in, then inject severe left spinout
        drv.step(0.0, 50.0, 0.0, 25.0, 90.0)
        steer, gas, brake, _ = drv.step(0.0, 52.0, 0.0, 25.0, 90.0, front_slip=0.25, rear_slip=0.35, yaw_rate=1.25)
        self.assertGreater(steer, 0)   # Must countersteer RIGHT (+), overcoming left turn-in!
        self.assertEqual(gas, 0)       # Must cut throttle to 0 during severe spinout!

    def test_spatiotemporal_mpc_passes_open_side_respecting_blind_spot(self):
        s = np.arange(0, 600, dtype=np.float64)
        x = np.zeros_like(s)
        z = s.copy()
        kappa = np.zeros_like(s)
        drv = MPCTrackDriver(s, x, z, kappa, v_top_kph=310.0, mu=0.95)
        obs = {
            "active": True,
            "ds": 14.0,
            "dy": 0.2,
            "v_obs": 45.0,
            "a_obs": -2.0,
            "left_occ": True,
            "right_occ": False,
            "pass_side": 0,
        }
        steer, gas, brake, _ = drv.step(0.0, 50.0, 0.0, 68.0, 245.0, obstacles=obs)
        self.assertGreater(steer, 0)  # Left blind-spot occupied -> must steer RIGHT (+) into open corridor!

    def test_spatiotemporal_mpc_brakes_early_for_braking_rival_when_boxed_in(self):
        s = np.arange(0, 600, dtype=np.float64)
        x = np.zeros_like(s)
        z = s.copy()
        kappa = np.zeros_like(s)
        drv = MPCTrackDriver(s, x, z, kappa, v_top_kph=310.0, mu=0.95)
        # Straight track (v_opt wants 310 km/h), but rival 10m ahead is braking hard and both sides are occupied
        obs = {
            "active": True,
            "ds": 10.0,
            "dy": 0.0,
            "v_obs": 35.0,
            "a_obs": -8.0,
            "left_occ": True,
            "right_occ": True,
            "pass_side": 0,
        }
        _, gas, brake, info = drv.step(0.0, 50.0, 0.0, 65.0, 234.0, obstacles=obs)
        self.assertEqual(gas, 0)
        self.assertGreaterEqual(brake, 135)
        self.assertLess(info["v_tgt"], 220.0)


if __name__ == "__main__":
    unittest.main()
