import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from auto_ilc import ilc_update_from_samples, ilc_update_track_map, save_track_npz_atomic
from udp_driver import UDPTrackDriver, gt7_steer_scale
from udp_track import compute_slope_from_elevation, solve_min_time_profile


class TestAutoILC(unittest.TestCase):
    def test_raises_clean_segments_and_cuts_overshoot_segments(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            s = np.arange(0, 600, dtype=np.float64)
            x = s.copy()
            z = np.zeros_like(s)
            kappa = np.full_like(s, 0.005)
            mu0 = np.full_like(s, 0.95)
            tmap = td / "track.npz"
            np.savez(tmap, s=s, x=x, z=z, kappa=kappa, mu_map=mu0)

            # Synthesize a lap: 0..300m clean (z=0.3m), 300..550m overshoot (z=3.5m)
            sess = td / "sess"
            sess.mkdir()
            with (sess / "udp_60hz.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow([
                    "t", "s_m", "x", "z", "vx", "vz", "speed_kph", "yaw_rate",
                    "front_slip", "rear_slip", "steer", "gas", "brake", "lat_err",
                    "mu", "fuel_pct", "tire_wear", "wetness", "mpc_mode", "lap", "car_id",
                ])
                for i in range(0, 580, 5):
                    lat = 0.3 if i < 300 else 3.5
                    w.writerow([
                        i * 0.05, i, float(i), lat, 30, 0, 120.0, 0,
                        0.02, 0.02, 5000, 255, 0, lat,
                        0.92, 95.0, 0.0, 0.0, "clear", 1, 210,
                    ])

            out_npz = td / "track_opt.npz"
            res = ilc_update_track_map(tmap, sess, out_npz=out_npz)
            self.assertGreater(res["segments_up"], 0)
            self.assertGreater(res["segments_down"], 0)
            mu_new = np.load(out_npz)["mu_map"]
            # Clean zone (s=100m) increased; overshoot zone (s=420m) decreased
            self.assertGreater(mu_new[100], 0.95)
            self.assertLess(mu_new[420], 0.95)

    def test_3d_slope_and_steering_saturation_physics(self):
        s = np.arange(0, 800, dtype=np.float64)
        kappa = np.zeros_like(s)
        kappa[500:650] = 0.015  # tight corner at 500..650m
        y_down = np.linspace(40.0, 0.0, len(s))  # -5% downhill
        y_up = np.linspace(0.0, 40.0, len(s))    # +5% uphill
        sl_down = compute_slope_from_elevation(s, y_down)
        sl_up = compute_slope_from_elevation(s, y_up)

        v_down, _ = solve_min_time_profile(s, kappa, v_top_kph=300.0, slope=sl_down)
        v_up, _ = solve_min_time_profile(s, kappa, v_top_kph=300.0, slope=sl_up)
        # Downhill must start braking earlier (lower speed at 420m braking zone)
        self.assertLess(v_down[420], v_up[420] - 5.0)

        # Steering-saturation limit caps high-speed cornering speed where DualSense saturates
        kappa_fast = np.full_like(s, 0.0055)
        v_unlim, _ = solve_min_time_profile(s, kappa_fast, v_top_kph=300.0)
        v_sat, _ = solve_min_time_profile(
            s, kappa_fast, v_top_kph=300.0, steer_scale_fn=gt7_steer_scale, max_steer_cmd=25000.0
        )
        self.assertLess(v_sat[400], v_unlim[400] - 5.0)

    def test_in_memory_4signal_ilc_learns_3d_slope_and_hot_reloads(self):
        s = np.arange(0, 600, dtype=np.float64)
        x = s.copy()
        z = np.zeros_like(s)
        kappa = np.full_like(s, 0.004)
        mu0 = np.full_like(s, 0.95)
        # 0..200m clean, 200..400m steering-saturated understeer, 400..580m braking lockup
        samples = []
        for si in range(0, 590, 3):
            y_val = 20.0 - 0.05 * si  # -5% downhill
            if si < 200:
                samples.append((si, 0.4, 15000.0, -0.04, 0.04, 0.0, 180.0, y_val))
            elif si < 400:
                samples.append((si, 1.6, 30500.0, -0.05, 0.05, 0.0, 180.0, y_val))
            else:
                samples.append((si, 0.8, 18000.0, -0.25, 0.02, 220.0, 140.0, y_val))
        mu_new, y_new, slope_new, st = ilc_update_from_samples(s, mu0, samples)
        self.assertTrue(st["learned_3d_slope"])
        self.assertGreater(st["segments_up"], 0)
        self.assertGreater(st["segments_down"], 0)
        self.assertGreater(mu_new[80], 0.95)
        self.assertLess(mu_new[300], 0.95)
        self.assertLess(mu_new[490], 0.95)
        self.assertLess(float(np.median(slope_new)), -0.03)

        # Hot-reload into UDPTrackDriver
        drv = UDPTrackDriver(s, x, z, kappa, v_top_kph=280.0, mu_map=mu0)
        old_est = drv.lap_time_est
        drv.update_mu_map(mu_new, y=y_new, slope=slope_new)
        self.assertIsNotNone(drv.slope)
        self.assertNotEqual(round(drv.lap_time_est, 4), round(old_est, 4))

        with tempfile.TemporaryDirectory() as td:
            tmap = Path(td) / "t.npz"
            np.savez(tmap, s=s, x=x, z=z, kappa=kappa, mu_map=mu0)
            save_track_npz_atomic(tmap, mu_new, y=y_new, slope=slope_new)
            with np.load(tmap) as loaded:
                self.assertIn("y", loaded.files)
                self.assertIn("slope", loaded.files)


if __name__ == "__main__":
    unittest.main()
