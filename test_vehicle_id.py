import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from vehicle_id import identify_vehicle


class TestVehicleID(unittest.TestCase):
    def test_identify_from_60hz_csv(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            csv_path = td / "udp_60hz.csv"
            # Synthesize a 4000m lap segment with a known braking event + curves + fuel burn
            dt = 0.05
            n = 1600
            t = np.arange(n) * dt
            # Constant speed 180 kph = 50 m/s on circular arc kappa = 0.004 -> lat_a = 10 m/s^2
            v_kph = np.full(n, 180.0)
            brk = np.zeros(n)
            # Add a braking zone at samples 400..440 decelerating at ~8.5 m/s^2
            for i in range(400, 440):
                v_kph[i] = max(70.0, v_kph[i - 1] - 8.5 * dt * 3.6)
                brk[i] = 240.0
            v_kph[440:500] = v_kph[439]
            ds = (v_kph / 3.6) * dt
            s = np.cumsum(ds)
            yaw = 0.004 * s
            x = np.cumsum(ds * np.sin(yaw))
            z = np.cumsum(ds * np.cos(yaw))
            steer = np.full(n, -22000.0)
            fuel = 100.0 - (s / 13525.0) * 28.0

            with csv_path.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow([
                    "t", "s_m", "x", "z", "vx", "vz", "speed_kph", "yaw_rate",
                    "front_slip", "rear_slip", "steer", "gas", "brake", "lat_err",
                    "mu", "fuel_pct", "tire_wear", "wetness", "mpc_mode", "lap", "car_id",
                ])
                for i in range(n):
                    w.writerow([
                        t[i], s[i], x[i], z[i], 0, 0, v_kph[i], 0,
                        0, 0, steer[i], 255 if brk[i] == 0 else 0, brk[i], 0.5,
                        0.92, fuel[i], 0.1, 0.0, "clear", 1, 210,
                    ])

            out_json = td / "car_210.json"
            prof = identify_vehicle(td, out_json=out_json)
            self.assertTrue(out_json.exists())
            self.assertEqual(prof["car_id"], 210)
            self.assertAlmostEqual(prof["fuel_per_lap_fm1"], 28.0, delta=1.5)
            self.assertAlmostEqual(prof["brake_decel_med_ms2"], 8.5, delta=1.0)
            self.assertEqual(len(prof["steer_v_knots"]), len(prof["steer_s_knots"]))
            # Monotonic non-decreasing steering scale curve
            self.assertTrue(all(
                prof["steer_s_knots"][i] <= prof["steer_s_knots"][i + 1]
                for i in range(len(prof["steer_s_knots"]) - 1)
            ))


if __name__ == "__main__":
    unittest.main()
