import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from auto_ilc import ilc_update_track_map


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


if __name__ == "__main__":
    unittest.main()
