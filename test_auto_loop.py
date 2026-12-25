import tempfile
import unittest
from pathlib import Path

import numpy as np

from auto_loop import offline_digital_twin_ilc


class TestAutoLoop(unittest.TestCase):
    def test_offline_digital_twin_ilc_converges_on_synthetic_oval(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            # Build a smooth 1,570m circular track (R = 250m) curving right (positive kappa in udp_driver)
            n = 1570
            s = np.arange(n, dtype=np.float64)
            theta = s / 250.0
            x = -250.0 * np.sin(theta)
            z = 250.0 * np.cos(theta)
            kappa = np.full(n, -1.0 / 250.0)
            tmap = td / "oval.npz"
            np.savez(tmap, s=s, x=x, z=z, kappa=kappa, mu_map=np.full(n, 0.88))

            prof = td / "car.json"
            prof.write_text(
                '{"car_id": 210, "v_top_kph": 190.0, "brake_scale": 0.9, "grip_scale": 0.96, "latency_s": 0.12}',
                encoding="utf-8",
            )
            out_npz = td / "oval_opt.npz"
            res = offline_digital_twin_ilc(tmap, prof, out_npz, rounds=4, dt=0.05)
            self.assertTrue(out_npz.exists())
            self.assertGreaterEqual(res["rounds_run"], 1)
            self.assertIsNotNone(res["best_sim_lap_s"])
            self.assertLess(res["best_sim_lap_s"], 120.0)


if __name__ == "__main__":
    unittest.main()
