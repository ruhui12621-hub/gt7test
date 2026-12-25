import tempfile
import unittest
from pathlib import Path

import numpy as np

from auto_loop import offline_digital_twin_ilc


class TestAutoLoop(unittest.TestCase):
    def test_offline_digital_twin_ilc_runs_and_updates_map(self):
        repo = Path(__file__).resolve().parent
        tmap = repo / "track_udp_r34.npz"
        prof = repo / "profiles" / "car_210_r34.json"
        if not tmap.exists() or not prof.exists():
            self.skipTest("R34 track map or profile not present")
        with tempfile.TemporaryDirectory() as td:
            out_npz = Path(td) / "r34_ilc_test.npz"
            res = offline_digital_twin_ilc(tmap, prof, out_npz, rounds=3, dt=0.05)
            self.assertTrue(out_npz.exists())
            self.assertGreaterEqual(res["rounds_run"], 1)
            self.assertTrue(all(h["completed"] for h in res["history"]))
            self.assertIsNotNone(res["best_sim_lap_s"])
            self.assertLess(res["best_sim_lap_s"], 275.0)


if __name__ == "__main__":
    unittest.main()
