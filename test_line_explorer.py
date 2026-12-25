import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from line_explorer import evaluate_lap_and_update, load_state, propose_next_lap


class TestLineExplorer(unittest.TestCase):
    def test_propose_keep_and_rollback(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            # Synthetic 13,600m track with mild curvature
            s = np.arange(0, 13600, dtype=np.float64)
            x = np.sin(s / 800.0) * 100.0
            z = s.copy()
            kappa = np.full_like(s, 0.004)
            base_npz = td / "base.npz"
            np.savez(base_npz, s=s, x=x, z=z, kappa=kappa, mu_map=np.full_like(s, 0.95))

            state_json = td / "line_state.json"
            trial_npz = td / "trial.npz"
            prop = propose_next_lap(base_npz, state_json, trial_npz, step_m=0.4, max_trials_per_lap=2)
            self.assertEqual(len(prop["chosen_corners"]), 2)
            c_good, c_bad = prop["chosen_corners"]

            # Create synthetic 60Hz lap: c_good has low lat_err (0.5m), c_bad overshoots (3.2m)
            st = load_state(state_json)
            sess = td / "sess"
            sess.mkdir()
            with (sess / "udp_60hz.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t", "s_m", "lat_err", "rear_slip", "wetness"])
                for i in range(0, 13500, 10):
                    s_cur = float(i)
                    lat = 0.5
                    if st["corners"][c_bad]["s0"] <= s_cur <= st["corners"][c_bad]["s1"]:
                        lat = 3.2
                    w.writerow([i * 0.02, s_cur, lat, 0.03, 0.0])

            out_npz = td / "clean.npz"
            ev = evaluate_lap_and_update(base_npz, state_json, sess, out_npz)
            self.assertEqual(ev["decisions"][c_good]["action"], "KEEP")
            self.assertEqual(ev["decisions"][c_bad]["action"], "ROLLBACK_LOCK")

            st2 = load_state(state_json)
            self.assertAlmostEqual(st2["corners"][c_good]["best_shift_m"], 0.4, places=2)
            self.assertEqual(st2["corners"][c_bad]["best_shift_m"], 0.0)
            self.assertEqual(st2["corners"][c_bad]["status"], "locked")


if __name__ == "__main__":
    unittest.main()
