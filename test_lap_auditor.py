import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lap_auditor import apply_clean_sim2real_ilc, audit_lap, classify_slow_cause


def _write_csv(path, rows):
    cols = ["t", "s_m", "speed_kph", "lat_err", "steer", "brake", "rear_slip", "tire_wear", "wetness", "mpc_mode"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


class TestLapAuditor(unittest.TestCase):
    def test_classify_slow_causes(self):
        self.assertIn(
            "TANK_SLAPPER",
            classify_slow_cause({"max_err": 3.0, "min_v": 60.0, "flips": 3, "impacts": 0, "non_clear_pct": 10, "blocked_pct": 0, "avg_wear": 0.2, "avg_wet": 0.0}),
        )
        self.assertIn(
            "TRAFFIC_OVER_EVASION",
            classify_slow_cause({"max_err": 1.2, "min_v": 90.0, "flips": 0, "impacts": 0, "non_clear_pct": 55, "blocked_pct": 12, "avg_wear": 0.2, "avg_wet": 0.0}),
        )
        self.assertEqual(
            classify_slow_cause({"max_err": 0.4, "min_v": 110.0, "flips": 0, "impacts": 0, "non_clear_pct": 0, "blocked_pct": 0, "avg_wear": 0.2, "avg_wet": 0.0}),
            ["CONSERVATIVE_SPEED"],
        )

    def test_audit_and_clean_ilc_update(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            base_rows, cur_rows = [], []
            for i in range(120):
                base_rows.append({"t": i * 0.1, "s_m": i * 4.5, "speed_kph": 200.0, "lat_err": 0.3, "steer": 2000, "brake": 0, "rear_slip": 0.02, "tire_wear": 0.1, "wetness": 0.0, "mpc_mode": "clear"})
                # Make km 0 slower by 3s with tank-slapper flips
                st = 28000 if (i % 4 < 2) else -28000
                cur_rows.append({"t": i * 0.125, "s_m": i * 4.5, "speed_kph": 160.0, "lat_err": 2.5, "steer": st, "brake": 0, "rear_slip": 0.05, "tire_wear": 0.1, "wetness": 0.0, "mpc_mode": "pass_fast"})
            # Add clean km 1 for ILC boost (>= 10 samples per 50m bin)
            for i in range(120):
                base_rows.append({"t": 12.0 + i * 0.1, "s_m": 1000 + i * 4.5, "speed_kph": 200.0, "lat_err": 0.3, "steer": 2000, "brake": 0, "rear_slip": 0.02, "tire_wear": 0.1, "wetness": 0.0, "mpc_mode": "clear"})
                cur_rows.append({"t": 15.0 + i * 0.1, "s_m": 1000 + i * 4.5, "speed_kph": 200.0, "lat_err": 0.2, "steer": 1500, "brake": 0, "rear_slip": 0.02, "tire_wear": 0.1, "wetness": 0.0, "mpc_mode": "clear"})

            bcsv, ccsv = td / "base.csv", td / "cur.csv"
            _write_csv(bcsv, base_rows)
            _write_csv(ccsv, cur_rows)
            rep = audit_lap(ccsv, bcsv, slow_thresh_s=1.0)
            self.assertEqual(rep["slow_count"], 1)
            self.assertEqual(rep["slow_segments"][0]["km"], 0)
            self.assertIn("TANK_SLAPPER", rep["slow_segments"][0]["causes"])

            # Verify clean ILC boosts km 1 and skips traffic-polluted km 0
            in_npz, out_npz = td / "in.npz", td / "out.npz"
            n = 2000
            np.savez(in_npz, s=np.arange(n, dtype=np.float32), x=np.zeros(n), z=np.arange(n, dtype=np.float32), kappa=np.zeros(n), mu_map=np.ones(n, dtype=np.float32))
            ilc = apply_clean_sim2real_ilc(ccsv, in_npz, out_npz)
            self.assertGreater(ilc["boosted_bins"], 0)
            self.assertGreater(ilc["skipped_bins"], 0)
            out_mu = np.load(out_npz)["mu_map"]
            self.assertGreater(float(out_mu[1200:1800].mean()), 1.005)


if __name__ == "__main__":
    unittest.main()
