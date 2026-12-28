"""Multi-scenario offline digital-twin regression suite for R34 LTV-MPC.

Catches regressions BEFORE hitting PS5 across 5 critical real-race scenarios:
  1. Dry clean full lap
  2. Wet rain full lap (IM mu=0.84)
  3. High-speed 275 km/h overtake on Mulsanne straight (zero tank-slapper)
  4. Heavy braking zone evasion at Chicane 2 (corridor-bounded, never pushed off-track)
  5. Pit-exit large lateral offset merge into Dunlop Chicane
"""

import json
import unittest
from pathlib import Path

from mpc_driver import MPCTrackDriver
from offline_sim import VehicleParams, simulate_lap


REPO = Path(__file__).resolve().parent
TRACK_NPZ = REPO / "track_udp_r34_ilc.npz"
REF_NPZ = REPO / "track_udp.npz"
R34_PROF = REPO / "profiles" / "car_210_r34.json"


def _make_r34_driver(mu=0.96):
    prof = json.loads(R34_PROF.read_text(encoding="utf-8"))
    drv = MPCTrackDriver.from_npz(
        TRACK_NPZ,
        v_top_kph=prof["v_top_kph"],
        mu=mu,
        grip_scale=prof["grip_scale"],
        brake_scale=prof["brake_scale"],
        steer_v_knots=prof["steer_v_knots"],
        steer_s_knots=prof["steer_s_knots"],
        acc_v_knots=prof["acc_v_knots"],
        acc_a_knots=prof["acc_a_knots"],
        speed_caps=(),
        latency_s=prof["latency_s"],
    )
    params = VehicleParams.from_profile(R34_PROF)
    return drv, params


@unittest.skipUnless(TRACK_NPZ.exists() and R34_PROF.exists(), "R34 track/profile required")
class TestMultiScenarioRegression(unittest.TestCase):
    def test_1_dry_clean_full_lap(self):
        drv, params = _make_r34_driver(mu=0.96)
        res = simulate_lap(drv, REF_NPZ, params=params)
        self.assertTrue(res["completed"])
        self.assertEqual(res["off_track_steps"], 0)
        self.assertLessEqual(res["tank_slapper_flips"], 3)  # Le Mans has 3 rapid R-L chicanes
        self.assertLess(res["lap_time_s"], 272.0)

    def test_2_wet_rain_full_lap(self):
        drv, params = _make_r34_driver(mu=0.84)
        res = simulate_lap(drv, REF_NPZ, params=params, mu_override=0.84)
        self.assertTrue(res["completed"])
        self.assertEqual(res["off_track_steps"], 0)
        self.assertLessEqual(res["tank_slapper_flips"], 2)

    def test_3_highspeed_275kph_overtake_no_tank_slapper(self):
        drv, params = _make_r34_driver(mu=0.96)
        # Simulate sudden overtake maneuver on Mulsanne straight (s=2400..3100m at 275+ kph)
        def overtake_bias(s_m, v_kph, brk):
            return -2.1 if 2550.0 <= s_m <= 2850.0 else 0.0

        res = simulate_lap(
            drv, REF_NPZ, params=params, start_idx=2300, start_v_kph=265.0, s_target_m=1000.0, bias_fn=overtake_bias
        )
        self.assertTrue(res["completed"])
        self.assertEqual(res["off_track_steps"], 0)
        self.assertEqual(res["tank_slapper_flips"], 0)
        self.assertGreater(res["v_min"], 240.0)

    def test_4_heavy_braking_evasion_chicane2_corridor_safe(self):
        drv, params = _make_r34_driver(mu=0.96)
        # Simulate aggressive +3.0m right-side evasion right into Chicane 2 braking zone (s=5700..6050m)
        def braking_evade(s_m, v_kph, brk):
            return 3.0 if 5720.0 <= s_m <= 5960.0 else 0.0

        res = simulate_lap(
            drv, REF_NPZ, params=params, start_idx=5550, start_v_kph=275.0, s_target_m=700.0, bias_fn=braking_evade
        )
        self.assertTrue(res["completed"])
        self.assertEqual(res["off_track_steps"], 0)
        self.assertLessEqual(res["tank_slapper_flips"], 1)  # 1 legitimate R->L flip inside Chicane 2

    def test_wet_rolling_pit_exit_full_lane_offset(self):
        drv, params = _make_r34_driver(mu=0.80)
        drv.pit_merge = True
        res = simulate_lap(drv, TRACK_NPZ, params=params, dt=0.05,
                           start_idx=306, start_v_kph=100, start_lat_offset_m=15,
                           s_target_m=340)
        self.assertTrue(res["completed"])
        self.assertLess(res["errs_ref"][res["ss"] >= 500].max(), 1.3)

    def test_5_pit_exit_large_offset_merge_before_dunlop(self):
        drv, params = _make_r34_driver(mu=0.96)
        # Start 4.0m right of racing line at pit exit (s=520m, 80 kph) and merge cleanly through Dunlop
        res = simulate_lap(
            drv,
            REF_NPZ,
            params=params,
            start_idx=520,
            start_v_kph=80.0,
            start_lat_offset_m=4.0,
            s_target_m=600.0,
        )
        self.assertTrue(res["completed"])
        self.assertLessEqual(res["off_track_steps"], 10)  # <= 0.5s initial merge from 4.0m pit lane
        self.assertLess(res["med_err_opt"], 1.0)


if __name__ == "__main__":
    unittest.main()
