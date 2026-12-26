import tempfile
import unittest
from pathlib import Path

import numpy as np

from mpc_driver import MPCTrackDriver
from offline_sim import RivalCar, VehicleParams, simulate_lap, simulate_traffic_scenario
from udp_driver import UDPTrackDriver


class TestOfflineSim(unittest.TestCase):
    def test_closed_loop_oval_completes_cleanly(self):
        # 600m circular track (radius ~95.5m)
        r = 95.5
        n = 600
        th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        x = r * np.sin(th)
        z = r * np.cos(th)
        s = np.arange(n, dtype=np.float64)
        # x=r*sin(th), z=r*cos(th) curves LEFT in our (rx=-fz, rz=fx) frame -> kappa = -1/r
        kappa = np.full(n, -1.0 / r, dtype=np.float64)

        with tempfile.TemporaryDirectory() as td:
            npz = Path(td) / "circle.npz"
            np.savez(npz, s=s, x=x, z=z, kappa=kappa)
            drv = UDPTrackDriver(s, x, z, kappa, v_top_kph=274.0)
            res = simulate_lap(
                drv, npz, params=VehicleParams(latency_s=0.05), start_v_kph=100.0, max_time_s=40.0
            )
            self.assertTrue(res["completed"])
            self.assertEqual(res["off_track_steps"], 0)
            self.assertLess(res["med_err_ref"], 1.5)

    def test_multi_car_traffic_overtakes_cleanly_zero_collisions(self):
        # 2000m straight track with a slower rival directly ahead on the racing line
        n = 2000
        s = np.arange(n, dtype=np.float64)
        x = np.zeros(n, dtype=np.float64)
        z = s.copy()
        kappa = np.zeros(n, dtype=np.float64)
        with tempfile.TemporaryDirectory() as td:
            npz = Path(td) / "straight.npz"
            np.savez(npz, s=s, x=x, z=z, kappa=kappa)
            drv = MPCTrackDriver(s, x, z, kappa, v_top_kph=280.0, mu=0.95)
            rivals = [RivalCar(s0=70.0, d_lat=0.0, pace_scale=0.65, v_cap_kph=175.0)]
            res = simulate_traffic_scenario(
                drv, npz, rivals,
                params=VehicleParams(v_top_kph=280.0, latency_s=0.08),
                start_idx=0, start_v_kph=210.0, s_target_m=1200.0, max_time_s=35.0,
            )
            self.assertTrue(res["completed"])
            self.assertEqual(res["collisions"], 0)
            self.assertEqual(res["overtakes_completed"], 1)
            self.assertEqual(res["off_track_steps"], 0)


if __name__ == "__main__":
    unittest.main()
