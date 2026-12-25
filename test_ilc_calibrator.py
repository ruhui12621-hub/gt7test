import unittest

import numpy as np

from ilc_calibrator import update_mu_map_from_trace
from udp_driver import UDPTrackDriver


class TestILCCalibrator(unittest.TestCase):
    def test_clean_and_wide_bins_update_mu_map(self):
        s = np.arange(0.0, 500.0, 1.0)
        tx = np.zeros_like(s)
        tz = s.copy()
        # Trace: clean (0.3m error) for 0..250m, wide (4.5m error) for 300..400m
        xs = np.zeros_like(s)
        xs[:250] = 0.3
        xs[300:400] = 4.5
        zs = s.copy()

        mm, stats = update_mu_map_from_trace(s, tx, tz, xs, zs)
        self.assertGreater(stats["n_up"], 0)
        self.assertGreater(stats["n_down"], 0)
        # Clean early section should be nudged above 1.0
        self.assertGreater(float(mm[100]), 1.0)
        # Wide section + upstream braking zone should be pulled below 1.0
        self.assertLess(float(mm[320]), 1.0)
        self.assertLess(float(mm[260]), 1.0)

    def test_udp_driver_uses_mu_map(self):
        s = np.arange(0.0, 300.0, 1.0)
        x = np.zeros_like(s)
        z = s.copy()
        kappa = np.zeros_like(s)
        kappa[150:] = 1.0 / 45.0
        drv_hi = UDPTrackDriver(s, x, z, kappa, mu_map=np.full_like(s, 1.10))
        drv_lo = UDPTrackDriver(s, x, z, kappa, mu_map=np.full_like(s, 0.80))
        self.assertLess(drv_hi.lap_time_est, drv_lo.lap_time_est)


if __name__ == "__main__":
    unittest.main()
