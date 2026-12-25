import unittest

import numpy as np

from udp_driver import UDPTrackDriver, slipstream_adjust


class TestUDPTrackDriver(unittest.TestCase):
    def _make_straight_then_turn(self):
        # 200m straight along +z, then 90-deg right turn (radius 40m toward -x)
        s1 = np.arange(0.0, 200.0, 1.0)
        x1 = np.zeros_like(s1)
        z1 = s1
        th = np.linspace(0.0, np.pi / 2, 64)[1:]
        x2 = -40.0 * (1.0 - np.cos(th))
        z2 = 200.0 + 40.0 * np.sin(th)
        x = np.concatenate([x1, x2])
        z = np.concatenate([z1, z2])
        s = np.arange(len(x), dtype=np.float64)
        kappa = np.zeros_like(s)
        kappa[200:] = 1.0 / 40.0
        return UDPTrackDriver(s, x, z, kappa, v_top_kph=274.0, mu=1.0, grip_scale=0.90)

    def test_straight_full_throttle(self):
        drv = self._make_straight_then_turn()
        s, g, b, info = drv.step(0.0, 20.0, 0.0, 50.0, 180.0)
        self.assertEqual(s, 0)
        self.assertEqual(g, 255)
        self.assertEqual(b, 0)
        self.assertAlmostEqual(info["s_m"], 20.0, delta=1.5)

    def test_brakes_before_corner(self):
        drv = self._make_straight_then_turn()
        # 25m before 40m-radius corner at 220 kph -> must brake hard
        _, g, b, info = drv.step(0.0, 175.0, 0.0, 61.0, 220.0)
        self.assertEqual(g, 0)
        self.assertGreater(b, 120)
        self.assertLess(info["v_tgt"], 190.0)

    def test_rain_lowers_speed_profile(self):
        drv = self._make_straight_then_turn()
        t_dry = drv.lap_time_est
        drv.set_mu(0.65)
        self.assertGreater(drv.lap_time_est, t_dry)

    def test_slipstream_holds_tow_on_straight_and_caps_in_corner(self):
        # Straight approach -> hold slipstream (lat_bias=0, full gas)
        lat_b, gas = slipstream_adjust("approach", 20.0, 240.0, 0.0002, 255, 0)
        self.assertEqual(lat_b, 0.0)
        self.assertEqual(gas, 255)
        # Straight close follow -> pop out at full gas to overtake
        lat_b2, gas2 = slipstream_adjust("follow", 20.0, 250.0, 0.0002, 255, 0)
        self.assertGreater(lat_b2, 1.0)
        self.assertEqual(gas2, 255)
        # Slow corner follow -> cap gas to avoid rear-ending
        _, gas3 = slipstream_adjust("follow", 20.0, 90.0, 0.012, 255, 0)
        self.assertLessEqual(gas3, 150)


if __name__ == "__main__":
    unittest.main()
