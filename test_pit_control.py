import unittest

import numpy as np

from pit_control import (
    compute_refuel_pct,
    detect_pit_corridor,
    pit_entry_command,
    pit_hairpin_ahead,
    pit_waypoint_command,
)


class TestPitControl(unittest.TestCase):
    def _frame_with_lines(self, xl, xr):
        im = np.full((540, 960, 3), 70, dtype=np.uint8)
        im[320:360, xl : xl + 6] = (220, 220, 220)
        im[320:360, xr : xr + 6] = (220, 220, 220)
        return im

    def test_detect_pit_corridor(self):
        im = self._frame_with_lines(510, 830)
        res = detect_pit_corridor(im)
        self.assertIsNotNone(res)
        err, width = res
        self.assertAlmostEqual(err, (512.5 + 832.5) / 2 - 480.0, delta=2.0)
        self.assertAlmostEqual(width, 320.0, delta=4.0)

    def test_detect_none_on_blank(self):
        im = np.full((540, 960, 3), 70, dtype=np.uint8)
        self.assertIsNone(detect_pit_corridor(im))

    def test_pit_entry_command_modes(self):
        im = self._frame_with_lines(570, 830)
        cmd, mode = pit_entry_command(im, 150, 12000, (0, 255, 0))
        self.assertEqual(mode, "track")
        self.assertEqual(cmd, (0, 255, 0))

        cmd, mode = pit_entry_command(im, 150, 13010, (0, 255, 0))
        self.assertEqual(mode, "corridor")
        self.assertGreater(cmd[0], 0)  # steers right into pit corridor
        self.assertGreater(cmd[2], 0)  # slows from 150 toward 78

        blank = np.full((540, 960, 3), 70, dtype=np.uint8)
        cmd, mode = pit_entry_command(blank, 155, 12965, (0, 255, 0))
        self.assertEqual(mode, "approach")
        self.assertGreater(cmd[0], 0)
        # Once past the pit mouth (13045+), follow pit-lane asphalt center, not track42.
        cmd_pit, mode_pit = pit_entry_command(blank, 100, 13100, (-31500, 0, 200))
        self.assertEqual(mode_pit, "pit_lane")
        self.assertGreater(cmd_pit[2], 0)
        self.assertGreater(cmd_pit[0], -14000)

    def test_compute_refuel_pct(self):
        self.assertEqual(compute_refuel_pct(80, 23, 3), 0.0)
        self.assertAlmostEqual(compute_refuel_pct(8, 23, 2, reserve_pct=6.0), 52.0)
        self.assertEqual(compute_refuel_pct(10, 23, 5), 100.0)

    def test_pit_hairpin_and_latch(self):
        im = np.full((540, 960, 3), 120, dtype=np.uint8)
        im[220:260, 340:640] = 160  # sky
        im[265:305, 340:640] = 35  # dark '<<<' barrier ahead
        im[265:315, 60:240] = 40  # enclosing left pit wall
        self.assertTrue(pit_hairpin_ahead(im))
        state = {}
        cmd, mode = pit_entry_command(im, 62, 13060, (0, 255, 0), state=state)
        self.assertEqual(mode, "pit_lane")
        self.assertTrue(state.get("in_pit_lane"))
        self.assertEqual(cmd[0], -18500)
        # Once latched, stay in pit_lane even if yellow nose appears again.
        yel = np.full((540, 960, 3), 120, dtype=np.uint8)
        yel[270:310, 460:520] = (20, 180, 200)
        _, mode2 = pit_entry_command(yel, 62, 13040, (0, 255, 0), state=state)
        self.assertEqual(mode2, "pit_lane")

    def test_pit_waypoint_command(self):
        # Straight path along +z: car at (0, 0) heading +z -> s == 0.
        wps = np.column_stack([np.zeros(20), np.linspace(0, 60, 20)])
        s, g, b = pit_waypoint_command(0.0, 0.0, 0.0, 15.0, 50.0, wps, target_v=52.0)
        self.assertEqual(s, 0)
        self.assertGreater(g, 0)
        self.assertEqual(b, 0)
        # Path curving to -x (right when heading +z): steers right (s > 0).
        wps_r = np.column_stack([-np.linspace(0, 10, 20), np.linspace(0, 40, 20)])
        sr, _, _ = pit_waypoint_command(0.0, 0.0, 0.0, 15.0, 50.0, wps_r)
        self.assertGreater(sr, 5000)


if __name__ == "__main__":
    unittest.main()
