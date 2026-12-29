import unittest

import numpy as np
import torch

from traffic_model import Car, TrafficMPC, TrafficNet, corridor_clearance, detect_road_obstacle, detect_side_proximity, preprocess_frame


def _asphalt_frame():
    """Create a 960x540 neutral asphalt frame where both passing corridors are open."""
    im = np.full((540, 960, 3), 90, dtype=np.uint8)
    return im


class TrafficModelTest(unittest.TestCase):
    def test_network_forward_shape(self):
        net = TrafficNet().eval()
        im = _asphalt_frame()
        arr = preprocess_frame(im)
        self.assertEqual(arr.shape, (3, 48, 160))
        with torch.no_grad():
            out = net(torch.from_numpy(arr).unsqueeze(0))
        self.assertEqual(tuple(out.shape), (1, 3))

    def test_mpc_holds_slipstream_on_straight_when_far(self):
        mpc = TrafficMPC(detector=None)
        im = _asphalt_frame()
        mpc.step(0.0, im, v_kph=240.0, kappa_cur=0.0, kappa_ahead=0.0, fallback_car=Car(0.0, 105))
        lat, gas, brk, mode = mpc.step(
            0.05, im, v_kph=240.0, kappa_cur=0.0, kappa_ahead=0.0, fallback_car=Car(0.0, 105)
        )
        self.assertEqual(mode, "draft")
        self.assertAlmostEqual(lat, 0.0, places=3)
        self.assertEqual(gas, 255)
        self.assertEqual(brk, 0)

    def test_mpc_takes_full_throttle_outer_line_in_corner(self):
        mpc = TrafficMPC(detector=None)
        im = _asphalt_frame()
        # Car centered ahead in corner; upcoming RIGHT turn (kappa_ahead > 0) -> LEFT (-1) outer line, bounded <= 1.55m!
        mpc.step(0.0, im, v_kph=140.0, kappa_cur=0.005, kappa_ahead=0.006, fallback_car=Car(0.0, 160))
        lat, gas, brk, mode = mpc.step(
            0.05, im, v_kph=140.0, kappa_cur=0.005, kappa_ahead=0.006, fallback_car=Car(0.0, 160)
        )
        self.assertEqual(mode, "pass_fast")
        self.assertLess(lat, -0.2)
        self.assertGreaterEqual(lat, -1.55)
        self.assertEqual(gas, 255)
        self.assertEqual(brk, 0)

    def test_mpc_brakes_only_when_both_sides_blocked(self):
        mpc = TrafficMPC(detector=None)
        # Bright saturated red wall blocking both passing corridors
        im = np.zeros((540, 960, 3), dtype=np.uint8)
        im[:, :, 2] = 240
        self.assertLess(corridor_clearance(im, -1), 0.1)
        self.assertLess(corridor_clearance(im, +1), 0.1)
        mpc.step(0.0, im, v_kph=140.0, kappa_cur=0.004, kappa_ahead=0.0, fallback_car=Car(0.0, 260))
        _, gas, brk, mode = mpc.step(
            0.05, im, v_kph=140.0, kappa_cur=0.004, kappa_ahead=0.0, fallback_car=Car(0.0, 260)
        )
        self.assertEqual(mode, "blocked")
        self.assertEqual(gas, 0)
        self.assertGreaterEqual(brk, 200)

    def test_mpc_never_dives_into_left_rival_for_outer_line_bonus(self):
        mpc = TrafficMPC(detector=None)
        mpc.evade_side = -1  # Previously evading left (hysteresis active)
        im = _asphalt_frame()
        # Rival clearly on the LEFT (x=-60) approaching a RIGHT turn (kappa_ahead > 0):
        # MUST switch to RIGHT (+1) open track instead of ramming left rival!
        mpc.step(0.0, im, v_kph=165.0, kappa_cur=0.001, kappa_ahead=0.006, fallback_car=Car(-60.0, 170))
        lat, gas, brk, mode = mpc.step(
            0.05, im, v_kph=165.0, kappa_cur=0.001, kappa_ahead=0.006, fallback_car=Car(-60.0, 170)
        )
        self.assertEqual(mode, "pass_fast")
        self.assertGreater(lat, 0.2)
        self.assertEqual(mpc.evade_side, 1)

    def test_detect_road_obstacle_catches_shadow_and_taillights(self):
        im = _asphalt_frame()
        self.assertIsNone(detect_road_obstacle(im))
        # Draw a rival car centered at x=+50 (col 530, width 60): dark underbody shadow + red taillights
        im[295:325, 500:560] = (12, 12, 12)
        im[282:295, 505:520] = (10, 15, 210)
        im[282:295, 540:555] = (10, 15, 210)
        car = detect_road_obstacle(im)
        self.assertIsNotNone(car)
        self.assertGreater(car.x, 20.0)
        self.assertGreaterEqual(car.width, 60)

    def test_cropped_shadow_is_not_a_car(self):
        im = _asphalt_frame()
        im[265:360, 220:448] = 42
        im[309:350, 220:425] = 16
        for view in (im, im[:, ::-1]):
            self.assertIsNone(detect_road_obstacle(view))
        # A taillight above the same shadow must still trigger detection.
        im[287:296, 345:366] = (15, 15, 195)
        self.assertIsNotNone(detect_road_obstacle(im))

    def test_preserve_unlit_vehicle_on_dark_road(self):
        im = _asphalt_frame()
        im[265:360, 220:448] = 42
        im[309:350, 300:425] = 16
        self.assertIsNotNone(detect_road_obstacle(im))
        # Visible paint protects a vehicle even if its shadow meets the edge.
        im[309:350, 220:425] = 16
        im[292:307, 325:385] = (140, 72, 45)
        self.assertIsNotNone(detect_road_obstacle(im))

    def test_hairpin_yields_instead_of_divebombing_rival(self):
        mpc = TrafficMPC(detector=None)
        im = _asphalt_frame()
        # Tight Arnage hairpin (kappa=0.012) with rival car filling apex ahead (w=190)
        mpc.step(0.0, im, v_kph=75.0, kappa_cur=0.012, kappa_ahead=0.010, fallback_car=Car(20.0, 190))
        _, gas, brk, mode = mpc.step(
            0.05, im, v_kph=75.0, kappa_cur=0.012, kappa_ahead=0.010, fallback_car=Car(20.0, 190)
        )
        self.assertEqual(mode, "pass_fast")
        self.assertEqual(gas, 0)
        self.assertGreaterEqual(brk, 150)

    def test_highspeed_blocked_brakes_early_at_300kph(self):
        mpc = TrafficMPC(detector=None)
        im = np.zeros((540, 960, 3), dtype=np.uint8)
        im[:, :, 2] = 240  # both corridors blocked
        mpc.step(0.0, im, v_kph=300.0, kappa_cur=0.0, kappa_ahead=0.0, fallback_car=Car(10.0, 165))
        _, gas, brk, mode = mpc.step(
            0.05, im, v_kph=300.0, kappa_cur=0.0, kappa_ahead=0.0, fallback_car=Car(10.0, 165)
        )
        self.assertEqual(mode, "blocked")
        self.assertEqual(gas, 0)
        self.assertGreaterEqual(brk, 200)

    def test_detect_road_obstacle_survives_red_braking_zone(self):
        im = _asphalt_frame()
        # Paint bright red GT7 braking-zone assist across lower road below the car
        im[325:360, 280:680] = (20, 25, 210)
        # Draw a rival car centered at x=0 (cols 450..510): dark shadow at y=295..320 + taillights above at y=282..293
        im[295:320, 450:510] = (12, 12, 12)
        im[282:293, 455:470] = (10, 15, 220)
        im[282:293, 490:505] = (10, 15, 220)
        car = detect_road_obstacle(im)
        self.assertIsNotNone(car)
        self.assertLess(abs(car.x), 30.0)

    def test_side_proximity_blocks_evasion_into_occupied_fender(self):
        im = _asphalt_frame()
        # Paint a vivid yellow side-by-side car occupying the left fender (x=0..160)
        im[265:385, 0:155] = (10, 210, 230)
        l_occ, r_occ = detect_side_proximity(im)
        self.assertTrue(l_occ)
        self.assertFalse(r_occ)
        mpc = TrafficMPC(detector=None)
        # Rival ahead is slightly to the RIGHT (+30) — normally MPC would pass LEFT (-1),
        # but with left fender occupied it MUST pass RIGHT (+1) instead of swerving into the side car!
        mpc.step(0.0, im, v_kph=220.0, kappa_cur=0.0, fallback_car=Car(30.0, 130))
        lat, _, _, mode = mpc.step(0.1, im, v_kph=220.0, kappa_cur=0.0, fallback_car=Car(30.0, 130))
        self.assertEqual(mode, "pass_fast")
        self.assertGreater(lat, 0.0)


if __name__ == "__main__":
    unittest.main()
