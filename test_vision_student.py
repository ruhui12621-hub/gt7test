import unittest

import numpy as np
import torch

from teacher_dataset import IMG_H, IMG_W, LOOKAHEAD_M, compute_ego_waypoints
from vision_student import RoadWaypointNet, waypoints_to_steer


class TestVisionStudent(unittest.TestCase):
    def test_ego_waypoints_straight_and_right_turn(self):
        # Straight line along +z: lateral offsets must be ~0.
        s = np.linspace(0, 120, 121)
        wps = compute_ego_waypoints(np.zeros_like(s), s)
        self.assertTrue(np.allclose(wps[0], 0.0, atol=1e-3))

        # Circular arc curving to +x (right when heading +z -> rx=-fz=-1? Wait:
        # for heading +z (fx=0, fz=1), rx=-1, rz=0 -> -x is right).
        theta = s / 100.0
        xs = -100.0 * (1.0 - np.cos(theta))
        zs = 100.0 * np.sin(theta)
        wps_r = compute_ego_waypoints(xs, zs)
        self.assertGreater(wps_r[0, 2], 1.5)  # 22m ahead curves right (+lat)

    def test_waypoints_to_steer_sign_and_bounds(self):
        self.assertEqual(waypoints_to_steer(np.zeros(6), 120.0), 0)
        self.assertGreater(waypoints_to_steer(np.full(6, 3.0), 100.0), 0)
        self.assertLess(waypoints_to_steer(np.full(6, -3.0), 100.0), 0)
        self.assertEqual(waypoints_to_steer(np.full(6, 50.0), 40.0), 31500)

    def test_model_forward_shape(self):
        m = RoadWaypointNet()
        y = m(torch.zeros(2, 3, IMG_H, IMG_W))
        self.assertEqual(tuple(y.shape), (2, len(LOOKAHEAD_M)))


if __name__ == "__main__":
    unittest.main()
