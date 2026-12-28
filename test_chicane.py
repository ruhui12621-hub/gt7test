import unittest
from unittest.mock import patch
import numpy as np
from mfd_nav import read_race_rank, _load_rank_templates
from traffic_model import TrafficMPC, Car


class ChicaneTests(unittest.TestCase):
    def test_eight_vs_three(self):
        t = _load_rank_templates().copy()
        eight = t[8].copy()
        t[3] = eight * 0.85
        t[8] = eight * 0.81
        im = np.zeros((540, 960, 3), np.uint8)
        with patch("mfd_nav._extract_rank_glyphs", return_value=[eight]):
            self.assertEqual(read_race_rank(im, t), 8)
        with patch("mfd_nav._extract_rank_glyphs", return_value=[_load_rank_templates()[3]]):
            self.assertEqual(read_race_rank(im), 3)

    def test_receding_rival(self):
        m = TrafficMPC(detector=None)
        im = np.full((540, 960, 3), 90, np.uint8)
        def step(t, w):
            return m.step(t, im, v_kph=68, kappa_cur=.014, kappa_ahead=.011, fallback_car=Car(15, w))
        step(0, 230)
        _, gas, brake, _ = step(.08, 201)
        self.assertEqual((gas, brake), (125, 0))
        self.assertGreaterEqual(step(.16, 248)[2], 200)

    def test_indianapolis_brake_envelope(self):
        from pathlib import Path
        from mpc_driver import MPCTrackDriver
        d = MPCTrackDriver.from_npz(Path(__file__).with_name("track_udp_r34_ilc.npz"),
                                    v_top_kph=318, speed_caps=(), mu=.96)
        self.assertLessEqual(d.v_opt[9350], 299)
        self.assertLessEqual(d.v_opt[5750], 270)
        self.assertLessEqual(d.v_opt[9575], 105)
        dry = d.v_opt[9350]
        d.set_mu(.7)
        self.assertLess(d.v_opt[9350], dry)

    def test_blocked_exit_does_not_brake_for_widening_gap(self):
        m = TrafficMPC(detector=None)
        im = np.zeros((540, 960, 3), np.uint8)
        im[:, :, 2] = 240
        def step(t, width):
            return m.step(t, im, v_kph=88, kappa_cur=.013, kappa_ahead=0, fallback_car=Car(15, width))
        step(0, 239)
        self.assertEqual(step(.08, 209)[1:4], (110, 0, "blocked"))
        self.assertEqual(step(.16, 180)[1:4], (175, 0, "blocked"))
        self.assertEqual(step(.24, 251)[2], 220)
