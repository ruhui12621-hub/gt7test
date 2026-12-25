import unittest

import numpy as np

from traffic import TrafficLap, observe


def frame(x=0, w=0):
    im = np.full((540, 960, 3), 100, np.uint8)
    im[245:320, 480 + x - w // 2 : 480 + x + w // 2] = (10, 20, 180)
    return im


class TrafficTests(unittest.TestCase):
    def setUp(self):
        track = np.array([[0.0, 0.0, 260.0], [500.0, 0.0, 260.0]])
        self.p = TrafficLap(210, track)
        self.a = np.zeros(6)

    def step(self, t, im, e=0):
        return self.p.step_frame(t, 210, self.a, im, e)

    def test_pass_and_return(self):
        self.step(0.1, frame(60, 100))
        self.assertLess(self.step(0.2, frame(60, 120))[0], 0)
        self.step(0.3, frame(60, 130))
        self.assertLess(self.step(0.4, frame())[0], 0)
        self.assertEqual(self.step(0.6, frame())[0], 0)

    def test_other_side(self):
        self.step(0.1, frame(-60, 100))
        self.assertGreater(self.step(0.2, frame(-60, 120))[0], 0)

    def test_blind_and_bend(self):
        self.step(0.1, frame(60, 100))
        self.step(0.2, frame(60, 120), None)
        self.assertEqual(self.p.traffic.bias, 0)
        self.a[5] = 15
        self.step(0.3, frame(60, 130))
        self.assertEqual(self.p.traffic.bias, 0)

    def test_blocked(self):
        self.step(0.1, frame(60, 100))
        im = frame(60, 120)
        im[300:350, 300:430] = (10, 130, 10)
        self.assertEqual(self.step(0.2, im)[0], 0)

    def test_adjacent_then_cut_in(self):
        for t in (0.1, 0.2):
            self.assertEqual(self.step(t, frame(210, 220), 50), (0, 255, 0))
        self.assertEqual(self.step(0.3, frame(0, 240))[1:], (0, 245))

    def test_stripe_with_car(self):
        im = frame(50, 110)
        im[330:354, 210:720] = (30, 30, 170)
        self.assertGreater(observe(im)[0], 7500)
        self.step(0.1, im)
        self.assertEqual(self.step(0.2, im)[1:], (0, 245))

    def test_track_and_timeout(self):
        self.p.track[:, 2] = 120
        self.step(0.1, frame(60, 100))
        self.assertEqual(self.step(0.2, frame(60, 120))[0], 0)
        self.assertIsNone(self.step(0.9, frame()))

    def test_geometry_wins(self):
        self.p.track[:, 2] = 160.0
        self.a = np.array([4.5, 4, 8.5, 13.5, 19, 22])
        self.assertGreaterEqual(self.step(0.1, frame(210, 220))[2], 195)

    def test_chicane_release(self):
        p = TrafficLap(65, self.p.track)
        im = frame(0, 240)
        self.assertEqual(p.step_frame(0.1, 65, self.a, im, 0)[2], 245)
        self.assertEqual(p.step_frame(0.2, 65, self.a, im, 0)[2], 120)
        a = np.array([25.0, 11.0, -13.0, -34.0, -46.0, -51.0])
        steer, gas, b = p.step_frame(0.3, 65, a, frame(), 90)
        self.assertGreaterEqual(steer, -6500)
        self.assertLess(gas, 115)
        self.assertEqual(b, 0)
        for i in range(4, 16):
            cmd = p.step_frame(i / 10, 65, self.a, frame(), 0)
        self.assertEqual(cmd[1], 255)

    def test_emergency_growth(self):
        p = TrafficLap(65, self.p.track)
        p.step_frame(0.1, 65, self.a, frame(0, 160), 0)
        self.assertEqual(p.step_frame(0.2, 65, self.a, frame(0, 250), 0)[2], 245)

    def test_lamp_pair(self):
        im = frame()
        im[265:281, 380:396] = (0, 0, 200)
        self.assertIsNone(observe(im)[1])
        im[266:282, 490:506] = (0, 0, 200)
        red, car = observe(im)
        self.assertGreater(red, 0)
        self.assertLess(car.x, 0)
        self.assertGreater(car.width, 145)

    def test_line_behind_car(self):
        self.step(0.1, frame(-60, 100), -80)
        self.step(0.3, frame(-60, 120), -80)
        self.assertGreater(self.step(0.4, frame(-60, 140), -95)[0], 0)

    def test_cut_in_before_turn(self):
        a = np.array([-2.5, 2, 3.5, 13, 24, 33])
        self.assertEqual(
            self.p.step_frame(0.1, 210, a, frame(-215, 150), None)[1:], (85, 0)
        )
        im = frame()
        im[315:323, 300:650] = (0, 0, 200)
        self.assertEqual(self.p.step_frame(0.2, 210, a, im, None)[1:], (0, 155))
        for t in [0.4, 0.6]:
            cmd = self.p.step_frame(t, 210, a, frame(), None)
        self.assertGreater(cmd[1], 85)

    def test_edge_dropout(self):
        self.step(0.1, frame(-230, 160), -65)
        edge = frame()
        edge[270:320, 200:240] = (0, 0, 175)
        self.assertEqual(self.step(0.3, edge, -75)[0], 0)
        self.assertEqual(self.p.traffic.mode, "return")
        self.assertLess(self.step(0.7, frame(), -75)[0], 0)

    def test_side_guard_yields_to_turn(self):
        self.step(0.1, frame(-230, 160), -65)
        self.a[5] = -20
        self.assertLess(self.step(0.3, frame(), -75)[0], 0)


if __name__ == "__main__":
    unittest.main()
