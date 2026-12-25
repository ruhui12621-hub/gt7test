import unittest

import numpy as np

from tire_plan import TirePlan, aquaplane_cap_kph, wet_mu, wetness


class TestTires(unittest.TestCase):
    def test_scale(self):
        im = np.zeros((540, 960, 3), np.uint8)
        self.assertIsNone(wetness(im))
        im[480:523, 175] = 160
        self.assertEqual(wetness(im), 0)
        im[505:523, 169:172] = (250, 250, 220)
        self.assertAlmostEqual(wetness(im), 18 / 43)

    def test_rain_and_cost(self):
        p = TirePlan()
        for i in range(31):
            p.observe(i, 0.43)
        self.assertEqual(p.candidate(), "IM")
        self.assertEqual(p.at_pit_entry(None, 100), "RH")
        self.assertEqual(p.at_pit_entry(30, 35), "RH")
        self.assertEqual(p.at_pit_entry(30, 40), "IM")
        self.assertEqual(p.tire, "RH")

    def test_shower(self):
        p = TirePlan()
        for i in range(31):
            p.observe(i, 0.73 if i < 21 else 0.12)
        self.assertEqual(p.candidate(), "RH")

    def test_lockout(self):
        p = TirePlan()
        p.fitted(1, "IM")
        for i in range(2, 302):
            p.observe(i, 0.1)
            if i < 301:
                self.assertNotEqual(p.candidate(), "RH")
        self.assertEqual(p.candidate(), "RH")

    def test_no_signal(self):
        p = TirePlan()
        for i in range(31):
            p.observe(i, None if i == 30 else 0.8)
        self.assertIsNone(p.candidate())

    def test_downpour(self):
        p = TirePlan("IM")
        for i in range(31):
            p.observe(i, 0.75)
        self.assertEqual(p.candidate(), "IM")

    def test_wet_mu_and_aquaplane(self):
        self.assertEqual(wet_mu("RH", 0.0), 1.0)
        self.assertLess(wet_mu("RH", 0.45), wet_mu("IM", 0.45))
        self.assertGreater(wet_mu("RH", 0.1), wet_mu("IM", 0.1))
        self.assertIsNone(aquaplane_cap_kph("RH", 0.2))
        self.assertIsNotNone(aquaplane_cap_kph("RH", 0.45))
        self.assertIsNone(aquaplane_cap_kph("IM", 0.5))
        self.assertIsNotNone(aquaplane_cap_kph("IM", 0.75))
