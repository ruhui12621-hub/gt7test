import unittest

from strategy_model import RaceState, fuel_advice, simulate_p1, tire_advice


class TestStrategyModel(unittest.TestCase):
    def test_fuel_advice(self):
        pit, to, fm = fuel_advice(80, 10, 5)
        self.assertFalse(pit)
        self.assertEqual(fm, 1)
        pit, to, fm = fuel_advice(46, 10, 5)
        self.assertFalse(pit)
        self.assertEqual(fm, 4)
        pit, to, fm = fuel_advice(20, 10, 5)
        self.assertTrue(pit)
        self.assertAlmostEqual(to, 54.0)

    def test_tire_advice(self):
        self.assertEqual(tire_advice("RH", 0.0, 5)[0], "RH")
        self.assertEqual(tire_advice("RH", 0.50, 3, rain_expected_laps=3)[0], "IM")
        self.assertEqual(tire_advice("RH", 0.45, 1, rain_expected_laps=1)[0], "RH")
        self.assertEqual(tire_advice("IM", 0.05, 8, rain_expected_laps=0)[0], "RH")

    def test_simulate_p1_winnable_and_hopeless(self):
        winnable = RaceState(
            lap=2, elapsed_s=580, gap_to_p1_s=30,
            our_lap_mean=284, our_lap_std=3,
            ai_lap_mean=280, ai_lap_std=3,
            fuel_pct=80, fuel_per_lap_pct=10,
            wetness=0.0, ai_pits_done=0, ai_total_pits=2,
        )
        res = simulate_p1(winnable, n=2000)
        self.assertGreater(res["p_win"], 0.85)
        hopeless = RaceState(
            lap=5, elapsed_s=1550, gap_to_p1_s=180,
            our_lap_mean=290, our_lap_std=3,
            ai_lap_mean=280, ai_lap_std=3,
            fuel_pct=50, fuel_per_lap_pct=10,
            wetness=0.0, ai_pits_done=2, ai_total_pits=2,
        )
        res2 = simulate_p1(hopeless, n=2000)
        self.assertLess(res2["p_win"], 0.01)
