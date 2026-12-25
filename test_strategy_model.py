import unittest

from strategy_model import (
    RaceState,
    apply_fuel_map_mfd,
    fuel_advice,
    plan_race_stints,
    recommend_live_fm,
    simulate_p1,
    tire_advice,
)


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

    def test_plan_race_stints_r92cp_vs_r34(self):
        # R92CP (~23%/lap): 4+3 all FM1, pit on Lap 4
        p_r92 = plan_race_stints(23.0, total_laps=7)
        self.assertEqual(p_r92["n_pits"], 1)
        self.assertEqual(p_r92["pit_lap"], 4)
        self.assertEqual([s["fm"] for s in p_r92["stints"]], [1, 1])

        # R34 (~28%/lap) 7-lap dry: 3+4 (FM1 stint 1, FM4 stint 2), pit on Lap 3!
        p_r34_dry = plan_race_stints(28.0, total_laps=7)
        self.assertEqual(p_r34_dry["n_pits"], 1)
        self.assertEqual(p_r34_dry["pit_lap"], 3)
        self.assertEqual(p_r34_dry["stints"][0]["fm"], 1)
        self.assertGreaterEqual(p_r34_dry["stints"][1]["fm"], 3)

        # R34 (~28%/lap) 6-lap wet: 3+3 all FM1, pit on Lap 3!
        p_r34_wet = plan_race_stints(28.0, total_laps=6)
        self.assertEqual(p_r34_wet["n_pits"], 1)
        self.assertEqual(p_r34_wet["pit_lap"], 3)
        self.assertEqual([s["fm"] for s in p_r34_wet["stints"]], [1, 1])

    def test_recommend_live_fm_and_mfd_switch(self):
        # 16% fuel at start of lap with 0 laps after -> needs FM6 or pit
        fm, must_pit = recommend_live_fm(16.0, 0.0, 0, 28.0)
        self.assertEqual(fm, 6)
        self.assertTrue(must_pit)
        # 50% fuel at start of lap with 1 full lap after (2 laps total, 28%/lap -> 56% FM1, 43.7% FM4)
        fm2, must_pit2 = recommend_live_fm(50.0, 0.0, 1, 28.0)
        self.assertFalse(must_pit2)
        self.assertIn(fm2, (3, 4))

        presses = []
        new_fm, on_page = apply_fuel_map_mfd(
            lambda b: presses.append(b), 1, 4, on_fuel_page=False, sleep_fn=lambda _: None
        )
        self.assertEqual(new_fm, 4)
        self.assertTrue(on_page)
        self.assertEqual(presses, ["left", "up", "up", "up"])
