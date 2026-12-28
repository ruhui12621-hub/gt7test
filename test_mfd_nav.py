import unittest
import numpy as np

from mfd_nav import (
    detect_mfd_page,
    detect_tire_wear,
    estimate_total_laps,
    navigate_to_fuel_map,
    read_remaining_time_s,
)


def _blank():
    return np.full((540, 960, 3), 30, dtype=np.uint8)


class TestMfdNav(unittest.TestCase):
    def test_clock_recovers_after_stale_read(self):
        from async_runner import _VisionProcessor
        proc = _VisionProcessor()
        for t in (0, .1, .2):
            proc._update_clock(t, 1620)
        proc._update_clock(.3, 1259)
        self.assertEqual(proc._rem_time_s, 1620)
        proc._update_clock(5, None)
        self.assertEqual(proc._rem_time_s, -1)
        for t in (6, 6.1, 6.2):
            proc._update_clock(t, 1480)
        self.assertEqual(proc._rem_time_s, 1480)

    def test_clock_slots(self):
        from mfd_nav import _CLOCK_SLOTS, _load_clock_templates
        bank = _load_clock_templates()
        for value in range(0, 1801, 13):
            im = _blank()
            for slot, (x, y) in enumerate(_CLOCK_SLOTS):
                digit = int(f"{value//60:02d}{value%60:02d}"[slot])
                im[93:102, x:y] = (128 + 300 * bank[slot, digit, :, :, None]).clip(0, 255)
            self.assertEqual(read_remaining_time_s(im), value)

    def test_detect_tire_wear_fresh_vs_worn(self):
        fresh = _blank()
        # White vertical bars in all 4 boxes
        fresh[480:498, 192:202] = (230, 230, 230)
        fresh[480:498, 233:243] = (230, 230, 230)
        fresh[507:525, 192:202] = (230, 230, 230)
        fresh[507:525, 233:243] = (230, 230, 230)
        w0 = detect_tire_wear(fresh)
        self.assertEqual(w0["max"], 0.0)

        worn = fresh.copy()
        # Turn front tires bright red (BGR = 0,0,230)
        worn[480:498, 192:202] = (0, 0, 230)
        worn[480:498, 233:243] = (0, 0, 230)
        w1 = detect_tire_wear(worn)
        self.assertGreater(w1["front_max"], 0.85)
        self.assertEqual(w1["rear_max"], 0.0)

    def test_wear_fills_down_from_top_in_960x540_feed(self):
        im = _blank()
        im[480:489, 192:202] = (0, 0, 185)
        im[489:498, 192:202] = 255
        im[507:525, 233:243] = (0, 0, 185)
        im[493:498, 233:243] = (0, 0, 185)  # isolated lower reflection
        wear = detect_tire_wear(im)
        self.assertEqual((wear["fl"], wear["fr"], wear["rr"]), (.5, 0, 1))

    def test_green_only_fuel_gauge(self):
        im = _blank()
        im[434:438, 452:507] = (45, 200, 45)
        im[446:450, 439:450] = (45, 200, 45)
        im[446:450, 510:521] = (45, 200, 45)
        self.assertNotEqual(detect_mfd_page(im), "fuel_map")
        im[471:474, 421:446] = 235
        im[471:474, 512:531] = 235
        self.assertEqual(detect_mfd_page(im), "fuel_map")

    def test_detect_mfd_pages(self):
        fm = _blank()
        fm[430:460, 460:475] = (40, 220, 40)  # green LEAN
        fm[460:490, 460:475] = (20, 20, 230)  # red POWER
        self.assertEqual(detect_mfd_page(fm), "fuel_map")

        bb = _blank()
        bb[430:455, 450:510] = (10, 10, 225)  # red arc
        self.assertEqual(detect_mfd_page(bb), "brake_balance")

        td = _blank()
        td[430:455, 450:510] = (10, 220, 235)  # yellow arc
        self.assertEqual(detect_mfd_page(td), "torque_dist")

        self.assertEqual(detect_mfd_page(_blank()), "other")

        # Session Best page: green "Best Lap" box on left + red "+delta" box on right -> must NOT be fuel_map!
        sb = _blank()
        sb[485:505, 420:455] = (40, 220, 40)   # green left box
        sb[470:490, 505:540] = (20, 20, 230)   # red right delta box
        self.assertEqual(detect_mfd_page(sb), "other")

    def test_navigate_to_fuel_map_skips_torque_and_brake(self):
        td = _blank()
        td[430:455, 450:510] = (10, 220, 235)
        bb = _blank()
        bb[430:455, 450:510] = (10, 10, 225)
        fm = _blank()
        fm[430:460, 460:475] = (40, 220, 40)
        fm[460:490, 460:475] = (20, 20, 230)

        seq = [_blank(), td, bb, fm]
        state = {"i": 0}
        presses = []

        def cap():
            return seq[min(state["i"], len(seq) - 1)]

        def press(btn):
            presses.append(btn)
            state["i"] += 1

        ok, taps = navigate_to_fuel_map(cap, press, max_taps=6, sleep_fn=lambda _: None)
        self.assertTrue(ok)
        self.assertEqual(taps, 3)
        self.assertEqual(presses, ["left", "left", "left"])

    def test_estimate_total_laps_dry_vs_rain(self):
        # Lap 1 start, 30:00 left, dry 4'45 (285s) -> 7 laps
        self.assertEqual(estimate_total_laps(1, 0.0, 1800.0, avg_lap_s=285.0), 7)
        # Lap 4 start, 14:12 left (852s), wet 5'15 (315s) -> 6 laps (L4, L5, L6)
        self.assertEqual(estimate_total_laps(4, 0.0, 852.0, avg_lap_s=315.0), 6)
        # Lap 5 start, 08:59 left (539s), wet 5'15 (315s) -> 6 laps (L5, L6)
        self.assertEqual(estimate_total_laps(5, 0.0, 539.0, avg_lap_s=315.0), 6)
        # Lap 6 start, 03:30 left (210s) -> final lap = 6
        self.assertEqual(estimate_total_laps(6, 0.0, 210.0, avg_lap_s=290.0), 6)


if __name__ == "__main__":
    unittest.main()
