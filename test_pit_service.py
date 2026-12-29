import unittest

from pit_service import drain_latest_packet, plan_pit_service


class _FakeTel:
    def __init__(self, pkts):
        self._pkts = list(pkts)

    def poll(self):
        return self._pkts.pop(0) if self._pkts else None


class TestPitService(unittest.TestCase):
    def test_two_laps_left_refuels_to_exact_target(self):
        plan = plan_pit_service(fuel_pct=11.0, laps_left=2, fuel_per_lap=18.5, reserve_pct=8.0)
        self.assertTrue(plan["change_tires"])
        self.assertFalse(plan["skip_refuel"])
        self.assertAlmostEqual(plan["target_fuel_pct"], 45.0, delta=0.1)

    def test_enough_fuel_skips_refuel(self):
        plan = plan_pit_service(fuel_pct=65.0, laps_left=2, fuel_per_lap=18.5, reserve_pct=8.0)
        self.assertTrue(plan["skip_refuel"])
        self.assertEqual(plan["target_fuel_pct"], 0.0)


    def test_do_not_confirm_unchanged_tires(self):
        import numpy as np
        from pit_service import im_selected, verify_tire_change
        im = np.zeros((540, 960, 3), dtype=np.uint8)
        im[485:522, 410:550] = 220
        self.assertFalse(im_selected(im))
        im[485:522, 410:550] = 0
        im[390:465, 530:630] = 205
        self.assertTrue(im_selected(im))
        worn = [[.778, .667, .667, .556]] * 3
        self.assertFalse(verify_tire_change(worn, worn))
        self.assertFalse(verify_tire_change(worn, []))
        self.assertTrue(verify_tire_change(worn, [[0, 0, 0, 0]] * 3))

    def test_dont_change_never_receives_cross(self):
        import sys
        import async_runner
        import numpy as np
        from unittest.mock import Mock, patch, call
        from pit_service import execute_pit_stop
        menu, tel = Mock(), Mock()
        menu.press.return_value = "OK"
        tel.wait_fresh.return_value = (None, False)
        im = np.zeros((540, 960, 3), dtype=np.uint8)
        im[485:522, 410:550] = 220
        with patch.dict(sys.modules, {"menu": menu, "video": Mock()}), \
             patch("async_runner.capture_obs_frame", return_value=(1, im)), \
             patch("pit_service.time.sleep"):
            result = execute_pit_stop("mock", 4, telemetry=tel, unpause_first=False)
        self.assertFalse(result["rolling_exit"])
        self.assertEqual(menu.press.call_args_list, [call("up")] * 3)

    def test_rolling_exit_keeps_driver_session(self):
        from unittest.mock import Mock, patch, call
        import sys
        import async_runner  # Load torch outside the temporary module registry.
        from pit_service import execute_pit_stop
        tel, menu = Mock(), Mock()
        menu.press.return_value = "OK"
        entry = dict(fuel_pct=8, speed_kph=70, on_track=True)
        packets = [entry, entry, dict(entry, speed_kph=0, fuel_pct=94),
                   dict(entry, speed_kph=55, fuel_pct=100)]
        tel.wait_fresh.side_effect = [(p, True) for p in packets]
        with patch.dict(sys.modules, {"menu": menu, "video": Mock()}), \
             patch("async_runner.capture_obs_frame", return_value=(1, None)), \
             patch("pit_service.im_selected", return_value=True), \
             patch("pit_service.pit_autodrive_active", return_value=True), \
             patch("pit_service.time.sleep"):
            result = execute_pit_stop("mock", 4, fuel_per_lap=33, telemetry=tel,
                                      unpause_first=False, pause_on_exit=False)
        self.assertTrue(result["rolling_exit"])
        self.assertEqual(menu.press.call_args_list, [call("up"), call("cross")])
        tel.close.assert_not_called()

    def test_r92cp_three_laps_left_target(self):
        plan = plan_pit_service(fuel_pct=7.0, laps_left=3, fuel_per_lap=23.0, reserve_pct=6.0)
        self.assertTrue(plan["change_tires"])
        self.assertAlmostEqual(plan["target_fuel_pct"], 75.0, delta=0.1)

    def test_drain_latest_packet_discards_stale_backlog(self):
        tel = _FakeTel([{"fuel_pct": 10.0}, {"fuel_pct": 45.0}, {"fuel_pct": 76.2}])
        pkt = drain_latest_packet(tel)
        self.assertEqual(pkt["fuel_pct"], 76.2)
        self.assertIsNone(drain_latest_packet(tel))


if __name__ == "__main__":
    unittest.main()
