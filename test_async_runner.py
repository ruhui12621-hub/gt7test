import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from async_runner import ProcessVisionWorker, VisionWorker, run_60hz_session


class _DummyDriver:
    def __init__(self, log):
        self.log = log

    def __enter__(self):
        return self

    def close(self):
        pass

    def __exit__(self, *args):
        pass

    def update(self, steer, gas, brake, lease_ms=150):
        self.log.append((steer, gas, brake, lease_ms))


class _DummyMenu:
    def __init__(self):
        self.cmds = []
        self.presses = []

    def call(self, cmd):
        return "READY"

    def press(self, btn):
        self.presses.append(btn)
        return "OK"

    def Driver(self):
        return _DummyDriver(self.cmds)


class _DummyVideo:
    def __init__(self):
        self.seq = 0
        self.raw = np.full((540, 960, 4), 40, dtype=np.uint8)
        # Draw red tachometer arc so is_bumper_cam returns True
        self.raw[410:440, 620:660] = (230, 0, 0, 255)

    def capture(self, timeout=0.35):
        self.seq += 1
        time.sleep(0.03)  # Simulate slow ~30 Hz OBS capture
        return {"frame": self.seq, "width": 960, "height": 540, "age_ms": 5}, self.raw.tobytes()


class _DummyTel:
    def __init__(self):
        self.i = 0

    def poll(self):
        self.i += 1
        return {
            "x": float(self.i) * 1.0,
            "z": 0.0,
            "vx": 50.0,
            "vz": 0.0,
            "speed_kph": 180.0,
            "yaw_rate": 0.0,
            "front_slip": 0.0,
            "rear_slip": 0.0,
            "fuel_pct": 80.0,
            "lap": 1,
            "car_id": 210,
            "on_track": True,
            "paused": False,
        }


class TestAsyncRunner(unittest.TestCase):
    def test_race_finish_releases_driver_without_options(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            s = np.arange(0, 1000, dtype=np.float64)
            tmap = td / "track.npz"
            np.savez(tmap, s=s, x=s, z=s*0, kappa=s*0)
            menu = _DummyMenu()
            with patch("async_runner._RaceFinishGuard.update", side_effect=[False, True]):
                result = run_60hz_session(
                    td / "sess", tmap, seconds=1.0, auto_strategy=True,
                    total_laps=0, one_lap=False, menu_mod=menu,
                    video_mod=_DummyVideo(), tel_obj=_DummyTel(),
                )
            self.assertTrue(result["finished"])
            self.assertEqual(menu.presses, ["cross"])
            self.assertEqual(result["ticks"], 1)

    def test_decoupled_60hz_loop_runs_faster_than_vision(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            # Straight 1000m synthetic track
            s = np.arange(0, 1000, dtype=np.float64)
            x = s.copy()
            z = np.zeros_like(s)
            k = np.zeros_like(s)
            tmap = td / "track.npz"
            np.savez(tmap, s=s, x=x, z=z, kappa=k)

            menu = _DummyMenu()
            vid = _DummyVideo()
            tel = _DummyTel()
            res = run_60hz_session(
                td / "sess",
                tmap,
                seconds=0.35,
                one_lap=False,
                auto_strategy=False,
                menu_mod=menu,
                video_mod=vid,
                tel_obj=tel,
            )
            # Even though dummy OBS video is ~30 Hz, 60 Hz UDP loop should log >15 ticks in 0.35s
            self.assertGreater(res["ticks"], 12)
            self.assertTrue(res["csv_path"].exists())
            self.assertIn("options", menu.presses)

    def test_event_driven_wait_fresh_and_nonblocking_sender(self):
        class _EventTel(_DummyTel):
            def wait_fresh(self, timeout=0.025):
                time.sleep(0.012)
                return self.poll(), True

        class _SlowDriver(_DummyDriver):
            def update(self, steer, gas, brake, lease_ms=150):
                time.sleep(0.025)  # Slower than 60 Hz; must NOT block the main MPC loop
                super().update(steer, gas, brake, lease_ms=lease_ms)

        class _SlowMenu(_DummyMenu):
            def Driver(self):
                return _SlowDriver(self.cmds)

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            s = np.arange(0, 1000, dtype=np.float64)
            tmap = td / "track.npz"
            np.savez(tmap, s=s, x=s.copy(), z=np.zeros_like(s), kappa=np.zeros_like(s))
            menu = _SlowMenu()
            res = run_60hz_session(
                td / "sess",
                tmap,
                seconds=0.30,
                one_lap=False,
                auto_strategy=False,
                menu_mod=menu,
                video_mod=_DummyVideo(),
                tel_obj=_EventTel(),
            )
            # Even with 25ms slow driver IPC, event-driven loop should complete >=15 ticks in 0.30s
            self.assertGreaterEqual(res["ticks"], 15)
            self.assertGreater(len(menu.cmds), 0)

    def test_process_vision_worker_isolated_spawn(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            # Write a tiny picklable/importable mock video module on sys.path
            (td / "mock_vid_mod.py").write_text(
                "import numpy as np\n"
                "_seq = 0\n"
                "_raw = np.full((540, 960, 4), 40, dtype=np.uint8)\n"
                "_raw[410:440, 620:660] = (230, 0, 0, 255)\n"
                "def capture(timeout=0.35):\n"
                "    global _seq\n"
                "    _seq += 1\n"
                "    return {'frame': _seq, 'width': 960, 'height': 540, 'age_ms': 1}, _raw.tobytes()\n",
                encoding="utf-8",
            )
            import sys
            sys.path.insert(0, str(td))
            worker = ProcessVisionWorker(save_dir=td, save_hz=0.0, video_mod_name="mock_vid_mod")
            try:
                worker.start()
                worker.update_nav(220.0, 0.001, 0.002, 2.5, 2.5)
                deadline = time.monotonic() + 8.0
                snap = worker.snapshot()
                while snap.frame_seq < 1 and time.monotonic() < deadline:
                    time.sleep(0.05)
                    snap = worker.snapshot()
                self.assertGreaterEqual(snap.frame_seq, 1)
                self.assertTrue(snap.bumper_cam)
                self.assertEqual(snap.mpc_mode, "clear")
            finally:
                worker.stop()
                if str(td) in sys.path:
                    sys.path.remove(str(td))

    def test_auto_ilc_loop_hot_reloads_and_persists_3d_slope(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            s = np.arange(0, 600, dtype=np.float64)
            tmap = td / "ilc_track.npz"
            np.savez(tmap, s=s, x=s, z=np.zeros_like(s), kappa=np.full_like(s, 0.002), mu_map=np.full_like(s, 0.95))

            class _TwoLapTel:
                def __init__(self):
                    self.k = 0
                def poll(self):
                    self.k += 1
                    lap = 1 if self.k <= 40 else 2
                    si = float((self.k * 12) % 580)
                    return {
                        "x": si, "y": 15.0 - 0.04 * si, "z": 0.2, "vx": 40.0, "vz": 0.0,
                        "speed_kph": 144.0, "yaw_rate": 0.0, "front_slip": -0.02, "rear_slip": 0.02,
                        "fuel_pct": 95.0, "lap": lap, "car_id": 210, "on_track": True, "paused": False,
                    }

            res = run_60hz_session(
                td / "ilc_sess",
                tmap,
                seconds=1.2,
                auto_ilc_loop=True,
                max_ilc_laps=1,
                ilc_min_samples=35,
                menu_mod=_DummyMenu(),
                video_mod=_DummyVideo(),
                tel_obj=_TwoLapTel(),
            )
            self.assertEqual(len(res["ilc_history"]), 1)
            self.assertTrue(res["ilc_history"][0]["learned_3d_slope"])
            with np.load(tmap) as loaded:
                self.assertIn("y", loaded.files)
                self.assertIn("slope", loaded.files)

    def test_auto_ilc_reset_heal_cuts_local_mu_map(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            s = np.arange(0, 1000, dtype=np.float64)
            tmap = td / "heal_track.npz"
            np.savez(tmap, s=s, x=s, z=np.zeros_like(s), kappa=np.full_like(s, 0.002), mu_map=np.full_like(s, 0.95))

            class _ResetTel:
                def __init__(self):
                    self.k = 0
                def poll(self):
                    self.k += 1
                    # Advance to 500m then teleport back to 420m (simulating GT7 off-track reset)
                    si = 480.0 + self.k * 2.0 if self.k < 12 else 420.0 + (self.k - 12) * 2.0
                    return {
                        "x": si, "y": 0.0, "z": 0.0, "vx": 30.0, "vz": 0.0,
                        "speed_kph": 108.0, "yaw_rate": 0.0, "front_slip": 0.0, "rear_slip": 0.0,
                        "fuel_pct": 100.0, "lap": 0, "car_id": 210, "on_track": True, "paused": False,
                    }

            run_60hz_session(
                td / "heal_sess",
                tmap,
                seconds=0.35,
                auto_ilc_loop=True,
                max_ilc_laps=1,
                ilc_min_samples=500,
                menu_mod=_DummyMenu(),
                video_mod=_DummyVideo(),
                tel_obj=_ResetTel(),
            )
            with np.load(tmap) as loaded:
                # 300..580m around the 500m reset point should have been cut by -14%
                self.assertLess(float(loaded["mu_map"][450]), 0.85)
                self.assertAlmostEqual(float(loaded["mu_map"][100]), 0.95, places=3)


if __name__ == "__main__":
    unittest.main()
