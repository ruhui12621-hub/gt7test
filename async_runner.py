"""Decoupled 60 Hz UDP motion control loop + 15 Hz asynchronous vision perception thread.

Eliminates the 5-20 Hz OBS video-capture bottleneck from the closed-loop steering/throttle/brake
controller:
  - Main thread runs at ~60 Hz (~16.7 ms) directly on Salsa20 UDP telemetry (position, velocity,
    yaw_rate, 4-wheel slip ratios, fuel_pct, car_id) -> menu.Driver().update().
  - Background VisionWorker thread runs at ~15-20 Hz on OBS frames -> TrafficMPC, wetness,
    4-wheel HUD tire wear, pit modal detection, Bumper Cam verification, and MFD page detection.
  - Logs full 60 Hz telemetry to `udp_60hz.csv` for 1-lap online Vehicle ID and automatic ILC.
"""

import argparse
import csv
import ctypes
import inspect
import multiprocessing as mp
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path


def _driver_supports_button(driver):
    try:
        return "button" in inspect.signature(driver.update).parameters
    except Exception:
        return False


class _AsyncDriverSender:
    """Non-blocking latest-command sender so Named Pipe / Qt stalls never block the 60 Hz MPC loop."""

    def __init__(self, driver, supports_button=False):
        self._driver = driver
        self.supports_button = bool(supports_button)
        self._lock = threading.Lock()
        self._ev = threading.Event()
        self._stop = threading.Event()
        self._pending = None
        self._error = None
        self._thread = threading.Thread(target=self._loop, name="DriverSender", daemon=True)
        self._thread.start()

    def submit(self, steer, gas, brake, lease_ms=150, button=None):
        with self._lock:
            if self._error is not None:
                err = self._error
                self._error = None
                raise err
            self._pending = (int(steer), int(gas), int(brake), int(lease_ms), button)
            self._ev.set()

    def _loop(self):
        while not self._stop.is_set():
            if not self._ev.wait(timeout=0.05):
                continue
            with self._lock:
                item = self._pending
                self._pending = None
                self._ev.clear()
            if item is None:
                continue
            steer, gas, brake, lease_ms, button = item
            try:
                if button is not None and self.supports_button:
                    self._driver.update(steer, gas, brake, lease_ms=lease_ms, button=button)
                else:
                    self._driver.update(steer, gas, brake, lease_ms=lease_ms)
            except OSError as exc:
                if button is not None and "INVALID" in str(exc):
                    self.supports_button = False
                    try:
                        self._driver.__enter__()
                        self._driver.update(steer, gas, brake, lease_ms=lease_ms)
                    except Exception as exc2:
                        with self._lock:
                            self._error = exc2
                else:
                    with self._lock:
                        self._error = exc
            except Exception as exc:
                with self._lock:
                    self._error = exc

    def stop(self):
        self._stop.set()
        self._ev.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

import cv2
import numpy as np

from auto_ilc import ilc_update_from_samples, save_track_npz_atomic
from camera_view import ensure_bumper_cam, is_bumper_cam
from gt7_telemetry import GT7Telemetry
from mfd_nav import (
    detect_mfd_page,
    detect_tire_wear,
    estimate_total_laps,
    navigate_to_fuel_map,
    read_race_rank,
    read_remaining_time_s,
)
from pit_control import (
    compute_pit_speed_profile,
    pit_autodrive_active,
    pit_waypoint_command,
)
from pit_service import execute_pit_stop
from strategy_model import apply_fuel_map_mfd, plan_race_stints, recommend_live_fm
from tire_plan import aquaplane_cap_kph, wet_mu, wetness
from traffic_model import TrafficMPC, load_default_detector
from mpc_driver import MPCTrackDriver
from udp_driver import UDPTrackDriver


@dataclass(frozen=True)
class VisionSnapshot:
    lat_bias_m: float = 0.0
    gas_cap: int = 255
    brake_min: int = 0
    mpc_mode: str = "clear"
    wetness: float = 0.0
    tire_wear: float = 0.0
    front_wear: float = 0.0
    pit_modal: bool = False
    bumper_cam: bool = True
    mfd_page: str = "other"
    rem_time_s: float = -1.0
    frame_seq: int = 0
    ts: float = 0.0
    obs_active: bool = False
    obs_ds: float = 85.0
    obs_dy: float = 0.0
    obs_v_ms: float = 60.0
    obs_a_ms2: float = 0.0
    obs_left_occ: bool = False
    obs_right_occ: bool = False
    obs_pass_side: int = 0
    rank: int = 0


class RankGuard:
    """Use only fresh observations. Brief rank-change flashes do not count as passes."""
    def __init__(self):
        self.best = self.candidate = self.loss = self.last_valid = self.seq = None

        self.quiet_until = 0.0

    def pit_exit(self, t):
        self.quiet_until = t + 30.0
        self.best = self.loss = self.candidate = self.last_valid = None

    def update(self, t, seq, rank, *, pit_approach=False):
        if pit_approach or t < self.quiet_until:
            # Do not carry a pre-service baseline or pending loss into racing.
            self.best = self.loss = self.candidate = self.last_valid = None
            self.seq = seq
            return False
        if seq == self.seq or not 1 <= rank <= 20:
            return False
        self.seq = seq
        if self.last_valid is None or t - self.last_valid > 0.4:
            self.candidate = self.loss = None
        self.last_valid = t
        if self.best is not None and rank > self.best:
            self.candidate = None
            if self.loss is None:
                self.loss = t
            return t - self.loss >= 1.0
        self.loss = None
        if rank == self.best:
            self.candidate = None
        elif self.candidate != rank:
            self.candidate, self.since = rank, t
        elif t - self.since >= 0.45:
            self.best, self.candidate = rank, None
        return False


class _RaceFinishGuard:
    """Le Mans timed event: expiry alone does not end the current lap."""

    def __init__(self):
        self.lap = self.seq = self.zero_since = self.last_zero = None
        self.prev_s = 0.0

    def update(self, t, lap, s_m, vis):
        # GT7 advances the lap counter just BEFORE the map wraps. Require
        # a confirmed zero clock on the outgoing lap, away from pit entry.
        if self.lap is not None and lap != self.lap:
            if (lap == self.lap + 1 and self.lap >= 5 and self.prev_s >= 13300
                    and self.zero_since is not None and t - self.last_zero < 2
                    and self.last_zero - self.zero_since >= 2):
                return True
            self.zero_since = self.last_zero = None
        self.lap, self.prev_s = lap, s_m
        if vis.frame_seq > 0 and vis.frame_seq != self.seq:
            self.seq = vis.frame_seq
            if vis.rem_time_s > 0:
                self.zero_since = self.last_zero = None
            elif vis.rem_time_s == 0:
                if self.last_zero is None or t - self.last_zero > 1:
                    self.zero_since = t
                self.last_zero = t
        return False


def yellow_flag(im):
    """Two yellow end caps on the GT7 caution banner at 960x540."""
    for x in (347, 607):
        b, g, r = im[70:84, x:x+6].mean(axis=(0, 1))
        if min(g, r) < 95 or abs(r - g) > 32 or b > .42 * min(r, g):
            return False
    return True


class _VisionProcessor:
    """Shared stateful 15-20 Hz HUD + TrafficMPC processor (used by both thread and process workers)."""

    def __init__(self, traffic_mpc=None, save_dir=None, save_hz=1.0, resume_hud=None):
        self.traffic_mpc = traffic_mpc
        self.save_dir = Path(save_dir) if save_dir else None
        self.save_hz = float(save_hz)
        self._smooth_wet = None
        self._smooth_wear = 0.0
        self._smooth_front_wear = 0.0
        self._wet_buf = []
        self._wear_buf = []
        self._fwear_buf = []
        if resume_hud is not None:
            if len(resume_hud) != 3 or not all(0 <= x <= 1 for x in resume_hud):
                raise ValueError("Expected wetness, max wear and front wear fractions")
            self._smooth_wet, self._smooth_wear, self._smooth_front_wear = resume_hud
        self._last_hud_t = None
        self._rem_time_s = -1.0
        self._rem_buf = []
        self._rem_seen = None
        self._rank = 0
        self._rank_time = -10.0
        self._rank_buf = []
        self._last_save = -1.0
        self._save_idx = 0

    def _update_clock(self, t, raw):
        # Vote on the finish timestamp, not the changing seconds digit.
        self._rem_buf = [(ts, end) for ts, end in self._rem_buf if t - ts < 2.5]
        if raw is not None:
            self._rem_buf.append((t, t + raw))
            self._rem_buf = self._rem_buf[-7:]
        if self._rem_seen is not None and t - self._rem_seen > 4:
            self._rem_time_s = -1.0
            self._rem_seen = None
        if raw is None or len(self._rem_buf) < 3:
            return
        ends = np.array([end for _, end in self._rem_buf])
        end = float(np.median(ends))
        if abs(t + raw - end) > 1.2 or np.count_nonzero(abs(ends - end) <= 1.2) < 3:
            return
        if self._rem_seen is not None and abs(end - self._rem_seen - self._rem_time_s) > 2:
            return
        self._rem_seen = t
        self._rem_time_s = max(0.0, round(end - t))

    def process(self, seq, im, t, v_kph, k_cur, k_ahd, room_l, room_r):
        lat_bias, gas_cap, brk_min, mode = (0.0, 255, 0, "clear")
        if self.traffic_mpc is not None:
            lat_bias, gas_cap, brk_min, mode = self.traffic_mpc.step(
                t,
                im,
                v_kph,
                k_cur,
                kappa_ahead=k_ahd,
                wetness=float(self._smooth_wet or 0.0),
                room_left_m=room_l,
                room_right_m=room_r,
            )

        hud_dt = 0.07 if self._last_hud_t is None else float(np.clip(t - self._last_hud_t, 0.01, 0.5))
        self._last_hud_t = t

        # Rolling median (45 frames ~3s) + physical rate clamp: rejects transient blue Le Mans curbs
        # passing behind the transparent wetness bar (which caused 0.00 -> 0.48 dry-track false spikes).
        w_raw = wetness(im)
        if w_raw is not None:
            self._wet_buf.append(float(w_raw))
            if len(self._wet_buf) > 45:
                self._wet_buf.pop(0)
            w_med = float(np.median(self._wet_buf))
            if self._smooth_wet is None:
                self._smooth_wet = w_med
            else:
                max_dw = 0.04 * hud_dt
                self._smooth_wet = float(np.clip(w_med, self._smooth_wet - max_dw, self._smooth_wet + max_dw))

        # Rolling median (45 frames ~3s) + physical rate clamp: rejects red braking-zone road stripes
        # passing behind the transparent tire bars (which caused 0.23 -> 0.76 transient spikes).
        wear = detect_tire_wear(im)
        self._wear_buf.append(float(wear["max"]))
        self._fwear_buf.append(float(wear["front_max"]))
        if len(self._wear_buf) > 45:
            self._wear_buf.pop(0)
            self._fwear_buf.pop(0)
        wear_med = float(np.median(self._wear_buf))
        fwear_med = float(np.median(self._fwear_buf))
        max_tw = 0.025 * hud_dt
        self._smooth_wear = float(np.clip(wear_med, self._smooth_wear - max_tw, self._smooth_wear + max_tw))
        self._smooth_front_wear = float(np.clip(fwear_med, self._smooth_front_wear - max_tw, self._smooth_front_wear + max_tw))
        pit_mod = pit_autodrive_active(im)
        bcam = is_bumper_cam(im)
        mfd = detect_mfd_page(im)
        self._update_clock(t, read_remaining_time_s(im))

        rk = read_race_rank(im)
        if t - self._rank_time > 0.4:
            self._rank_buf.clear()
            self._rank = 0
        if rk is not None:
            self._rank_time = t
            self._rank_buf.append(int(rk))
            if len(self._rank_buf) > 5:
                self._rank_buf.pop(0)
            if len(self._rank_buf) >= 3:
                self._rank = int(round(float(np.median(self._rank_buf))))

        if self.save_dir is not None and self.save_hz > 0 and (t - self._last_save) >= (1.0 / self.save_hz):
            self._last_save = t
            cv2.imwrite(str(self.save_dir / f"v_{self._save_idx:04d}.jpg"), im)
            self._save_idx += 1

        obs_st = (
            self.traffic_mpc.obstacle_state()
            if (self.traffic_mpc is not None and hasattr(self.traffic_mpc, "obstacle_state"))
            else {}
        )
        if bcam and yellow_flag(im):
            # Hold the line and leave room to slow without reducing any
            # collision-avoidance braking requested by TrafficMPC.
            lat_bias, mode = 0.0, "yellow"
            gap = obs_st.get("ds", 85.0) if obs_st.get("active") else 85.0
            close = gap < max(10.0, .38 * v_kph)
            gas_cap = min(gas_cap, 0 if close else 108)
            if close and v_kph > 3.6 * obs_st.get("v_obs", 60) + 3:
                brk_min = max(brk_min, 112)
        return VisionSnapshot(
            lat_bias_m=float(lat_bias),
            gas_cap=int(gas_cap),
            brake_min=int(brk_min),
            mpc_mode=str(mode),
            wetness=float(self._smooth_wet or 0.0),
            tire_wear=float(self._smooth_wear),
            front_wear=float(self._smooth_front_wear),
            pit_modal=bool(pit_mod),
            bumper_cam=bool(bcam),
            mfd_page=str(mfd),
            rem_time_s=float(self._rem_time_s),
            frame_seq=int(seq),
            ts=float(t),
            obs_active=bool(obs_st.get("active", False)),
            obs_ds=float(obs_st.get("ds", 85.0)),
            obs_dy=float(obs_st.get("dy", 0.0)),
            obs_v_ms=float(obs_st.get("v_obs", 60.0)),
            obs_a_ms2=float(obs_st.get("a_obs", 0.0)),
            obs_left_occ=bool(obs_st.get("left_occ", False)),
            obs_right_occ=bool(obs_st.get("right_occ", False)),
            obs_pass_side=int(obs_st.get("pass_side", 0)),
            rank=int(self._rank) if rk is not None else 0,
        )


def _set_process_priority_win32(priority_class):
    if sys.platform != "win32":
        return
    try:
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), int(priority_class))
    except Exception:
        pass


def _vision_process_main(nav_buf, snap_num, snap_mode, snap_mfd, stop_ev, save_dir_str, save_hz, video_mod_name, extra_paths, resume_hud=None):
    """Isolated OS process running 15-20 Hz OpenCV + PyTorch vision with zero GIL contention."""
    for p in extra_paths:
        if p and p not in sys.path:
            sys.path.insert(0, p)
    _set_process_priority_win32(0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
    cv2.setNumThreads(1)
    try:
        import torch as _torch
        _torch.set_num_threads(1)
    except Exception:
        pass
    import importlib
    video_mod = importlib.import_module(video_mod_name)
    traffic_mpc = TrafficMPC(load_default_detector())
    proc = _VisionProcessor(traffic_mpc=traffic_mpc, save_dir=save_dir_str, save_hz=save_hz, resume_hud=resume_hud)
    t0 = time.monotonic()
    last_seq = -1
    while not stop_ev.is_set():
        try:
            seq, im = capture_obs_frame(video_mod)
        except Exception:
            time.sleep(0.02)
            continue
        if seq == last_seq or im is None:
            time.sleep(0.01)
            continue
        last_seq = seq
        t = time.monotonic() - t0
        with nav_buf.get_lock():
            v_kph, k_cur, k_ahd, room_l, room_r = nav_buf[0], nav_buf[1], nav_buf[2], nav_buf[3], nav_buf[4]
        snap = proc.process(seq, im, t, v_kph, k_cur, k_ahd, room_l, room_r)
        mode_b = snap.mpc_mode.encode("ascii", errors="ignore")[:31]
        mfd_b = snap.mfd_page.encode("ascii", errors="ignore")[:15]
        with snap_num.get_lock():
            snap_num[0] = snap.lat_bias_m
            snap_num[1] = float(snap.gas_cap)
            snap_num[2] = float(snap.brake_min)
            snap_num[3] = snap.wetness
            snap_num[4] = snap.tire_wear
            snap_num[5] = snap.front_wear
            snap_num[6] = 1.0 if snap.pit_modal else 0.0
            snap_num[7] = 1.0 if snap.bumper_cam else 0.0
            snap_num[8] = snap.rem_time_s
            snap_num[9] = float(snap.frame_seq)
            snap_num[10] = snap.ts
            snap_num[11] = 1.0 if snap.obs_active else 0.0
            snap_num[12] = snap.obs_ds
            snap_num[13] = snap.obs_dy
            snap_num[14] = snap.obs_v_ms
            snap_num[15] = snap.obs_a_ms2
            snap_num[16] = float((1 if snap.obs_left_occ else 0) | (2 if snap.obs_right_occ else 0))
            snap_num[17] = float(snap.obs_pass_side)
            snap_num[18] = float(snap.rank)
            snap_mode.value = mode_b
            snap_mfd.value = mfd_b


class ProcessVisionWorker:
    """Isolated-process 15-20 Hz vision worker: completely eliminates Python GIL contention."""

    def __init__(self, save_dir=None, save_hz=1.0, video_mod_name="video", resume_hud=None):
        self._resume_hud = resume_hud
        self._ctx = mp.get_context("spawn")
        self._nav_buf = self._ctx.Array("d", [100.0, 0.0, 0.0, 3.2, 3.2])
        self._snap_num = self._ctx.Array(
            "d",
            [0.0, 255.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 85.0, 0.0, 60.0, 0.0, 0.0, 0.0, 0.0],
        )
        self._snap_mode = self._ctx.Array("c", 32)
        self._snap_mode.value = b"clear"
        self._snap_mfd = self._ctx.Array("c", 16)
        self._snap_mfd.value = b"other"
        self._stop_ev = self._ctx.Event()
        self._save_dir_str = str(save_dir) if save_dir else None
        self._save_hz = float(save_hz)
        self._video_mod_name = str(video_mod_name)
        self._proc = None

    def update_nav(self, v_kph, kappa_cur, kappa_ahead, room_left_m=3.2, room_right_m=3.2):
        with self._nav_buf.get_lock():
            self._nav_buf[0] = float(v_kph)
            self._nav_buf[1] = float(kappa_cur)
            self._nav_buf[2] = float(kappa_ahead)
            self._nav_buf[3] = float(room_left_m)
            self._nav_buf[4] = float(room_right_m)

    def snapshot(self):
        with self._snap_num.get_lock():
            return VisionSnapshot(
                lat_bias_m=float(self._snap_num[0]),
                gas_cap=int(self._snap_num[1]),
                brake_min=int(self._snap_num[2]),
                mpc_mode=self._snap_mode.value.decode("ascii", errors="ignore") or "clear",
                wetness=float(self._snap_num[3]),
                tire_wear=float(self._snap_num[4]),
                front_wear=float(self._snap_num[5]),
                pit_modal=bool(self._snap_num[6] >= 0.5),
                bumper_cam=bool(self._snap_num[7] >= 0.5),
                mfd_page=self._snap_mfd.value.decode("ascii", errors="ignore") or "other",
                rem_time_s=float(self._snap_num[8]),
                frame_seq=int(self._snap_num[9]),
                ts=float(self._snap_num[10]),
                obs_active=bool(self._snap_num[11] >= 0.5),
                obs_ds=float(self._snap_num[12]),
                obs_dy=float(self._snap_num[13]),
                obs_v_ms=float(self._snap_num[14]),
                obs_a_ms2=float(self._snap_num[15]),
                obs_left_occ=bool(int(self._snap_num[16]) & 1),
                obs_right_occ=bool(int(self._snap_num[16]) & 2),
                obs_pass_side=int(self._snap_num[17]),
                rank=int(self._snap_num[18]),
            )

    def start(self):
        self._proc = self._ctx.Process(
            target=_vision_process_main,
            args=(
                self._nav_buf,
                self._snap_num,
                self._snap_mode,
                self._snap_mfd,
                self._stop_ev,
                self._save_dir_str,
                self._save_hz,
                self._video_mod_name,
                tuple(sys.path),
                self._resume_hud,
            ),
            name="VisionProcess",
            daemon=True,
        )
        self._proc.start()

    def stop(self):
        self._stop_ev.set()
        if self._proc is not None:
            self._proc.join(timeout=2.5)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=1.0)


class VisionWorker:
    """In-process threaded 15-20 Hz vision worker (fallback for mock video_mod in unit tests)."""

    def __init__(self, capture_fn, traffic_mpc=None, save_dir=None, save_hz=1.0, resume_hud=None):
        self.capture_fn = capture_fn
        self._proc = _VisionProcessor(traffic_mpc=traffic_mpc, save_dir=save_dir, save_hz=save_hz, resume_hud=resume_hud)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._snap = VisionSnapshot()
        self._last_im = None
        self._nav_state = {"v_kph": 100.0, "kappa_cur": 0.0, "kappa_ahead": 0.0, "room_l": 3.2, "room_r": 3.2}
        self._thread = None
        self._t0 = time.monotonic()

    def update_nav(self, v_kph, kappa_cur, kappa_ahead, room_left_m=3.2, room_right_m=3.2):
        with self._lock:
            self._nav_state["v_kph"] = float(v_kph)
            self._nav_state["kappa_cur"] = float(kappa_cur)
            self._nav_state["kappa_ahead"] = float(kappa_ahead)
            self._nav_state["room_l"] = float(room_left_m)
            self._nav_state["room_r"] = float(room_right_m)

    def snapshot(self):
        with self._lock:
            return self._snap

    def last_frame(self):
        with self._lock:
            return self._last_im

    def start(self):
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._loop, name="VisionWorker", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)

    def _loop(self):
        last_seq = -1
        while not self._stop.is_set():
            try:
                seq, im = self.capture_fn()
            except Exception:
                time.sleep(0.02)
                continue
            if seq == last_seq or im is None:
                time.sleep(0.01)
                continue
            last_seq = seq
            t = time.monotonic() - self._t0

            with self._lock:
                v_kph = self._nav_state["v_kph"]
                k_cur = self._nav_state["kappa_cur"]
                k_ahd = self._nav_state["kappa_ahead"]
                room_l = self._nav_state["room_l"]
                room_r = self._nav_state["room_r"]

            snap = self._proc.process(seq, im, t, v_kph, k_cur, k_ahd, room_l, room_r)
            with self._lock:
                self._snap = snap
                self._last_im = im


_FRAME_BUF = None


def capture_obs_frame(video_mod):
    global _FRAME_BUF
    if hasattr(video_mod, "capture_into"):
        if _FRAME_BUF is None:
            _FRAME_BUF = bytearray(3840 * 2160 * 4)
        meta, nbytes = video_mod.capture_into(_FRAME_BUF, timeout=0.35)
        h, w = meta["height"], meta["width"]
        if abs(w / h - 16 / 9) > 0.01 or meta.get("age_ms", 0) > 400:
            raise RuntimeError("unexpected or stale video")
        rgba = np.frombuffer(_FRAME_BUF, np.uint8, count=nbytes).reshape(h, w, 4)
    else:
        meta, raw = video_mod.capture(timeout=0.35)
        h, w = meta["height"], meta["width"]
        if abs(w / h - 16 / 9) > 0.01 or meta.get("age_ms", 0) > 400:
            raise RuntimeError("unexpected or stale video")
        rgba = np.frombuffer(raw, np.uint8).reshape(h, w, 4)
    small = rgba if (w == 960 and h == 540) else cv2.resize(rgba, (960, 540), interpolation=cv2.INTER_AREA)
    return meta["frame"], cv2.cvtColor(small, cv2.COLOR_RGBA2BGR)


def run_60hz_session(
    session_dir,
    track_map,
    telemetry_ip="192.168.123.8",
    seconds=340.0,
    v_top=315.0,
    grip_scale=0.96,
    brake_scale=0.80,
    steer_scale=1.25,
    tire="IM",
    auto_mu=True,
    one_lap=True,
    rolling_start=False,
    auto_strategy=True,
    fuel_per_lap=None,
    initial_fm=1,
    pit_exit_grace=False,
    total_laps=0,
    pit_in=False,
    pit_laps_left=3,
    pit_tire_taps=1,
    tire_wear_pit_thresh=0.75,
    profile_path=None,
    use_mpc=True,
    stop_on_overtaken=False,
    auto_ilc_loop=False,
    max_ilc_laps=0,
    ilc_min_samples=1200,
    menu_mod=None,
    video_mod=None,
    tel_obj=None,
    resume_hud=None,
):
    """Run a decoupled 60 Hz UDP closed-loop session with isolated-process 15 Hz vision."""
    if resume_hud is not None:
        if rolling_start or len(resume_hud) != 3 or not all(0 <= x <= 1 for x in resume_hud):
            raise ValueError("Use three HUD fractions on a resume only")
    use_process_vision = (video_mod is None)
    if menu_mod is None:
        import menu as menu_mod
    if video_mod is None:
        import video as video_mod

    _set_process_priority_win32(0x00008000)  # ABOVE_NORMAL_PRIORITY_CLASS for 60 Hz control
    cv2.setNumThreads(1)
    try:
        import torch as _torch
        _torch.set_num_threads(1)
    except Exception:
        pass
    root = Path(session_dir)
    root.mkdir(parents=True, exist_ok=True)
    stop_file = root / "stoprun"
    stop_file.write_text("run")

    plan_fpl = 28.0
    # Optional per-car auto-calibrated profile JSON
    steer_v_knots, steer_s_knots, acc_v_knots, acc_a_knots, speed_caps, latency_s = None, None, None, None, None, 0.16
    if profile_path is not None and Path(profile_path).exists():
        import json
        prof = json.loads(Path(profile_path).read_text(encoding="utf-8"))
        v_top = float(prof.get("v_top_kph", v_top))
        brake_scale = float(prof.get("brake_scale", brake_scale))
        grip_scale = float(prof.get("grip_scale", grip_scale))
        plan_fpl = float(prof.get("fuel_per_lap_fm1", plan_fpl))
        latency_s = float(prof.get("latency_s", 0.16))
        if "steer_v_knots" in prof and "steer_s_knots" in prof:
            steer_v_knots = prof["steer_v_knots"]
            steer_s_knots = prof["steer_s_knots"]
            if max(steer_v_knots) >= 290.0:
                speed_caps = ()  # High-speed steering calibrated -> lift 245 km/h cap!
        if "acc_v_knots" in prof and "acc_a_knots" in prof:
            acc_v_knots = prof["acc_v_knots"]
            acc_a_knots = prof["acc_a_knots"]
        print(
            f"LOADED_PROFILE: {profile_path} v_top={v_top:.1f} brake={brake_scale:.2f} "
            f"grip={grip_scale:.2f} lat={latency_s:.3f}s ctrl={'LTV-MPC' if use_mpc else 'Stanley'}",
            flush=True,
        )

    drv_cls = MPCTrackDriver if use_mpc else UDPTrackDriver
    drv_extra = {"acc_v_knots": acc_v_knots, "acc_a_knots": acc_a_knots} if use_mpc else {}
    udp_drv = drv_cls.from_npz(
        track_map,
        v_top_kph=v_top,
        mu=wet_mu(tire, 0.0) if auto_mu else 1.0,
        grip_scale=grip_scale,
        brake_scale=brake_scale,
        steer_scale=steer_scale,
        steer_v_knots=steer_v_knots,
        steer_s_knots=steer_s_knots,
        speed_caps=speed_caps,
        latency_s=latency_s,
        **drv_extra,
    )
    pit_wps_path = Path(__file__).with_name("pit_waypoints.npy")
    pit_wps = np.load(pit_wps_path) if pit_wps_path.exists() else None

    tel = tel_obj if tel_obj is not None else GT7Telemetry(telemetry_ip, timeout=0.002)
    if tel_obj is None and hasattr(tel, "set_nonblocking"):
        tel.set_nonblocking()
    # Enable 1 ms Windows multimedia timer resolution for jitter-free 60.0 Hz PLL
    _winmm = None
    if sys.platform == "win32":
        try:
            _winmm = ctypes.windll.winmm
            _winmm.timeBeginPeriod(1)
        except Exception:
            _winmm = None
    if use_process_vision:
        vis_worker = ProcessVisionWorker(save_dir=root, save_hz=1.0, video_mod_name="video", resume_hud=resume_hud)
    else:
        traffic_mpc = TrafficMPC(load_default_detector())
        vis_worker = VisionWorker(
            lambda: capture_obs_frame(video_mod),
            traffic_mpc=traffic_mpc,
            save_dir=root,
            save_hz=1.0,
            resume_hud=resume_hud,
        )

    auto_total_laps = (total_laps <= 0)
    eff_total_laps = 7 if auto_total_laps else int(total_laps)
    if auto_ilc_loop:
        one_lap = False
        auto_strategy = False
    # The existing pit schedule uses the vehicle profile. A measured
    # burn override changes live FM decisions, not the first pit lap.
    fuel_per_lap = plan_fpl if fuel_per_lap is None else float(fuel_per_lap)
    race_plan = plan_race_stints(plan_fpl, total_laps=eff_total_laps) if auto_strategy else None
    if race_plan is not None:
        print("AUTO_STRATEGY:", race_plan["summary"], flush=True)

    vis_worker.start()
    try:
        if use_process_vision and stop_on_overtaken:
            deadline = time.monotonic() + 12
            while not vis_worker.snapshot().frame_seq:
                if time.monotonic() > deadline:
                    raise RuntimeError("no video before resume")
                time.sleep(0.03)
        if menu_mod.call("status") != "READY" or menu_mod.press("cross") != "OK":
            raise RuntimeError("resume failed")
    except BaseException:
        vis_worker.stop()
        if tel_obj is None:
            tel.close()
        raise
    csv_path = root / "udp_60hz.csv"
    pit_handover = False
    auto_pit_active = bool(pit_in)
    auto_pit_laps_left = int(pit_laps_left)
    live_fpl = float(fuel_per_lap)
    current_fm = initial_fm
    on_fuel_page = False
    on_track_t0 = None
    cam_bad_since = None
    last_cam_tap_t = -10.0
    cam_r1_tries = 0
    grid_wait = None
    start_lap = None
    start_fuel_pct = None
    start_fuel_s = None
    last_fm_check_t = -10.0
    last_fm_switch_t = -30.0
    fm_change_ok = False
    last_page_t = -10.0
    wear_pit_streak = 0
    final_clock_seen = False
    tot_laps_cand = None
    tot_laps_streak = 0
    stuck_since = None
    recover_until = 0.0
    pit_exit_merge_end_s = None
    pit_exit_merge_lap = -1
    pit_state = {}
    serviced_lap = -1
    exit_t = -100.0
    cmd = (0, 0, 0)
    ticks = 0
    # Zero-blackout in-drive button pulse queue: list of (button_or_None, remaining_ticks)
    btn_queue = []
    drive_btn_ok = None
    use_event_driven = hasattr(tel, "wait_fresh")
    last_stop_check_t = -1.0
    guard = RankGuard()
    finish_guard = _RaceFinishGuard() if auto_strategy and auto_total_laps else None
    finished = False
    off_since = None
    overtaken_info = None
    ilc_lap_buf = []
    ilc_cur_lap = None
    ilc_lap_t0 = None
    ilc_prev_s = None
    ilc_last_reset_t = -10.0
    ilc_reset_streak = 0
    ilc_reset_s = None
    ilc_history = []
    t0 = time.monotonic()
    dt_target = 1.0 / 60.0
    next_tick = t0

    try:
        with csv_path.open("w", newline="", buffering=65536) as cf, menu_mod.Driver() as driver:
            drive_btn_ok = _driver_supports_button(driver)
            sender = _AsyncDriverSender(driver, supports_button=drive_btn_ok)
            try:
                writer = csv.writer(cf)
                writer.writerow([
                    "t", "s_m", "x", "z", "vx", "vz", "speed_kph", "yaw_rate",
                    "front_slip", "rear_slip", "steer", "gas", "brake", "lat_err",
                    "mu", "fuel_pct", "tire_wear", "wetness", "mpc_mode", "lap", "car_id", "y",
                    "rank", "best_rank", "remaining_s", "bumper", "frame", "fm", "obs_ds", "obs_dy", "obs_active", "mfd", "v_target", "mu_eff", "brake_min",
                ])
                while True:
                    drive_btn_ok = sender.supports_button
                    t = time.monotonic() - t0
                    if t > seconds:
                        break
                    if t - last_stop_check_t >= 0.4:
                        last_stop_check_t = t
                        if stop_file.read_text().strip() == "stop":
                            break

                    if use_event_driven:
                        pkt, _ = tel.wait_fresh(timeout=0.025)
                    else:
                        pkt = tel.poll()
                    if pkt is None or not pkt["on_track"]:
                        if not use_event_driven:
                            time.sleep(0.004)
                            next_tick = time.monotonic()
                        continue
                    if pkt["paused"]:
                        if not use_event_driven:
                            time.sleep(0.01)
                            next_tick = time.monotonic()
                        continue
                    if on_track_t0 is None:
                        on_track_t0 = t
                        if pit_exit_grace:
                            exit_t = t
                            serviced_lap = max(1, int(pkt["lap"]) - 1)
                            guard.pit_exit(t)
                    on_track_elapsed = t - on_track_t0

                    vis = vis_worker.snapshot()
                    # Rolling start handover: wait until car is moving > 45 kph and past intro
                    if rolling_start and on_track_elapsed < 1.2:
                        sender.submit(0, 212, 0, lease_ms=150)
                        if not use_event_driven:
                            time.sleep(0.012)
                        continue

                    # Continuous self-healing Bumper Cam guard (never locks prematurely, never fires during fade-in):
                    # Wait until on_track_elapsed >= 6.0s (rolling) / 2.0s (resume), require 1.5s continuous non-bumper,
                    # and space R1 taps by >= 1.2s so GT7 + 15 Hz VisionWorker settle before re-evaluating.
                    cam_wait_s = 6.0 if rolling_start else 2.0
                    if (vis.frame_seq > 0 and on_track_elapsed >= cam_wait_s and t - exit_t >= 5.0
                            and not pit_state.get("udp_pit") and not vis.pit_modal):
                        if vis.bumper_cam:
                            cam_bad_since = None
                            cam_r1_tries = 0
                        else:
                            if cam_bad_since is None:
                                cam_bad_since = t
                            elif (t - cam_bad_since) >= 1.5 and (t - last_cam_tap_t) >= 1.2:
                                if drive_btn_ok and cam_r1_tries < 6:
                                    if not btn_queue:
                                        btn_queue.extend([("r1", 5), (None, 55)])
                                        cam_r1_tries += 1
                                        last_cam_tap_t = t
                                        print(f"AUTO_CAM_R1_TAP try={cam_r1_tries} t={t:.1f}s", flush=True)
                                elif (t - last_cam_tap_t) >= 5.0:
                                    sender.stop()
                                    driver.close()
                                    ok_cam, n_sw, _ = ensure_bumper_cam(
                                        lambda: capture_obs_frame(video_mod), menu_mod.press, max_switches=4, settle_s=0.40
                                    )
                                    driver.__enter__()
                                    sender = _AsyncDriverSender(driver, supports_button=drive_btn_ok)
                                    last_cam_tap_t = t
                                    cam_r1_tries = 0
                                    print(f"auto_camera_switch ok={ok_cam} switches={n_sw}", flush=True)

                    live_mu = wet_mu(tire, vis.wetness) if auto_mu else 1.0
                    # Gate TrafficMPC when not in Bumper Cam (prevents Cockpit A-pillar/wheel false evasive swerves)
                    raw_lat_bias = vis.lat_bias_m if vis.bumper_cam else 0.0
                    raw_gas_cap = vis.gas_cap if vis.bumper_cam else 255
                    raw_brk_min = vis.brake_min if vis.bumper_cam else 0
                    # Under heavy braking (last_brake >= 150), bound evasion bias to <= 1.1m so the car
                    # brakes straight and never swerves off the track edge into guardrails
                    eff_lat_bias = float(np.clip(raw_lat_bias, -1.1, 1.1)) if cmd[2] >= 150 else raw_lat_bias
                    obs_payload = (
                        {
                            "active": vis.obs_active,
                            "ds": vis.obs_ds,
                            "dy": vis.obs_dy,
                            "v_obs": vis.obs_v_ms,
                            "a_obs": vis.obs_a_ms2,
                            "left_occ": vis.obs_left_occ,
                            "right_occ": vis.obs_right_occ,
                            "pass_side": vis.obs_pass_side,
                        }
                        if (vis.bumper_cam and (vis.obs_active or vis.obs_left_occ or vis.obs_right_occ))
                        else None
                    )
                    step_kwargs = {
                        "mu": live_mu,
                        "lat_bias_m": eff_lat_bias,
                        "front_slip": pkt["front_slip"],
                        "rear_slip": pkt["rear_slip"],
                        "yaw_rate": pkt["yaw_rate"],
                        "tire_wear": vis.tire_wear,
                    }
                    if use_mpc:
                        step_kwargs["obstacles"] = obs_payload
                        udp_drv.pit_merge = t - exit_t < 20
                    s_u, g_u, b_u, u_info = udp_drv.step(
                        pkt["x"],
                        pkt["z"],
                        pkt["vx"],
                        pkt["vz"],
                        pkt["speed_kph"],
                        **step_kwargs,
                    )
                    g_u = min(g_u, raw_gas_cap)
                    if raw_brk_min > b_u:
                        b_u = raw_brk_min
                        g_u = 0

                    if auto_mu:
                        v_cap = aquaplane_cap_kph(tire, vis.wetness)
                        if v_cap is not None:
                            if pkt["speed_kph"] > v_cap:
                                g_u = 0
                            elif pkt["speed_kph"] > v_cap - 12:
                                g_u = min(g_u, 130)

                    cmd = (s_u, g_u, b_u)
                    if not pit_state.get("udp_pit") and u_info["dist_err"] > 5.0:
                        # Regain the road without full throttle on the grass.
                        cap = 0 if pkt["speed_kph"] > 56 else 90
                        cmd = (s_u, min(g_u, cap), b_u)
                    s_m = u_info["s_m"]
                    if (finish_guard is not None and not pit_state.get("udp_pit")
                            and finish_guard.update(t, int(pkt["lap"]), s_m, vis)):
                        finished = True
                        print(f"RACE_FINISH lap={int(pkt['lap']) - 1} t={t:.2f}s", flush=True)
                        break
                    if (stop_on_overtaken and on_track_elapsed > 4 and 300 < s_m < 13100
                            and not pit_state.get("udp_pit") and not (t - exit_t < 20 and s_m < 650)
                            and u_info["dist_err"] > 7 and not vis.pit_modal):
                        if off_since is None:
                            off_since = t
                        elif t - off_since > 0.55:
                            print(f"OFF_TRACK_STOP t={t:.2f} s={s_m:.1f} err={u_info['dist_err']:.1f}", flush=True)
                            break
                    else:
                        off_since = None
                    idx = udp_drv.idx or 0
                    # Pit-exit soft merge: when exiting pit lane (s in 350..900m, err > 2.5m),
                    # cap speed at 122..132 km/h for 300m so the car merges smoothly before Dunlop Chicane
                    cur_lap_id = int(pkt.get("lap", 0))
                    if (
                        cur_lap_id >= 2
                        and pit_exit_merge_lap != cur_lap_id
                        and 350.0 <= s_m <= 900.0
                        and u_info["dist_err"] > 2.5
                        and (t < 3.0 or t - exit_t < 20)
                    ):
                        pit_exit_merge_end_s = s_m + 300.0
                        pit_exit_merge_lap = cur_lap_id
                        print(f"PIT_EXIT_SOFT_MERGE lap={cur_lap_id} s={s_m:.0f}..{pit_exit_merge_end_s:.0f}m", flush=True)
                    if pit_exit_merge_end_s is not None and s_m < pit_exit_merge_end_s:
                        if pkt["speed_kph"] > 132.0:
                            cmd = (cmd[0], 0, 145)
                        elif pkt["speed_kph"] > 122.0:
                            cmd = (cmd[0], min(cmd[1], 120), cmd[2])
                    elif pit_exit_merge_end_s is not None and s_m >= pit_exit_merge_end_s:
                        pit_exit_merge_end_s = None
                    # Auto wall-stuck recovery: if pinned against barrier (v<22, err>4.5m for >=1.5s),
                    # pulse brake/reverse + countersteer for 0.85s to unstick cleanly
                    if not auto_pit_active and t > 5.0:
                        if pkt["speed_kph"] < 22.0 and u_info["dist_err"] > 4.5:
                            if stuck_since is None:
                                stuck_since = t
                            elif t - stuck_since >= 1.5 and t >= recover_until:
                                recover_until = t + 0.85
                                stuck_since = None
                                print(f"AUTO_WALL_RECOVERY t={t:.2f} s={s_m:.0f} err={u_info['dist_err']:.1f}m", flush=True)
                        else:
                            stuck_since = None
                        if t < recover_until:
                            cmd = (-int(np.sign(s_u) * 26000) if s_u != 0 else 26000, 0, 255)
                    room_l, room_r = udp_drv.corridor_bounds_at(idx) if hasattr(udp_drv, "corridor_bounds_at") else (3.2, 3.2)
                    vis_worker.update_nav(
                        pkt["speed_kph"],
                        float(udp_drv.kappa[idx]),
                        float(udp_drv.kappa[(idx + 280) % udp_drv.n]),
                        room_left_m=room_l,
                        room_right_m=room_r,
                    )

                    # Auto-strategy: fuel + tire-wear + visual MFD Fuel Map control
                    if race_plan is not None and t - last_fm_check_t >= 4.0:
                        last_fm_check_t = t
                        cur_lap = max(1, int(pkt["lap"]))
                        if start_fuel_pct is None and pkt["fuel_pct"] > 0:
                            start_fuel_pct = float(pkt["fuel_pct"])
                            start_fuel_s = float(s_m)
                        elif (
                            start_fuel_pct is not None
                            and start_fuel_s is not None
                            and current_fm == 1 and last_fm_switch_t < 0
                            and (s_m - start_fuel_s) >= 7000
                            and start_fuel_pct > pkt["fuel_pct"] + 4.0
                        ):
                            est_fpl = (start_fuel_pct - pkt["fuel_pct"]) / ((s_m - start_fuel_s) / 13525.0)
                            live_fpl = float(np.clip(0.65 * fuel_per_lap + 0.35 * est_fpl, 12.0, 48.0))

                        # Dynamic total_laps from live 30-min countdown OCR (auto 6L rain vs 7L dry)
                        if auto_total_laps and vis.rem_time_s >= 0.0:
                            avg_lap = 285.0 + 35.0 * min(1.0, vis.wetness / 0.45)
                            new_tot = estimate_total_laps(cur_lap, s_m, vis.rem_time_s, avg_lap_s=avg_lap)
                            # A damp sector should not repeatedly give back
                            # the last lap of fuel while the circuit dries.
                            if (cur_lap >= 4 and new_tot < eff_total_laps
                                    and vis.rem_time_s > 300 and vis.wetness < .5):
                                new_tot = max(new_tot, estimate_total_laps(
                                    cur_lap, s_m, vis.rem_time_s, avg_lap_s=280.0))
                            if new_tot != eff_total_laps:
                                if new_tot == tot_laps_cand:
                                    tot_laps_streak += 1
                                else:
                                    tot_laps_cand = new_tot
                                    tot_laps_streak = 1
                                if tot_laps_streak >= 3:
                                    eff_total_laps = new_tot
                                    tot_laps_streak = 0
                                    race_plan = plan_race_stints(plan_fpl, total_laps=eff_total_laps)
                                    print(
                                        f"AUTO_TOTAL_LAPS={eff_total_laps} rem={vis.rem_time_s:.0f}s -> {race_plan['summary']}",
                                        flush=True,
                                    )
                            else:
                                tot_laps_streak = 0

                        pit_lap = race_plan["pit_lap"]
                        if serviced_lap >= 0:
                            pit_lap = None
                        if pit_lap is not None and cur_lap < pit_lap:
                            laps_after = pit_lap - cur_lap
                        elif pit_lap is not None and cur_lap == pit_lap:
                            laps_after = 0
                            auto_pit_active = True
                            auto_pit_laps_left = max(1, eff_total_laps - cur_lap)
                        else:
                            laps_after = max(0, eff_total_laps - cur_lap)

                        # Tire-wear pit trigger: require sustained high front wear (>= 5 checks = 20s) on Lap >= 2
                        if vis.front_wear >= tire_wear_pit_thresh and cur_lap >= 2:
                            wear_pit_streak += 1
                        else:
                            wear_pit_streak = 0
                        if wear_pit_streak >= 5 and not final_clock_seen and t - exit_t > 50 and not auto_pit_active and cur_lap < eff_total_laps:
                            auto_pit_active = True
                            auto_pit_laps_left = max(1, eff_total_laps - cur_lap)
                            print(f"AUTO_STRATEGY_TIRE_PIT lap={cur_lap} front_wear={vis.front_wear:.2f}", flush=True)

                        tgt_fm, must_pit = recommend_live_fm(pkt["fuel_pct"], s_m, laps_after, live_fpl)
                        # Allow up to FM4 with zero-blackout drive+button to unlock true 1-stop (3L+4L) + lower tire wear
                        tgt_fm = min(int(tgt_fm), 6 if serviced_lap >= 0 or cur_lap >= 4 else 4)
                        # Unlatch pit-in if countdown OCR later confirms this is the final lap (e.g. rem < 180s)
                        # A transient unreadable clock must not re-enable a
                        # late pit once the final three minutes are confirmed.
                        final_clock_seen |= 0.0 <= vis.rem_time_s < 180.0
                        is_final_lap_by_clock = final_clock_seen
                        if auto_pit_active and (cur_lap >= eff_total_laps or is_final_lap_by_clock) and not pit_state.get("udp_pit"):
                            auto_pit_active = False
                            print(f"AUTO_STRATEGY_CANCEL_FINAL_LAP_PIT lap={cur_lap} rem={vis.rem_time_s:.0f}s", flush=True)

                        # Only trigger emergency pit when fuel is genuinely low (< 36% = ~1.25 laps),
                        # never mid-stint with > 50% fuel and never on the final lap (cur_lap >= eff_total_laps or rem < 180s)
                        if must_pit and pkt["fuel_pct"] < 36.0 and cur_lap < eff_total_laps and not is_final_lap_by_clock and not auto_pit_active:
                            auto_pit_active = True
                            auto_pit_laps_left = max(1, eff_total_laps - cur_lap)
                            print(f"AUTO_STRATEGY_EMERGENCY_PIT lap={cur_lap} fuel={pkt['fuel_pct']:.1f}%", flush=True)

                        # Hysteresis + 25s cooldown prevents FM1<->FM2 ping-ponging
                        fm_change_ok = (
                            tgt_fm != current_fm
                            and (t - last_fm_switch_t) >= 25.0
                            and (tgt_fm > current_fm or (t - last_fm_switch_t) >= 45.0)
                        )
                    # Evaluate straight availability every tick. Sampling only
                    # once per four seconds misses short straights between bends.
                    if (fm_change_ok and t - last_page_t >= 1.3 and not pit_state.get("udp_pit")
                            and vis.bumper_cam and abs(udp_drv.kappa[idx]) < 0.0022
                            and pkt["speed_kph"] > 145.0 and cmd[2] == 0):
                        # Only switch FM mid-race when zero-blackout drive+button is supported!
                        # Closing the driver mid-race causes 2.3s control blackouts (catastrophic off-tracks).
                        if drive_btn_ok and not btn_queue:
                            last_page_t = t
                            if vis.mfd_page != "fuel_map":
                                btn_queue.extend([("left", 5), (None, 12)])
                            else:
                                step_btn = "up" if tgt_fm > current_fm else "down"
                                for _ in range(abs(tgt_fm - current_fm)):
                                    btn_queue.extend([(step_btn, 5), (None, 10)])
                                current_fm = tgt_fm
                                fm_change_ok = False
                                last_fm_switch_t = t
                                print(f"AUTO_STRATEGY_FM_ZERO_BLACKOUT lap={cur_lap} fm={current_fm} fuel={pkt['fuel_pct']:.1f}%", flush=True)

                    # Pit lane handover
                    if auto_pit_active:
                        if s_m >= 13150 and vis.pit_modal:
                            print("pit_menu_detected", round(t, 2), round(s_m, 1), flush=True)
                            pit_handover = True
                        elif (
                            pit_wps is not None
                            and (s_m >= 12700 or pit_state.get("udp_pit"))
                            and np.hypot(pit_wps[:, 0] - pkt["x"], pit_wps[:, 1] - pkt["z"]).min() < 35.0
                        ):
                            pit_state["udp_pit"] = True
                            pit_v_prof = compute_pit_speed_profile(pit_wps, mu=min(0.88, live_mu * 0.94))
                            cmd = pit_waypoint_command(
                                pkt["x"], pkt["z"], pkt["vx"], pkt["vz"], pkt["speed_kph"],
                                pit_wps, v_profile_kph=pit_v_prof,
                            )
                            if pkt["speed_kph"] < 5.0 and np.hypot(pit_wps[-1, 0] - pkt["x"], pit_wps[-1, 1] - pkt["z"]) < 25.0:
                                print("pit_autodrive_reached", round(t, 2), flush=True)
                                pit_handover = True
                    if pit_handover:
                        # Keep the vision worker and UDP socket alive. Release
                        # the drive pipe only while pit service owns the pad.
                        sender.stop()
                        driver.close()
                        btn_queue.clear()
                        cf.flush()
                        pit_handover = False
                        fill = max(4, auto_pit_laps_left) if cur_lap_id <= 3 else max(1, auto_pit_laps_left)
                        plan = execute_pit_stop(
                            tel_ip=telemetry_ip, telemetry=tel, laps_left=fill,
                            tire_right_taps=pit_tire_taps, change_tires=True,
                            fuel_per_lap=live_fpl, reserve_pct=6.0, save_dir=root,
                            unpause_first=False, pause_on_exit=False,
                        )
                        if not plan.get("rolling_exit"):
                            print("PIT_SERVICE_TIMEOUT", flush=True)
                            break
                        driver.__enter__()
                        sender = _AsyncDriverSender(driver, supports_button=drive_btn_ok)
                        serviced_lap = cur_lap_id
                        auto_pit_active = fm_change_ok = False
                        pit_state.clear()
                        udp_drv.idx = None
                        start_fuel_pct = start_fuel_s = off_since = cam_bad_since = None
                        wear_pit_streak = 0
                        exit_t = time.monotonic() - t0
                        last_fm_check_t = last_fm_switch_t = exit_t
                        guard.pit_exit(exit_t)
                        continue

                    approach = auto_pit_active and (s_m >= 12500 or bool(pit_state.get("udp_pit")))
                    if stop_on_overtaken and guard.update(
                        t, vis.frame_seq, vis.rank if not vis.pit_modal else 0, pit_approach=approach
                    ):
                        overtaken_info = dict(best_rank=guard.best, cur_rank=vis.rank,
                                              t=round(t, 2), s_m=round(float(s_m), 1),
                                              v_kph=round(float(pkt['speed_kph']), 1))
                        print(f"OVERTAKEN_STOP P{guard.best}->P{vis.rank} t={t:.2f}s s={s_m:.1f}m v={pkt['speed_kph']:.1f}kph", flush=True)
                        break

                    # Unattended Time-Trial Auto-ILC lap-to-lap hot-reload loop + reset self-healing
                    if auto_ilc_loop and not auto_pit_active:
                        pkt_lap = int(pkt.get("lap", 0))
                        if ilc_lap_t0 is None:
                            ilc_lap_t0 = t
                        if ilc_cur_lap is None and pkt_lap >= 1:
                            ilc_cur_lap = pkt_lap

                        # Detect GT7 off-track teleport reset (s_m jumps backwards by 20..500m)
                        # and immediately cut local mu_map -14% + hot-reload so it never loops!
                        if ilc_prev_s is not None:
                            ds_back = ilc_prev_s - float(s_m)
                            if 20.0 <= ds_back <= 500.0 and (t - ilc_last_reset_t) >= 4.0:
                                ilc_last_reset_t = t
                                if ilc_reset_s is not None and abs(ilc_prev_s - ilc_reset_s) <= 80.0:
                                    ilc_reset_streak += 1
                                else:
                                    ilc_reset_s = ilc_prev_s
                                    ilc_reset_streak = 1
                                if ilc_reset_streak >= 3:
                                    print(
                                        f"AUTO_ILC_RESET_LOOP_STOP t={t:.1f}s s={ilc_prev_s:.0f}m streak={ilc_reset_streak}",
                                        flush=True,
                                    )
                                    break
                                mu_fix = (
                                    np.ones_like(udp_drv.s, dtype=np.float64)
                                    if udp_drv.mu_map is None
                                    else udp_drv.mu_map.copy()
                                )
                                m_bad = (udp_drv.s >= max(0.0, ilc_prev_s - 200.0)) & (udp_drv.s <= min(float(udp_drv.s[-1]), ilc_prev_s + 80.0))
                                mu_fix[m_bad] = np.clip(mu_fix[m_bad] * 0.86, 0.25, 1.14)
                                udp_drv.update_mu_map(mu_fix)
                                save_track_npz_atomic(track_map, mu_fix, y=udp_drv.y, slope=udp_drv.slope)
                                print(
                                    f"AUTO_ILC_RESET_HEAL t={t:.1f}s reset={ilc_prev_s:.0f}m->{s_m:.0f}m cut=-14% est={udp_drv.lap_time_est:.2f}s",
                                    flush=True,
                                )

                        # Detect lap crossing via start/finish s_m wrap-around (Time Trial) OR pkt_lap++
                        s_wrapped = (ilc_prev_s is not None) and (ilc_prev_s > 11500.0) and (float(s_m) < 2000.0)
                        lap_inc = (ilc_cur_lap is not None) and (pkt_lap > ilc_cur_lap)
                        buf_s_span = (
                            (max(x[0] for x in ilc_lap_buf) - min(x[0] for x in ilc_lap_buf))
                            if len(ilc_lap_buf) >= int(ilc_min_samples)
                            else 0.0
                        )
                        full_lap_covered = buf_s_span >= 0.70 * float(udp_drv.s[-1])
                        if (s_wrapped or lap_inc) and full_lap_covered:
                            lap_dt = t - (ilc_lap_t0 if ilc_lap_t0 is not None else t0)
                            mu_new, y_new, slope_new, st = ilc_update_from_samples(
                                udp_drv.s,
                                udp_drv.mu_map,
                                ilc_lap_buf,
                                y_old=udp_drv.y,
                                slope_old=udp_drv.slope,
                            )
                            udp_drv.update_mu_map(mu_new, y=y_new, slope=slope_new)
                            save_track_npz_atomic(track_map, mu_new, y=y_new, slope=slope_new)
                            rec = {
                                "lap": len(ilc_history) + 1,
                                "tel_lap": pkt_lap,
                                "lap_time_s": round(float(lap_dt), 2),
                                "est_s": round(float(udp_drv.lap_time_est), 2),
                                **st,
                            }
                            ilc_history.append(rec)
                            print(
                                f"AUTO_ILC_LAP lap={rec['lap']} time={rec['lap_time_s']:.2f}s "
                                f"up={rec['segments_up']} dn={rec['segments_down']} hold={rec['segments_hold']} "
                                f"max_err={rec['max_lat_m']:.2f}m slope3d={rec['learned_3d_slope']} est={rec['est_s']:.2f}s",
                                flush=True,
                            )
                            ilc_lap_buf.clear()
                            ilc_cur_lap = pkt_lap if pkt_lap >= 1 else ilc_cur_lap
                            ilc_lap_t0 = t
                            ilc_reset_streak = 0
                            ilc_reset_s = None
                            if max_ilc_laps > 0 and len(ilc_history) >= int(max_ilc_laps):
                                print(f"AUTO_ILC_DONE max_laps={max_ilc_laps}", flush=True)
                                break
                            if (
                                len(ilc_history) >= 3
                                and ilc_history[-1]["segments_down"] == 0
                                and ilc_history[-2]["segments_down"] == 0
                                and abs(ilc_history[-1]["lap_time_s"] - ilc_history[-2]["lap_time_s"]) < 0.25
                            ):
                                print(f"AUTO_ILC_CONVERGED laps={len(ilc_history)}", flush=True)
                                break
                        elif s_wrapped:
                            # Out-lap crossing start/finish: start clean Lap 1 buffer and sync pkt_lap
                            ilc_lap_buf.clear()
                            ilc_lap_t0 = t
                            if pkt_lap >= 1:
                                ilc_cur_lap = pkt_lap
                            print(f"AUTO_ILC_LAP1_ARMED t={t:.1f}s s={s_m:.0f}m", flush=True)
                        else:
                            ilc_lap_buf.append((
                                float(s_m),
                                float(u_info["dist_err"]),
                                float(abs(cmd[0])),
                                float(pkt.get("front_slip", 0.0)),
                                float(pkt.get("rear_slip", 0.0)),
                                float(cmd[2]),
                                float(pkt.get("speed_kph", 0.0)),
                                float(pkt.get("y", 0.0)),
                            ))
                        ilc_prev_s = float(s_m)

                    # Lap-complete detection with grid-start protection
                    if grid_wait is None:
                        grid_wait = bool(s_m > 13000)
                    if grid_wait and s_m < 3000:
                        grid_wait = False
                    if one_lap and not auto_pit_active and not grid_wait:
                        if (start_lap is None or start_lap == 0) and s_m > 300 and pkt["lap"] >= 1:
                            start_lap = pkt["lap"]
                        if start_lap is not None and start_lap >= 1 and s_m >= 12700 and pkt["lap"] > start_lap:
                            print(f"lap_complete {t:.3f} {s_m:.1f} tel_lap={pkt['lap']} ctrl_hz={ticks/max(t,0.1):.1f}", flush=True)
                            break

                    cur_btn = None
                    if btn_queue:
                        b_name, b_rem = btn_queue[0]
                        cur_btn = b_name
                        if b_rem <= 1:
                            btn_queue.pop(0)
                        else:
                            btn_queue[0] = (b_name, b_rem - 1)
                    sender.submit(*cmd, lease_ms=150, button=cur_btn if drive_btn_ok else None)
                    ticks += 1
                    writer.writerow([
                        f"{t:.4f}", f"{s_m:.2f}", f"{pkt['x']:.3f}", f"{pkt['z']:.3f}",
                        f"{pkt['vx']:.3f}", f"{pkt['vz']:.3f}", f"{pkt['speed_kph']:.2f}",
                        f"{pkt['yaw_rate']:.4f}", f"{pkt['front_slip']:.4f}", f"{pkt['rear_slip']:.4f}",
                        cmd[0], cmd[1], cmd[2], f"{u_info['dist_err']:.3f}",
                        f"{live_mu:.3f}", f"{pkt['fuel_pct']:.2f}", f"{vis.tire_wear:.3f}",
                        f"{vis.wetness:.3f}", vis.mpc_mode, pkt["lap"], pkt["car_id"],
                        f"{pkt.get('y', 0.0):.3f}",
                        vis.rank, guard.best or 0, vis.rem_time_s, int(vis.bumper_cam), vis.frame_seq,
                        current_fm, round(vis.obs_ds, 2), round(vis.obs_dy, 2), int(vis.obs_active), vis.mfd_page,
                        round(u_info.get("v_tgt", 0), 2), round(u_info.get("mu", live_mu), 3), raw_brk_min,
                    ])
                    if ticks % 120 == 0:
                        cf.flush()
                    if not use_event_driven:
                        # Phase-locked 60.0 Hz cadence fallback for polling mocks
                        next_tick += dt_target
                        now = time.monotonic()
                        rem = next_tick - now
                        if rem > 0.002:
                            time.sleep(rem - 0.001)
                        while time.monotonic() < next_tick:
                            pass
                        if rem < -0.05:
                            next_tick = time.monotonic()
            finally:
                sender.stop()
    finally:
        if _winmm is not None:
            try:
                _winmm.timeEndPeriod(1)
            except Exception:
                pass
        try:
            if ticks > 0 and not finished and not pit_handover and not (pkt and pkt.get("paused")):
                print("Pause request", menu_mod.press("options"), flush=True)
        finally:
            vis_worker.stop()
            if tel_obj is None:
                tel.close()

    return {
        "ticks": ticks,
        "elapsed_s": time.monotonic() - t0,
        "csv_path": csv_path,
        "finished": finished,
        "pit_handover": serviced_lap >= 0,
        "overtaken": overtaken_info,
        "ilc_history": ilc_history,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    p.add_argument("--track-map", type=Path, required=True)
    p.add_argument("--telemetry", type=str, default="192.168.123.8")
    p.add_argument("--seconds", type=float, default=340.0)
    p.add_argument("--v-top", type=float, default=315.0)
    p.add_argument("--grip-scale", type=float, default=0.96)
    p.add_argument("--brake-scale", type=float, default=0.80)
    p.add_argument("--steer-scale", type=float, default=1.25)
    p.add_argument("--tire", choices=("RH", "IM"), default="IM")
    p.add_argument("--auto-mu", action="store_true")
    p.add_argument("--one-lap", action="store_true")
    p.add_argument("--rolling-start", action="store_true")
    p.add_argument("--auto-strategy", action="store_true")
    p.add_argument("--fuel-per-lap", type=float, help="Override measured FM1 consumption for live strategy")
    p.add_argument("--initial-fm", type=int, choices=range(1, 7), default=1)
    p.add_argument("--total-laps", type=int, default=0, help="0 = auto-deduce from 30-min countdown HUD")
    p.add_argument("--resume-hud", type=float, nargs=3, metavar=("WET", "WEAR", "FRONT"), help="Seed filtered HUD fractions from a verified pause")
    p.add_argument("--pit-in", action="store_true")
    p.add_argument("--pit-exit-grace", action="store_true", help="Ignore rank losses for 30 s on a pit-related resume")
    p.add_argument("--pit-laps-left", type=int, default=3)
    p.add_argument("--pit-tire-taps", type=int, default=1)
    p.add_argument("--profile", type=Path, default=None)
    p.add_argument("--stanley", action="store_true", help="Use legacy Stanley controller instead of default 60Hz LTV-MPC")
    p.add_argument("--stop-on-overtaken", action="store_true", help="Pause immediately whenever overtaken (for root-cause audit)")
    p.add_argument("--auto-ilc-loop", action="store_true", help="Unattended continuous Time-Trial Auto-ILC with live lap-to-lap mu_map & 3D slope hot-reload")
    p.add_argument("--max-ilc-laps", type=int, default=0, help="Stop --auto-ilc-loop after N completed laps (0 = run until convergence or --seconds)")
    a = p.parse_args()
    run_60hz_session(
        a.session, a.track_map, telemetry_ip=a.telemetry, seconds=a.seconds,
        v_top=a.v_top, grip_scale=a.grip_scale, brake_scale=a.brake_scale,
        steer_scale=a.steer_scale, tire=a.tire, auto_mu=a.auto_mu,
        one_lap=a.one_lap, rolling_start=a.rolling_start,
        auto_strategy=a.auto_strategy, fuel_per_lap=a.fuel_per_lap, initial_fm=a.initial_fm, pit_exit_grace=a.pit_exit_grace,
        total_laps=a.total_laps, pit_in=a.pit_in, pit_laps_left=a.pit_laps_left,
        pit_tire_taps=a.pit_tire_taps, profile_path=a.profile, use_mpc=not a.stanley,
        stop_on_overtaken=a.stop_on_overtaken, auto_ilc_loop=a.auto_ilc_loop,
        max_ilc_laps=a.max_ilc_laps, resume_hud=a.resume_hud,
    )
