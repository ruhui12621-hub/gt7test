"""Local ChiakiForge runner. Requires the S42 workspace and a verified paused race."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from bearing_model import Crossings, EntryGuard, Predictor
from camera_view import ensure_bumper_cam, is_bumper_cam
from gt7_telemetry import GT7Telemetry
from highspeed import FastSpeed
from pit_control import (
    compute_pit_speed_profile,
    pit_autodrive_active,
    pit_entry_command,
    pit_waypoint_command,
)
from pit_service import execute_pit_stop
from radial import radial
from strategy_model import apply_fuel_map_mfd, plan_race_stints, recommend_live_fm
from tire_plan import aquaplane_cap_kph, wet_mu, wetness
from traffic import TrafficLap
from traffic_model import TrafficMPC, load_default_detector
from udp_driver import UDPTrackDriver, slipstream_adjust
from vision_student import VisionStudentDriver, waypoints_to_steer


def capture(video):
    meta, raw = video.capture(timeout=0.45)
    h, w = meta["height"], meta["width"]
    if abs(w / h - 16 / 9) > 0.01 or meta.get("age_ms", 0) > 400:
        raise RuntimeError("unexpected or stale video")
    rgba = np.frombuffer(raw, np.uint8).reshape(h, w, 4)
    small = cv2.resize(rgba, (960, 540), interpolation=cv2.INTER_AREA)
    return meta["frame"], cv2.cvtColor(small, cv2.COLOR_RGBA2BGR)


def run(args):
    import menu
    import video
    from marks import measure

    cv2.setNumThreads(1)
    track = np.load(args.base / "track42.npy")
    policy = TrafficLap(args.speed, track, args.start, mu=args.mu)

    def template(i):
        path = args.base / "S21" / f"{i:03}.jpg"
        im = cv2.imread(str(path))
        if im is None:
            raise FileNotFoundError(path)
        return im

    reader = FastSpeed(
        [template(i) for i in [94, 93, 92, 91, 90, 40, 43, 47, 53, 60]], template(90)
    )
    model = Predictor(np.load(Path(__file__).with_name("bearing_coef.npy")))
    counter = Crossings(np.load(Path(__file__).with_name("lap_digits.npy")))
    lap_ref = None
    lap_change_count = 0
    guard = EntryGuard()
    pit_state = {}
    pit_wps_path = Path(__file__).with_name("pit_waypoints.npy")
    pit_wps = np.load(pit_wps_path) if pit_wps_path.exists() else None
    smooth_wet = None
    tel = GT7Telemetry(args.telemetry, timeout=0.002) if args.telemetry else None
    pkt = tel.poll() if tel else None
    start_lap = pkt["lap"] if pkt else None
    start_fuel_pct = None
    start_fuel_s = None
    race_plan = (
        plan_race_stints(args.fuel_per_lap, total_laps=args.total_laps)
        if args.auto_strategy
        else None
    )
    if race_plan is not None:
        print("AUTO_STRATEGY:", race_plan["summary"], flush=True)
    current_fm = int(args.start_fm)
    on_fuel_page = bool(args.on_fuel_page)
    auto_pit_active = bool(args.pit_in)
    auto_pit_laps_left = int(args.pit_laps_left)
    live_fpl = float(args.fuel_per_lap)
    last_fm_check_t = -10.0
    student = VisionStudentDriver(args.vision_student) if args.vision_student else None
    udp_map = args.track_map if args.track_map is not None else Path(__file__).with_name("track_udp_opt.npz")
    if not udp_map.exists():
        udp_map = Path(__file__).with_name("track_udp.npz")
    udp_drv = (
        UDPTrackDriver.from_npz(
            udp_map,
            v_top_kph=args.v_top,
            mu=args.mu,
            grip_scale=args.grip_scale,
            brake_scale=args.brake_scale,
            steer_scale=args.steer_scale,
        )
        if args.udp_driver
        else None
    )
    traffic_mpc = TrafficMPC(load_default_detector()) if udp_drv is not None else None
    root = args.session
    root.mkdir()
    stop = root / "stoprun"
    stop.write_text("run")
    prev, previous = capture(video)
    with (
        (root / "data").open("w", buffering=1) as log,
        (root / "events.csv").open("w", buffering=1) as events,
    ):
        print("time,lap,pos,prediction,delta", file=events)
        if menu.call("status") != "READY" or menu.press("cross") != "OK":
            raise RuntimeError("resume failed")
        try:
            start = time.monotonic()
            save = -1
            started = not args.rolling_start
            lastframe = 0
            timeout_streak = 0
            grid_wait = None
            pit_handover = False
            cam_checked = False
            with menu.Driver() as driver:
                while True:
                    seq, im = capture(video)
                    t = time.monotonic() - start
                    if (
                        t > args.seconds
                        or seq < prev
                        or (started and t - lastframe > (1.5 if lastframe == 0 else 0.5))
                        or (not started and t > 10)
                        or stop.read_text().strip() == "stop"
                    ):
                        break
                    if seq == prev or np.array_equal(im, previous):
                        time.sleep(0.004)
                        continue
                    prev, previous = seq, im
                    lastframe = t
                    if (
                        not cam_checked
                        and (started or t >= 2.2)
                        and not is_bumper_cam(im)
                    ):
                        driver.close()
                        ok_cam, n_sw, im_new = ensure_bumper_cam(
                            lambda: capture(video), menu.press, max_switches=4, settle_s=0.35
                        )
                        driver.__enter__()
                        cam_checked = True
                        if im_new is not None:
                            im = im_new
                            previous = im
                        lastframe = time.monotonic() - start
                        policy.last = policy.seen = lastframe
                        print(f"auto_camera_switch ok={ok_cam} switches={n_sw}", flush=True)
                    elif not cam_checked and started and is_bumper_cam(im):
                        cam_checked = True
                    offset, near = measure(im)
                    pkt = tel.poll() if tel else None
                    v = (
                        round(pkt["speed_kph"])
                        if (pkt is not None and pkt["on_track"])
                        else reader.read(im)
                    )
                    if (
                        not started
                        and t >= 0.4
                        and v is not None
                        and 60 <= v <= 175
                        and radial(im) is not None
                        and offset is not None
                    ):
                        started = True
                        policy = TrafficLap(v, track, 0, mu=args.mu)
                        policy.last = policy.seen = t - 0.05
                    if not started:
                        cmd = (0, 212, 0)
                    else:
                        angles = radial(im)
                        cmd = policy.step_frame(t, v, angles, im, offset)
                        if cmd is not None and args.predict:
                            steering = model.correct(
                                t,
                                angles,
                                cmd[0],
                                policy.v,
                                policy.traffic.mode == "clear",
                            )
                            cmd = (steering, *cmd[1:])
                            if args.entry_guard:
                                cmd = guard.apply(
                                    t,
                                    angles,
                                    policy.v,
                                    model.prediction,
                                    cmd,
                                    policy.traffic.mode == "clear",
                                )
                            policy.s = cmd[0]
                        if cmd is not None and udp_drv is not None and pkt is not None:
                            k_cur = (
                                float(udp_drv.kappa[udp_drv.idx])
                                if udp_drv.idx is not None
                                else 0.0
                            )
                            k_ahead = (
                                float(udp_drv.kappa[(udp_drv.idx + 280) % udp_drv.n])
                                if udp_drv.idx is not None
                                else 0.0
                            )
                            if traffic_mpc is not None:
                                fb_car = (
                                    policy.traffic.previous
                                    if (t - policy.traffic.last_seen) < 0.25
                                    else None
                                )
                                lat_bias_m, mpc_gas, mpc_brk, mpc_mode = traffic_mpc.step(
                                    t,
                                    im,
                                    pkt["speed_kph"],
                                    k_cur,
                                    kappa_ahead=k_ahead,
                                    fallback_car=fb_car,
                                )
                            else:
                                lat_bias_m, mpc_gas, mpc_brk, mpc_mode = (0.0, 255, 0, "clear")
                            s_u, g_u, b_u, u_info = udp_drv.step(
                                pkt["x"],
                                pkt["z"],
                                pkt["vx"],
                                pkt["vz"],
                                pkt["speed_kph"],
                                mu=policy.mu,
                                lat_bias_m=lat_bias_m,
                            )
                            g_u = min(g_u, mpc_gas)
                            if mpc_brk > b_u:
                                b_u = mpc_brk
                                g_u = 0
                            cmd = (s_u, g_u, b_u)
                            policy.s = s_u
                            policy.pos = u_info["s_m"]
                        elif cmd is not None and student is not None:
                            lat_m = student.predict_waypoints(im)
                            s_vis = waypoints_to_steer(lat_m, policy.v)
                            cmd = (s_vis, cmd[1], cmd[2])
                            policy.s = s_vis
                        if cmd is not None and args.auto_mu:
                            v_cap = aquaplane_cap_kph(args.tire, smooth_wet)
                            if v_cap is not None:
                                g, b = cmd[1], cmd[2]
                                if policy.v > v_cap:
                                    g = 0
                                elif policy.v > v_cap - 12:
                                    g = min(g, 130)
                                cmd = (cmd[0], g, b)
                        if (
                            cmd is not None
                            and race_plan is not None
                            and pkt is not None
                            and t - last_fm_check_t >= 4.0
                        ):
                            last_fm_check_t = t
                            cur_lap = max(1, int(pkt["lap"]))
                            if start_fuel_pct is None and pkt["fuel_pct"] > 0:
                                start_fuel_pct = float(pkt["fuel_pct"])
                                start_fuel_s = float(policy.pos)
                            elif (
                                start_fuel_pct is not None
                                and start_fuel_s is not None
                                and (policy.pos - start_fuel_s) >= 7000
                                and start_fuel_pct > pkt["fuel_pct"] + 4.0
                            ):
                                est_fpl = (start_fuel_pct - pkt["fuel_pct"]) / (
                                    (policy.pos - start_fuel_s) / 13525.0
                                )
                                live_fpl = float(
                                    np.clip(0.65 * args.fuel_per_lap + 0.35 * est_fpl, 12.0, 48.0)
                                )
                            pit_lap = race_plan["pit_lap"]
                            if pit_lap is not None and cur_lap < pit_lap:
                                laps_after = pit_lap - cur_lap
                            elif pit_lap is not None and cur_lap == pit_lap:
                                laps_after = 0
                                auto_pit_active = True
                                auto_pit_laps_left = max(1, args.total_laps - cur_lap)
                            else:
                                laps_after = max(0, args.total_laps - cur_lap)
                            tgt_fm, must_pit = recommend_live_fm(
                                pkt["fuel_pct"], policy.pos, laps_after, live_fpl
                            )
                            if must_pit and not auto_pit_active:
                                auto_pit_active = True
                                auto_pit_laps_left = max(1, args.total_laps - cur_lap)
                                print(
                                    f"AUTO_STRATEGY_EMERGENCY_PIT lap={cur_lap} fuel={pkt['fuel_pct']:.1f}%",
                                    flush=True,
                                )
                            is_straight = (
                                udp_drv is None
                                or udp_drv.idx is None
                                or abs(udp_drv.kappa[udp_drv.idx]) < 0.003
                            )
                            if tgt_fm != current_fm and is_straight:
                                driver.close()
                                current_fm, on_fuel_page = apply_fuel_map_mfd(
                                    menu.press,
                                    current_fm,
                                    tgt_fm,
                                    on_fuel_page=on_fuel_page,
                                    mfd_left_taps=args.mfd_fuel_taps,
                                )
                                driver.__enter__()
                                lastframe = time.monotonic() - start
                                policy.last = policy.seen = lastframe
                                print(
                                    f"AUTO_STRATEGY_FM lap={cur_lap} fm={current_fm} fuel={pkt['fuel_pct']:.1f}%",
                                    flush=True,
                                )
                        if cmd is not None and auto_pit_active:
                            if policy.pos >= 13150 and pit_autodrive_active(im):
                                print(
                                    "pit_menu_detected",
                                    t,
                                    policy.pos,
                                    flush=True,
                                )
                                cv2.imwrite(str(root / "finish.jpg"), im)
                                pit_handover = True
                                break
                            if (
                                pkt is not None
                                and pit_wps is not None
                                and (policy.pos >= 12700 or pit_state.get("udp_pit"))
                                and np.hypot(
                                    pit_wps[:, 0] - pkt["x"], pit_wps[:, 1] - pkt["z"]
                                ).min()
                                < 35.0
                            ):
                                pit_state["udp_pit"] = True
                                pit_v_prof = compute_pit_speed_profile(
                                    pit_wps, mu=min(0.88, policy.mu * 0.94)
                                )
                                cmd = pit_waypoint_command(
                                    pkt["x"],
                                    pkt["z"],
                                    pkt["vx"],
                                    pkt["vz"],
                                    pkt["speed_kph"],
                                    pit_wps,
                                    v_profile_kph=pit_v_prof,
                                )
                                if pkt["speed_kph"] < 5.0 and np.hypot(
                                    pit_wps[-1, 0] - pkt["x"], pit_wps[-1, 1] - pkt["z"]
                                ) < 25.0:
                                    print("pit_autodrive_reached", t, flush=True)
                                    cv2.imwrite(str(root / "finish.jpg"), im)
                                    pit_handover = True
                                    break
                            else:
                                cmd, pit_mode = pit_entry_command(
                                    im, policy.v, policy.pos, cmd, state=pit_state
                                )
                            policy.s = cmd[0]
                        if (
                            args.stop_pos is not None
                            and policy.pos >= args.stop_pos
                        ):
                            print(
                                "stop_pos_reached",
                                t,
                                policy.pos,
                                flush=True,
                            )
                            cv2.imwrite(str(root / "finish.jpg"), im)
                            break
                        # Grid start sits just BEFORE the line (s ~ 13.5 km): ignore lap-complete
                        # checks until the car has actually crossed the line (s < 3 km).
                        if grid_wait is None:
                            grid_wait = bool(policy.pos > 13000)
                        if grid_wait and policy.pos < 3000:
                            grid_wait = False
                        if args.one_lap and not grid_wait:
                            if (
                                pkt is not None
                                and (start_lap is None or start_lap == 0)
                                and policy.pos > 300
                                and pkt["lap"] >= 1
                            ):
                                start_lap = pkt["lap"]
                            if (
                                pkt is not None
                                and start_lap is not None
                                and start_lap >= 1
                                and policy.pos >= 12700
                                and pkt["lap"] > start_lap
                            ):
                                print(
                                    "lap_complete",
                                    t,
                                    policy.pos,
                                    f"tel_lap={pkt['lap']}",
                                    flush=True,
                                )
                                cv2.imwrite(str(root / "finish.jpg"), im)
                                break
                            if lap_ref is None and policy.pos > 500:
                                d = cv2.cvtColor(
                                    im[39:57, 144:162], cv2.COLOR_BGR2GRAY
                                ).astype(float)
                                d -= d.mean()
                                n = max(np.linalg.norm(d), 1e-6)
                                if n > 10:
                                    lap_ref = d.ravel() / n
                            if lap_ref is not None and policy.pos >= 13450:
                                d = cv2.cvtColor(
                                    im[39:57, 144:162], cv2.COLOR_BGR2GRAY
                                ).astype(float)
                                d -= d.mean()
                                n = max(np.linalg.norm(d), 1e-6)
                                corr = float(lap_ref @ (d.ravel() / n))
                                lap_change_count = (
                                    lap_change_count + 1 if corr < 0.72 else 0
                                )
                                if lap_change_count >= 3:
                                    print(
                                        "lap_complete",
                                        t,
                                        policy.pos,
                                        round(corr, 3),
                                        flush=True,
                                    )
                                    cv2.imwrite(str(root / "finish.jpg"), im)
                                    break
                        elif args.two_laps and counter.update(im, policy.pos):
                            print("crossing", counter.lap, t, policy.pos, flush=True)
                            if counter.lap == 3:
                                cv2.imwrite(str(root / "finish.jpg"), im)
                                break
                            policy.pos = 0
                            policy.obs.clear()
                            model.history.clear()
                    if cmd is None or (
                        not args.one_lap
                        and not args.pit_in
                        and policy.pos > track[-1, 0] + (400 if args.two_laps else 70)
                    ):
                        break
                    try:
                        driver.update(*cmd, lease_ms=300)
                        timeout_streak = 0
                    except OSError as exc:
                        timeout_streak += 1
                        if "TIMEOUT" not in str(exc) or timeout_streak >= 3:
                            raise
                        continue
                    if int(t * 5) > save:
                        save = int(t * 5)
                        w_raw = wetness(im)
                        if w_raw is not None:
                            smooth_wet = (
                                w_raw
                                if smooth_wet is None
                                else 0.75 * smooth_wet + 0.25 * w_raw
                            )
                            if args.auto_mu:
                                policy.mu = wet_mu(args.tire, smooth_wet)
                        print(
                            t,
                            counter.lap,
                            policy.pos,
                            model.prediction,
                            model.delta,
                            sep=",",
                            file=events,
                        )
                        if not cv2.imwrite(str(root / f"{save:03}.jpg"), im):
                            raise OSError("failed to save sample")
                        b, g, r = cv2.split(im[270:360, 200:760])
                        red = int(
                            (
                                (cv2.subtract(r, g) > 42) & (cv2.subtract(r, b) > 40)
                            ).sum()
                        )
                        print(
                            round(t, 3),
                            offset,
                            near,
                            *cmd,
                            v,
                            red,
                            policy.report,
                            policy.traffic.mode,
                            round(policy.traffic.bias, 1),
                            f"w={round(smooth_wet,3) if smooth_wet is not None else None}",
                            f"mu={policy.mu:.3f}",
                            *(
                                [
                                    f"xz=({pkt['x']:.1f},{pkt['z']:.1f})",
                                    f"fuel={pkt['fuel_pct']:.1f}",
                                ]
                                if pkt is not None
                                else []
                            ),
                            file=log,
                        )
        finally:
            if tel is not None:
                tel.close()
            if pit_handover and args.telemetry:
                execute_pit_stop(
                    tel_ip=args.telemetry,
                    laps_left=auto_pit_laps_left,
                    tire_right_taps=args.pit_tire_taps,
                    change_tires=True,
                    fuel_per_lap=live_fpl,
                    reserve_pct=6.0,
                    save_dir=root,
                    unpause_first=False,
                )
            else:
                print("Pause request", menu.press("options"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("session", type=Path)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--speed", type=float, required=True)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument(
        "--resume",
        action="store_true",
        required=True,
        help="Send Cross on the highlighted Resume item",
    )
    parser.add_argument(
        "--rolling-start",
        action="store_true",
        help="Only from paused first-lap rolling intro. Wait for bumper HUD at start.",
    )
    parser.add_argument("--predict", action="store_true")
    parser.add_argument(
        "--two-laps",
        action="store_true",
        help="Start in lap 1 and stop on confirmed lap 3",
    )
    parser.add_argument(
        "--one-lap",
        action="store_true",
        help="Stop and pause when the HUD lap digit changes after 12.7 km (works for laps 1..7)",
    )
    parser.add_argument(
        "--stop-pos",
        type=float,
        default=None,
        help="Optional track distance (meters) to stop and pause (e.g. 12750 for pit entry)",
    )
    parser.add_argument(
        "--pit-in",
        action="store_true",
        help="Use offline UDP pit guidance + automatic tire/fuel service to enter Le Mans pit lane",
    )
    parser.add_argument(
        "--pit-laps-left",
        type=int,
        default=3,
        help="Remaining laps after pit stop for automatic UDP fuel cutoff (default: 3)",
    )
    parser.add_argument(
        "--pit-tire-taps",
        type=int,
        default=1,
        help="Right taps from 'Don't Change' onto target tire in GT7 pit modal (default: 1 = IM)",
    )
    parser.add_argument(
        "--mu",
        type=float,
        default=1.0,
        help="Friction scale (1.0 dry RH, ~0.78-0.85 IM wet)",
    )
    parser.add_argument(
        "--tire",
        choices=("RH", "IM"),
        default="RH",
        help="Currently fitted tire compound for --auto-mu",
    )
    parser.add_argument(
        "--auto-mu",
        action="store_true",
        help="Adapt friction scale live from HUD wetness using tire_plan.wet_mu",
    )
    parser.add_argument(
        "--entry-guard",
        action="store_true",
        help="Experimental corner entry limits; offline testing only so far",
    )
    parser.add_argument(
        "--telemetry",
        type=str,
        default=None,
        help="Optional PS5 LAN IP for 60 Hz GT7 UDP telemetry (e.g. 192.168.123.8)",
    )
    parser.add_argument(
        "--vision-student",
        type=Path,
        default=None,
        help="Optional ONNX path for pure-vision ego-waypoint steering student",
    )
    parser.add_argument(
        "--udp-driver",
        action="store_true",
        help="Use 1m track_udp.npz Pure-Pursuit + optimal speed profile v*(s) over UDP",
    )
    parser.add_argument(
        "--grip-scale",
        type=float,
        default=1.00,
        help="Empirical grip scale for --udp-driver (1.00 uses calibrated mu_map directly)",
    )
    parser.add_argument(
        "--brake-scale",
        type=float,
        default=1.00,
        help="Braking deceleration multiplier for --udp-driver (default: 1.00; use ~0.76 for vintage 330 P4 brakes)",
    )
    parser.add_argument(
        "--steer-scale",
        type=float,
        default=1.00,
        help="Curvature feedforward steering multiplier for --udp-driver (default: 1.00; use ~1.25 for AWD/understeering cars like R34)",
    )
    parser.add_argument(
        "--auto-strategy",
        action="store_true",
        help="Automatically plan 3-lap vs 4-lap pit stop upfront, adjust GT7 Fuel Map live, and pit automatically",
    )
    parser.add_argument(
        "--fuel-per-lap",
        type=float,
        default=23.0,
        help="Nominal FM1 fuel consumption %% per lap (e.g. 23.0 for R92CP, 28.0 for R34)",
    )
    parser.add_argument(
        "--total-laps",
        type=int,
        default=7,
        help="Expected total race laps for --auto-strategy (default: 7 for WTC 700 30-min)",
    )
    parser.add_argument(
        "--start-fm",
        type=int,
        default=1,
        help="Initial GT7 Fuel Map (1..6) at script start (default: 1)",
    )
    parser.add_argument(
        "--on-fuel-page",
        action="store_true",
        help="Set if GT7 MFD is already on the Fuel Map page (skips initial 'left' press)",
    )
    parser.add_argument(
        "--mfd-fuel-taps",
        type=int,
        default=1,
        help="Number of 'left' taps from MFD page 1 to reach Fuel Map (1 for RWD 6-page, 2 for AWD torque-diff 7-page like R34)",
    )
    parser.add_argument(
        "--v-top",
        type=float,
        default=274.0,
        help="Top speed target (km/h) for --udp-driver (e.g. 274 R92CP, 325 330 P4 '67)",
    )
    parser.add_argument(
        "--track-map",
        type=Path,
        default=None,
        help="Optional .npz track map path for --udp-driver (default: track_udp_opt.npz)",
    )
    args = parser.parse_args()
    if args.entry_guard and not args.predict:
        parser.error("--entry-guard requires --predict")
    if args.rolling_start and args.start != 0:
        parser.error("rolling start requires --start 0")
    if not (
        0 < args.seconds <= (750 if args.two_laps else 360)
        and 0 <= args.speed <= 350
        and 0 <= args.start < 13415
    ):
        parser.error("invalid time, speed or position")
    run(args)
