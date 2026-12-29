"""Automated GT7 pit-stop service: explicit tire selection + UDP fuel-target cutoff + instant exit.

Replaces blind 'cross' presses (which accidentally selected 'Don't Change Tires' and
overfilled fuel to 100%) with a verified state machine driven by HUD + 60 Hz UDP telemetry.
"""

import time
from pathlib import Path

import cv2
import numpy as np

from pit_control import compute_refuel_pct, pit_autodrive_active


def drain_latest_packet(tel, max_reads=200):
    """Drain queued 60 Hz UDP packets and return only the freshest packet (0ms backlog)."""
    # GT7Telemetry.poll() already drains the socket and caches the last
    # packet, so it never returns None after the first valid packet.
    if hasattr(tel, "wait_fresh"):
        pkt, fresh = tel.wait_fresh(timeout=0.04)
        return pkt if fresh else None
    latest = None
    for _ in range(max_reads):
        pkt = tel.poll()
        if pkt is None:
            break
        latest = pkt
    return latest


def plan_pit_service(fuel_pct, laps_left, fuel_per_lap=18.5, reserve_pct=8.0, change_tires=True):
    """Return structured pit plan: tire change flag and exact UDP fuel cutoff %."""
    target_fuel = compute_refuel_pct(fuel_pct, fuel_per_lap, laps_left, reserve_pct=reserve_pct)
    return {
        "change_tires": bool(change_tires),
        "target_fuel_pct": float(target_fuel),
        "skip_refuel": target_fuel <= 0.0,
    }


def im_selected(im):
    """WTC 700: only confirm the highlighted IM tile, never the lower pill."""
    if im is None or im.shape != (540, 960, 3):
        return False
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    tiles = [np.median(gray[395:461, x-43:x+43]) for x in (280, 380, 480, 580, 680)]
    if max(tiles[:3] + tiles[4:]) >= 130:
        return False
    if np.median(gray[488:516, 420:540]) > 150:
        # The white lower pill stays visible even after moving up. Confirm
        # the IM outline, pointer and green icon together, with no cursor
        # remaining on the pill. Other layouts must fail closed.
        rim = (gray[392, 536:624], gray[464, 536:624],
               gray[396:460, 530], gray[396:460, 629])
        b, g, r = cv2.split(im[414:435, 568:592].astype(np.int16))
        return bool(min(np.mean(edge) for edge in rim) > 130
                    and np.count_nonzero(gray[429:443, 580:595] > 210) >= 45
                    and np.count_nonzero(gray[480:503, 475:496] > 230) < 25
                    and np.count_nonzero((g > b + 35) & (g > r + 20)) >= 15)
    # Some HUD themes leave the selected card dark and highlight
    # only the cursor. Accept a bright triangular pointer on the IM
    # card ONLY when the unselected lower pill has gone dark.
    pointer = gray[435:465, 570:604]
    cursor_on_im = np.count_nonzero(pointer > 216) > 78
    return bool(tiles[3] > 155 or cursor_on_im)


def verify_tire_change(before, after):
    """Only three consecutive valid frames showing four fresh bars count."""
    if len(before) < 3 or len(after) < 3:
        return False
    old = np.median(before[-3:], axis=0)
    new = np.max(after[-3:], axis=0)
    return bool(new.max() <= .15 and old.max() - new.max() >= .15)


def observe_tires(folder, exit_wall_time):
    """Audit 1 Hz race recordings outside the control loop while driving."""
    from camera_view import is_bumper_cam
    from mfd_nav import detect_tire_wear
    before, after = [], []
    deadline = time.monotonic() + 22
    seen = set()
    while time.monotonic() < deadline:
        for f in sorted(folder.glob("v_*.jpg"))[-120:]:
            if f in seen:
                continue
            ts = f.stat().st_mtime
            if time.time() - ts < .25:
                continue
            seen.add(f)
            im = cv2.imread(str(f))
            if im is None or not is_bumper_cam(im):
                continue
            # Reject missing HUD bars. Worn or new, the red channel stays bright.
            if min(np.mean(im[y:y+18, x:x+5, 2] > 110)
                   for x in (194, 235) for y in (480, 507)) < .8:
                continue
            w = detect_tire_wear(im)
            values = [w[k] for k in ("fl", "fr", "rl", "rr")]
            if ts < exit_wall_time - 10:
                before.append(values)
            elif ts > exit_wall_time + 2:
                after.append(values)
            if verify_tire_change(before, after):
                print("PIT_TIRE_CONFIRMED", before[-1], after[-1], flush=True)
                return
        time.sleep(1)
    print("PIT_TIRE_UNVERIFIED", before[-1:], after[-1:], flush=True)


def execute_pit_stop(
    tel_ip,
    laps_left,
    tire_right_taps=1,
    change_tires=True,
    fuel_per_lap=18.5,
    reserve_pct=8.0,
    save_dir=None,
    unpause_first=True,
    telemetry=None,
    pause_on_exit=True,
):
    """Execute a complete GT7 pit stop on PS5 using HUD + 60 Hz UDP telemetry.

    1. Unpauses if needed and waits for the tire-selection modal (never blind-presses).
    2. Navigates off 'Don't Change' onto the target tire slot (tire_right_taps) and confirms.
    3. Monitors live UDP fuel_pct and presses Cross ('Stop Refueling') at exact target_fuel_pct.
    4. Waits until pit exit hands control back (on_track & speed >= 45 kph) and optionally pauses.
    """
    import menu
    import video
    from async_runner import capture_obs_frame as capture
    from gt7_telemetry import GT7Telemetry

    save_path = Path(save_dir) if save_dir else None
    if save_path:
        save_path.mkdir(parents=True, exist_ok=True)

    tel = telemetry if telemetry is not None else GT7Telemetry(tel_ip, timeout=0.005)
    try:
        if unpause_first:
            menu.press("cross")
            time.sleep(0.5)

        # 1. Wait up to 35s for GT7 tire-selection bar at bottom of screen
        t0 = time.monotonic()
        modal_seen = False
        while time.monotonic() - t0 < 35.0:
            drain_latest_packet(tel)
            _, im = capture(video)
            if pit_autodrive_active(im):
                modal_seen = True
                if save_path:
                    cv2.imwrite(str(save_path / "pit_modal_before.jpg"), im)
                break
            time.sleep(0.15)

        if not modal_seen:
            print("PIT_MODAL_TIMEOUT", flush=True)
            return {"rolling_exit": False, "change_tires": False}
        # 2. Explicitly select new tires (move UP off 'Don't Change' onto the enabled IM slot)
        if modal_seen:
            print("PIT_MODAL_SEEN", flush=True)
            if change_tires:
                time.sleep(0.75)
                for attempt in range(3):
                    if menu.press("up") != "OK":
                        continue
                    time.sleep(0.45)
                    for _ in range(max(0, int(tire_right_taps) - 1)):
                        menu.press("right")
                        time.sleep(0.25)
                    _, selected = capture(video)
                    if save_path and selected is not None:
                        cv2.imwrite(str(save_path / f"pit_selection_{attempt}.jpg"), selected)
                    if im_selected(selected):
                        time.sleep(.12)
                        _, check = capture(video)
                        if im_selected(check):
                            break
                else:
                    print("PIT_TIRE_SELECTION_UNVERIFIED", flush=True)
                    return {"rolling_exit": False, "change_tires": False}
            if menu.press("cross") != "OK":
                print("PIT_TIRE_INPUT_FAILED", flush=True)
                return {"rolling_exit": False, "change_tires": False}
            print("PIT_TIRE_REQUESTED" if change_tires else "PIT_TIRE_SKIPPED", flush=True)
            time.sleep(1.0)

        # 3. Monitor real-time UDP fuel_pct (draining 60Hz queue every tick!)
        pkt = drain_latest_packet(tel)
        start_fuel = pkt["fuel_pct"] if pkt else 10.0
        plan = plan_pit_service(
            start_fuel,
            laps_left,
            fuel_per_lap=fuel_per_lap,
            reserve_pct=reserve_pct,
            change_tires=change_tires,
        )
        print("PIT_PLAN:", plan, f"start_fuel={start_fuel:.1f}%", flush=True)

        fuel_done = False
        seen_box_stop = False
        t_refuel = time.monotonic()
        while time.monotonic() - t_refuel < 120.0:
            pkt = drain_latest_packet(tel)
            if pkt is not None:
                elapsed = time.monotonic() - t_refuel
                if pkt["speed_kph"] < 5.0 or pkt["fuel_pct"] > start_fuel + 3.0:
                    seen_box_stop = True
                # Wait until car has stopped in pit box & fuel reaches (target - 6% nozzle shutoff lead)
                if (
                    seen_box_stop
                    and not fuel_done
                    and not plan["skip_refuel"]
                    and plan["target_fuel_pct"] < 100 and pkt["fuel_pct"] >= max(0.0, plan["target_fuel_pct"] - 6.0)
                ):
                    menu.press("cross")
                    fuel_done = True
                    print(f"PIT_REFUEL_STOP at fuel={pkt['fuel_pct']:.1f}%", flush=True)
                    time.sleep(0.5)
                # Detect pit exit handover ONLY after the car has actually stopped/serviced in pit box
                if (
                    seen_box_stop
                    and (fuel_done or plan["skip_refuel"] or pkt["fuel_pct"] >= 99.0)
                    and pkt["on_track"]
                    and pkt["speed_kph"] >= 40.0
                ):
                    if not pause_on_exit:
                        if change_tires and modal_seen and save_path:
                            from threading import Thread
                            Thread(target=observe_tires, args=(save_path, time.time()), daemon=True).start()
                        plan["rolling_exit"] = True
                        print("PIT_EXIT_ROLLING", flush=True)
                        return plan
                    for _ in range(5):
                        menu.press("options")
                        time.sleep(0.35)
                        chk = drain_latest_packet(tel)
                        if chk is not None and chk.get("paused"):
                            pkt = chk
                            break
                    if pkt.get("paused"):
                        print(
                            f"PIT_EXIT_PAUSED speed={pkt['speed_kph']:.1f} fuel={pkt['fuel_pct']:.1f}%",
                            flush=True,
                        )
                        if save_path:
                            _, im = capture(video)
                            cv2.imwrite(str(save_path / "pit_exit.jpg"), im)
                        return plan
            time.sleep(0.08)
        return plan
    finally:
        if telemetry is None:
            tel.close()
