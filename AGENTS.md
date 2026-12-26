# GT7 Le Mans Autonomous Racing — AI Handoff & Engineering Rules

Any AI agent opening this repository MUST follow these workflow, verification, and post-lap spot-check rules before modifying code or running PS5 sessions.

## 0. Companion Repositories (Input & Capture Stack)
When investigating controller latency, Named Pipe `menu.Driver()` IPC, OBS frame capture, or Chiaki UDP feedback transmission, refer directly to these upstream source repositories (no need to ask the user for locations):
- **ChiakiForge (Windows Bundle, Named Pipe `api/menu.py`, OBS `api/forge-frame.c` / `api/video.py`)**: https://github.com/ruhui12621-hub/ChiakiForge
- **Chiaki Controller Core (`gui/include/menuapi.h`, `lib/src/feedbacksender.c`, C/Qt controller sender)**: https://github.com/ruhui12621-hub/chiaki-ng-controller

## 1. Two-Stage Pit-Exit Race Workflow
- Always run Le Mans WTC 700 (30-min) in **two stages split at Pit Exit (`PIT_EXIT_PAUSED`)**:
  1. **Stage 1**: Rolling start (`--rolling-start --auto-strategy --total-laps 0 --seconds 1200`) -> Laps 1–3 -> Pit stop (fresh IM tires + full tank) -> automatic `PIT_EXIT_PAUSED`.
  2. **Post-Stage-1 Review & Optimization**: Pause driving, audit every 1 km segment's timeout (`diff_s`), run the **Visual Spot-Check** below, apply targeted algorithm/ILC improvements, and verify unit tests + offline sim.
  3. **Stage 2**: Resume from `PIT_EXIT_PAUSED` (`--auto-strategy --total-laps 0 --seconds 1250`, no `--rolling-start`) -> Checkered Flag (P1).
  4. **Post-Stage-2 Review**: Repeat timeout audit + Visual Spot-Check, update `track_udp_r34_ilc.npz` via clean ILC, verify tests, and commit/sync.

## 2. Mandatory Post-Lap Timeout Audit & Visual Spot-Check Mechanism
Never optimize purely from aggregate lap times or CSV averages. After every completed stint or lap:
1. **Run `spot_check.py`** on the session directory:
   ```powershell
   python spot_check.py <session_dir> --top 1
   ```
2. **Find the most suspicious overrun 1 km segment** (`diff_s` vs offline digital-twin reference timetable).
3. **Inspect BOTH synchronized 60 Hz telemetry AND 1 Hz recorded video frames (`v_XXXX.jpg`)** covering `[t_start - 2s, t_end + 2s]`:
   - Check for **HUD perception artifacts**:
     - Blue/yellow Le Mans curbs passing behind the transparent wetness bar (must NOT spike `wetness`).
     - Red braking-zone assist stripes passing behind the transparent tire bars (must NOT spike `tire_wear`).
     - MFD page misreads (e.g., Session Best green+red boxes mistaken for Fuel Map).
   - Check for **control & vehicle dynamics issues**:
     - Straight-line braking pressure drops (`brake < 255` in heavy braking zones) or late braking overshoots.
     - High-speed steering oscillations (`TANK_SLAPPER`) or narrow-kink wall resets (`8800–9280m`).
     - Traffic evasion misses (e.g., daylight non-braking cars with dim taillights) or wrong camera view.
4. **Fix root causes in code/parameters first**, then run safe clean Sim-to-Real ILC (`lap_auditor.py`) on traffic-free, dry/light-damp segments only.
5. **Overtaken Audit Mode (`--stop-on-overtaken`)**:
   - When diagnosing race-craft or pace drops, run `async_runner.py` with `--stop-on-overtaken`.
   - As soon as top-left GT7 rank (`read_race_rank`) drops (`cur_rank > best_rank`) continuously for `>= 1.0 s`, the runner prints `OVERTAKEN_STOP` and automatically pauses GT7 so you can immediately inspect the preceding 5 seconds of 60 Hz telemetry + `v_*.jpg` frames, diagnose the exact root cause, and fix it.
   - **Auto-Restart Rule**: Once the overtake root cause is fixed, unit-tested, and pushed, **immediately click Retry (`right` -> `cross`) and restart the race with `--stop-on-overtaken`** without waiting to ask the user.
6. **Unattended Time-Trial Auto-ILC (`--auto-ilc-loop`)**:
   - To tune `mu_map` and auto-learn 3D track elevation/slope `y(s), slope(s)` with zero human intervention, enter GT7 Time Trial (empty track) and run:
     ```powershell
     python async_runner.py <session_dir> --track-map track_udp_r34_ilc.npz --profile profiles/car_210_r34.json --auto-ilc-loop --max-ilc-laps 10 --seconds 3600
     ```
   - At every lap crossing, the runner runs 4-signal ILC (`lat_err`, `abs_steer`, `front_slip`, `rear_slip`), learns 3D `y(s)` / `slope(s)` from UDP, hot-reloads `udp_drv.update_mu_map()` in `< 2 ms`, and atomically persists the upgraded `.npz` until convergence.

## 3. Non-Negotiable Safety & Architecture Invariants
- **Self-Healing Bumper Cam (`async_runner.py`)**:
  - Camera verification starts from `on_track_t0` (`>= 6.0s` rolling start / `>= 2.0s` resume), never from script launch time.
  - Never permanently lock `cam_checked = True`; require `1.5s` continuous non-bumper before tapping `R1`, with `>= 1.2s` settle spacing between taps.
- **Anti-Spike HUD Filtering (`async_runner.py`)**:
  - `wetness` and `tire_wear` MUST pass through a **45-frame (~3s) rolling median + physical rate clamp** (`|dw/dt| <= 0.04/s`, `|d_wear/dt| <= 0.025/s`).
- **MFD Fuel Map Verification (`mfd_nav.py`)**:
  - `"fuel_map"` classification MUST enforce vertical column alignment (`|mean_x(green) - mean_x(red/yellow)| <= 28 px`) so Session Best is never misclassified.
- **Braking & Steering Stability (`udp_driver.py`, `mpc_driver.py`)**:
  - Keep R34 `aero_brk_k = 0.00045` (calibrated to measured PS5 `13.05 m/s^2` decel).
  - Never apply friction-circle trail-brake pressure reduction on straight-line braking (`|kappa| < 0.0022`).
- **Le Mans Safety Caps (`lap_auditor.py`)**:
  - Always preserve heavy-braking & high-speed corner caps during ILC: Chicane 1 (`3650–4150m: 0.88`), Chicane 2 (`5650–6220m: 0.85`), Mulsanne (`7500–8050m: 0.85`), Narrow Kink (`8800–9280m: 0.84`), Indianapolis (`9300–9750m: 0.84`), Arnage (`9750–10150m: 0.86`), Porsche Entry (`11150–11600m: 0.86`), Porsche Mid (`11900–12300m: 0.84`), Ford Chicane 2 (`13180–13480m: 0.78`).
- **Late-Race Pit Guard (`async_runner.py`)**:
  - Never trigger `AUTO_STRATEGY_EMERGENCY_PIT` on the final lap (`cur_lap >= eff_total_laps`). Only fill full tank (`max(4, laps_left)`) on mid-race pits (`<= L3`).

## 4. Verification Gate Before Every PS5 Run & Commit
1. Run full unit test suite (must be 100% pass):
   ```powershell
   python -m unittest discover -s . -p "test_*.py" -q
   ```
2. Verify offline digital-twin simulation (`offline_sim.py` with `MPCTrackDriver` + `profiles/car_210_r34.json` + `track_udp_r34_ilc.npz`) completes with **`off_track_steps == 0`**.
