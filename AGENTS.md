# GT7 Le Mans Autonomous Racing — AI Handoff & Engineering Rules

Any AI agent opening this repository MUST follow these workflow, verification, and post-lap spot-check rules before modifying code or running PS5 sessions.

Read [HANDOFF.md](HANDOFF.md) first for program setup, verification, pit handling and diagnostics. Never start the runner just to inspect game state.

## 每次修复后同步到 GitHub

每完成一次修复，立即执行第 4 节的全部验证。验证通过后，单独提交该次修复所需的代码、测试和文档，并推送到 GitHub 的 `origin/main`，不要等到比赛结束或积累多个修复后再推送。推送后用 `git ls-remote origin refs/heads/main` 核对远端提交与本地 `git rev-parse HEAD` 一致。同步失败时保留本地改动，排查并重试，未核实前不得声称已同步。不要强制推送，不要提交原始遥测、采集帧、运行日志、密钥或无关改动。

## 0. Companion Repositories (Input & Capture Stack)
When investigating controller latency, Named Pipe `menu.Driver()` IPC, OBS frame capture, or Chiaki UDP feedback transmission, refer directly to these upstream source repositories (no need to ask the user for locations):
- **ChiakiForge (Windows Bundle, Named Pipe `api/menu.py`, OBS `api/forge-frame.c` / `api/video.py`)**: https://github.com/ruhui12621-hub/ChiakiForge
- **Chiaki Controller Core (`gui/include/menuapi.h`, `lib/src/feedbacksender.c`, C/Qt controller sender)**: https://github.com/ruhui12621-hub/chiaki-ng-controller

## 1. Continuous WTC 700 race and pit exception
- Run with `--auto-strategy --total-laps 0 --stop-on-overtaken --seconds 2300`. Add `--rolling-start` only from the grid. When resuming use the actual `--initial-fm`.
- **进站前后被超车直接继续，不报告、不暂停。** Only on the planned pit lap, silence position losses from 12,500 m through pit service. Reconnect the driver automatically on rolling exit. Ignore losses for the next 30 seconds, then establish a fresh stable rank. Never replay suppressed passes or compare with the pre-pit best.
- If a previous runner already paused for a pit-related loss, verify the pause menu and resume directly with `--pit-exit-grace`. Do not retry or wait for a review. Keep ordinary overtaken and incident checks elsewhere, including earlier on the pit lap.
- Audit the lap and service from recorded data while driving or at the next ordinary stop. Keep the verification gate before every run and sync. No mandatory pit-exit pause.

### 勒芒 WTC 700 换胎失败防护
- 选胎菜单尚未稳定时，上方向键可能被忽略，确认键会选中“不更换”，导致只加油。旧版曾把按键回执误记为换胎成功。
- 永远先核对实际高亮轮胎，排除“不更换”，再确认。重试仍无法核实就记录失败，不能盲按。进站掉位静默规则不能掩盖选胎失败或车辆故障。
- 960×540 车头视角的胎条从上向下变红，前轮 y=480..497，后轮 y=507..524。出站需用连续有效画面复核四轮白条恢复、磨损较进站前下降。不得把 HUD 消失、平滑数值重置、按键回执、加满油或切换到加油界面当成已换胎。
- 保留入站、选胎、出站证据在本地。向用户分别说明换胎与加油结果。未核实须明确标记，不得报告成功。

## 2. Mandatory Post-Lap Timeout Audit & Visual Spot-Check Mechanism
Never optimize purely from aggregate lap times or CSV averages. After every completed stint or lap:
1. **Run `spot_check.py`** on the session directory (set `$run` as in HANDOFF.md).
   ```powershell
   python spot_check.py $run --top 1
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
   - For WTC 700 overtaking audits, including every resume after a stop, run `async_runner.py` with `--stop-on-overtaken`.
   - Outside the pit exception above, as soon as top-left GT7 rank (`read_race_rank`) drops (`cur_rank > best_rank`) continuously for `>= 1.0 s`, the runner prints `OVERTAKEN_STOP` and automatically pauses GT7 so you can immediately inspect the preceding 5 seconds of 60 Hz telemetry + `v_*.jpg` frames, diagnose the exact root cause, and fix it.
   - **Restart after severe errors**. For a crash, substantial excursion or comparable loss of control, diagnose and fix the cause, pass the verification gate, then use Retry from the confirmed pause menu and run with `--rolling-start --stop-on-overtaken`. For an ordinary pass, review and optimize, then resume the same race with `--stop-on-overtaken` and without `--rolling-start`. If the user requests a paused handoff, leave the game paused.
   - Treat `OFF_TRACK_STOP` as a review trigger. Inspect the footage before classifying an incident. Verify the UDP pause flag after any stop.
6. **Unattended Time-Trial Auto-ILC (`--auto-ilc-loop`)**:
   - To tune `mu_map` and auto-learn 3D track elevation/slope `y(s), slope(s)` with zero human intervention, enter GT7 Time Trial (empty track) and run:
     ```powershell
     python async_runner.py ..\run_tt_auto_ilc --telemetry $env:PS5_IP --track-map track_udp_r34_ilc.npz --profile profiles/car_210_r34.json --auto-ilc-loop --max-ilc-laps 10 --seconds 3600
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
1. Run full unit test suite (all tests must pass):
   ```powershell
   $env:PYTHONPATH = "$env:CHIAKI_API;$env:OBS_API;."  # See HANDOFF.md
   python -m unittest discover -s . -p "test_*.py" -q
   python verify_lemans.py
   ```
2. Verify offline digital-twin simulation (`offline_sim.py` with `MPCTrackDriver` + `profiles/car_210_r34.json` + `track_udp_r34_ilc.npz`) completes with **`off_track_steps == 0`**.

## 5. Architecture and historical benchmarks
- **Control & Perception Stack**:
  - **Event-driven 60 Hz loop** (`gt7_telemetry.py` `wait_fresh()` + `_AsyncDriverSender` non-blocking IPC): achieved **`59.7 Hz`** (`dt_med = 16.0 ms`) live on PS5.
  - **GIL-free isolated-process vision** (`ProcessVisionWorker` via Windows `spawn` + shared memory, `ABOVE_NORMAL` control / `BELOW_NORMAL` vision priority).
  - **Spatio-Temporal Frenet Corridor MPC** (`mpc_driver.py` + `traffic_model.py`): 12-step (0.84 s) joint steering & rival-matched braking corridor with blind-spot side-proximity guards and active oversteer spin-catch.
  - **3D Slope + High-Speed Steering-Saturation Physics** (`udp_track.py`, `udp_driver.py`): `solve_min_time_profile` incorporates `g * sin(theta(s))` longitudinal road grade and high-speed (`v >= 160 km/h`) DualSense steering-saturation limits.
  - **Unattended Time-Trial Auto-ILC (`--auto-ilc-loop`)** (`auto_ilc.py`, `async_runner.py`): 4-signal (`lat_err`, `abs_steer`, `front_slip`, `rear_slip`) two-tier (`+6%` / `+2.5%`) per-30m hot-reload (`< 2 ms`), automatic 3D `y(s)/slope(s)` learning, and live GT7 teleport-reset self-healing (`AUTO_ILC_RESET_HEAL` + repeated-reset stop guard).
  - **Multi-Car Offline Traffic Simulator** (`offline_sim.py` `RivalCar` + `simulate_traffic_scenario`): sub-second CPU batch stress-testing of overtaking & collision avoidance.
- **Verified Live PS5 Benchmarks (R34 `car_id=210`, PP 699.90, IM)**:
  - **Time Trial (dry, 0 resets, 0 crashes)**: **`4'36.749`** (`med_err = 0.311 m`, `p95_err = 1.00 m`, `full_gas = 63.0%`, `v_max = 318.2 km/h`).
  - **Track maps (`track_udp_r34_ilc.npz` & `track_udp.npz`)**: include learned 3D elevation `y ∈ [-12.8, +24.6] m` / `slope ∈ [-0.066, +0.065]`, fixed 9050 m narrow-kink line (`+2.2 m` right), and legal Ford Chicane 2 line (around red/blue island, zero Time Trial resets, `HARD_MU_CAPS` locked at `0.50`).
- **Next High-Leverage Optimization Target**:
  - Apply **minimum-curvature (outside-inside-outside) racing line optimization** (`min_curvature_line.py`) on top of the 3D-slope map + push Porsche Curves (`mu_med = 1.10`) to break **`4'25`** dry pace (matching/beating leading WTC 700 AI).
