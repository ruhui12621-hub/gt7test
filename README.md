# GT7 Le Mans Autonomous Racing Stack (60 Hz UDP + 15 Hz Vision + Auto-ILC)

**[程序交接与运行说明](HANDOFF.md)** — 勒芒 WTC 700，进站前后掉位直接继续，不报告、不暂停。出站后 30 秒重新建立名次基准。详见 [AGENTS.md](AGENTS.md)。

End-to-end closed-loop autonomous racing system for **Gran Turismo 7** (PS5 via [ChiakiForge](https://github.com/ruhui12621-hub/ChiakiForge) + [chiaki-ng-controller](https://github.com/ruhui12621-hub/chiaki-ng-controller) + 60 Hz Salsa20 UDP telemetry) targeting **Circuit de la Sarthe WTC 700 (30-min)**.

## Architecture

| Layer | Core Modules | Role |
| :--- | :--- | :--- |
| **60 Hz Telemetry** | `gt7_telemetry.py` | Pure-Python Salsa20 UDP client (`33739/33740`): `(x, y, z, vx, vz, speed_kph, yaw_rate, front_slip, rear_slip, tire_temp, fuel_pct, lap, car_id)`. |
| **Decoupled Runner** | `async_runner.py` | **59.7 Hz** event-driven UDP motion control main process (`wait_fresh()` + `_AsyncDriverSender`) + isolated-process **15 Hz** `ProcessVisionWorker` (zero GIL contention). Supports `--auto-ilc-loop` and `--stop-on-overtaken`. |
| **60 Hz Controller** | `mpc_driver.py`, `udp_driver.py`, `udp_track.py` | 12-step (0.84 s) Spatio-Temporal Frenet Corridor LTV-MPC + 3D road-grade `slope(s)` gravity braking/accel + high-speed (`>=160 km/h`) DualSense steering-saturation cap + 4-wheel slip ABS/TCS/spin-catch. |
| **15 Hz Perception & HUD** | `traffic_model.py`, `traffic_net.pt`, `camera_view.py`, `mfd_nav.py`, `tire_plan.py` | Lightweight PyTorch CNN (`TrafficNet`, `<2 ms` CPU) + Frenet rival trajectory predictor + side-proximity blind-spot guard; auto Bumper Cam (`R1`); rank OCR (`rank_digits.npy`); tire-wear & MFD Fuel Map detector. |
| **Auto Pit & Strategy** | `strategy_model.py`, `pit_control.py`, `pit_service.py`, `pit_waypoints.npy` | Upfront optimal 1-stop pit planner (up to FM4 before service and FM6 after service or from lap 4), live countdown total-laps estimator, sustained tire-wear pit trigger, curvature-bounded pit entry, explicit tire selection & UDP fuel cutoff. |
| **Online Vehicle ID & Auto-ILC** | `vehicle_id.py`, `offline_sim.py`, `min_curvature_line.py`, `auto_ilc.py`, `auto_loop.py`, `sector_audit.py` | 1-lap system identification (`profiles/car_<id>.json`) → offline single/multi-car digital twin (`simulate_lap` & `simulate_traffic_scenario`) → unattended live Time-Trial hot-reload Auto-ILC (`--auto-ilc-loop`) with automatic 3D elevation/slope learning and teleport-reset self-healing. |

## Verified Benchmarks (PS5 Live)

- **R34 GT-R V·spec II Nür '02 (`car_id=210`, `PP 699.90`, `931–1,001 PS / 1,083 kg`, AWD, IM)**:
  - **59.7 Hz** event-driven control rate (`dt_med = 16.0 ms`), **`96 ms`** end-to-end latency, **`318.2 km/h`** top speed, **`0.311 m`** median lateral error (`p95 = 1.00 m`).
  - **Unattended Time Trial (dry, 0 resets, 0 crashes, learned 3D elevation/slope)**: **`4'36.749`** official GT7 best lap. See [verification instructions](HANDOFF.md) for offline simulation and tests.
- **Nissan R92CP '92 (`PP 699.96`, `493 PS / 901 kg`, IM)**: **`4'40.631`** FL, P3 podium, 1-stop `pit@L4`.

## Quick Start (Windows PowerShell)

Follow [HANDOFF.md](HANDOFF.md) for setup and read-only checks. Choose either Time Trial or WTC 700. Each runner command sends Cross to the console. Use a new output directory for every run.

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "$env:CHIAKI_API;$env:OBS_API;."  # Set both API paths and PS5_IP per HANDOFF.md

# 1. Run full unit test suite
python -m unittest discover -s . -p "test_*.py" -q
python verify_lemans.py

# 2. Unattended Time-Trial Auto-ILC (learns 3D slope + hot-reloads mu_map every lap)
python async_runner.py ..\run_tt_auto_ilc `
  --telemetry $env:PS5_IP --track-map track_udp_r34_ilc.npz `
  --profile profiles\car_210_r34.json `
  --tire IM --auto-mu --auto-ilc-loop --max-ilc-laps 6 --seconds 2400

# 3. Run 60 Hz WTC 700 30-min race (P20 rolling start -> auto pit@L3)
python async_runner.py ..\run_wtc700 `
  --telemetry $env:PS5_IP --track-map track_udp_r34_ilc.npz `
  --profile profiles\car_210_r34.json `
  --seconds 2300 --tire IM --auto-mu --rolling-start --auto-strategy --total-laps 0 --stop-on-overtaken

# 4. Post-Lap Suspicious-Segment Visual + Telemetry Spot-Check (see AGENTS.md for full handoff rules)
python spot_check.py ..\run_wtc700 --top 1
```
