# GT7 Le Mans Autonomous Racing Stack (60 Hz UDP + 15 Hz Vision + Auto-ILC)

End-to-end closed-loop autonomous racing system for **Gran Turismo 7** (PS5 via [ChiakiForge](https://github.com/ruhui12621-hub/ChiakiForge) + [chiaki-ng-controller](https://github.com/ruhui12621-hub/chiaki-ng-controller) + 60 Hz Salsa20 UDP telemetry) targeting **Circuit de la Sarthe WTC 700 (30-min)**.

## Architecture

| Layer | Core Modules | Role |
| :--- | :--- | :--- |
| **60 Hz Telemetry** | `gt7_telemetry.py` | Pure-Python Salsa20 UDP client (`33739/33740`): `(x, y, z, vx, vz, speed_kph, yaw_rate, front_slip, rear_slip, tire_temp, fuel_pct, lap, car_id)`. |
| **Decoupled Runner** | `async_runner.py` | **~47–60 Hz** UDP motion control main thread + **15 Hz** async OBS vision thread (`TrafficMPC`, wetness, tire wear, pit modal, camera/MFD checks). Logs `udp_60hz.csv`. |
| **60 Hz Controller** | `udp_driver.py`, `udp_track.py` | Pure-Pursuit/Stanley + per-car nonlinear steering curve `K_steer(v)` (`0–320 km/h`) + dynamic latency lookahead + friction-circle **Trail-Braking** + 4-wheel slip ABS/TCS/yaw damping + adaptive tire-wear grip scaling. |
| **15 Hz Perception & HUD** | `traffic_model.py`, `traffic_net.pt`, `camera_view.py`, `mfd_nav.py`, `tire_plan.py` | Lightweight PyTorch CNN (`TrafficNet`, `<2 ms` CPU) + high-speed anti-rear-end MPC; auto Bumper Cam switcher (`R1`); bottom-up core tire-wear detector; cross-car visual MFD Fuel Map navigator. |
| **Auto Pit & Strategy** | `strategy_model.py`, `pit_control.py`, `pit_service.py`, `pit_waypoints.npy` | Upfront optimal 3-lap vs 4-lap pit planner (`FM1–FM6`), live MFD fuel-map adjustment, sustained tire-wear pit trigger, fast curvature-bounded pit entry, explicit tire selection & UDP fuel cutoff. |
| **Online Vehicle ID & Auto-ILC** | `vehicle_id.py`, `offline_sim.py`, `min_curvature_line.py`, `auto_ilc.py`, `auto_loop.py`, `sector_audit.py` | 1-lap system identification (`K_steer(v)`, `a_acc(v)`, `brake_scale`, `grip_scale`, end-to-end `latency_s`, `fuel_per_lap_fm1`) → `profiles/car_<id>.json` → generalized offline digital-twin ILC (`auto_loop.py`) → live Sim-to-Real 50 m ILC (`auto_ilc.py`). |

## Verified Benchmarks (PS5 Live)

- **R34 GT-R V·spec II Nür '02 (`car_id=210`, `VRH35Z-R92CP`, `PP 699.90`, `1,001 PS / 1,083 kg`, Aero `187/380`, AWD `40:60`, IM)**:
  - Decoupled 60 Hz runner: **`46.7 Hz`** achieved control rate, **`96 ms`** end-to-end latency, **`313.4 km/h`** top speed, `0.67 m` median lateral error, **`4'36.09`** from P20 rolling start to pit entry.
  - Verified clean dry lap: **`4'46.675`** (`-11.94 s` vs baseline); offline digital-twin ILC converged to **`4'10.95`** (0 penalties, 0 off-track).
- **Nissan R92CP '92 (`PP 699.96`, `493 PS / 901 kg`, IM)**: **`4'40.631`** FL, P3 podium, 1-stop `pit@L4`.

## Quick Start (Windows PowerShell 5.1)

```powershell
$env:PYTHONPATH = 'C:\Users\admin\Desktop\ChiakiForge-Windows-x64\ChiakiForge;C:\Users\admin\Documents\Codex\2026-12-20\obs-2\work\lib;.'

# 1. Run full unit test suite (81/81)
python -m unittest discover -s . -p "test_*.py" -q

# 2. Run 60 Hz decoupled live lap with auto-calibrated profile & auto strategy
python async_runner.py ..\R34_RUN `
  --track-map track_udp_r34_ilc.npz `
  --profile profiles\car_210_r34.json `
  --seconds 340 --tire IM --auto-mu --one-lap --auto-strategy --total-laps 7

# 3. 1-Lap Online Vehicle ID + 12-Round Offline Digital-Twin ILC (any car)
python auto_loop.py ..\R34_RUN `
  --base-track track_udp.npz `
  --profile-out profiles\car_new.json `
  --track-out track_udp_car_new_ilc.npz --rounds 12

# 4. Post-Lap Suspicious-Segment Visual + Telemetry Spot-Check (see AGENTS.md for full handoff rules)
python spot_check.py runs\r2_stage2 --top 1
```
