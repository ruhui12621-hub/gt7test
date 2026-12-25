---
trigger: always_on
---

# GT7 Le Mans Racing & Spot-Check Workflow Rule

Follow `AGENTS.md` in the repository root for all GT7 Le Mans autonomous racing runs, post-stint audits, and algorithm optimizations:

1. **Two-Stage Pit-Exit Execution**: Split Le Mans 30-min runs into Stage 1 (Start -> L3 Pit -> `PIT_EXIT_PAUSED`) and Stage 2 (Pit Exit -> Checkered Flag). Stop after each stage to audit every 1 km segment's timeout (`diff_s`) and optimize before continuing.
2. **Mandatory Visual + Telemetry Spot-Check (`spot_check.py`)**: After every recorded lap/stint, run `python spot_check.py <session_dir> --top 1` to locate the most suspicious overrun 1 km segment, and inspect BOTH the 60 Hz telemetry trace and the synchronized 1 Hz video frames (`v_XXXX.jpg`) to catch HUD artifacts (blue curb wetness spikes, red braking-zone tire-wear spikes, MFD misreads, camera mismatches) and driving flaws (late braking, straight-line brake drops, traffic misses).
3. **Preserve Core Safety Invariants**: Keep self-healing Bumper Cam (`on_track_t0`), 45-frame median + rate-clamped `wetness`/`tire_wear`, vertical-column MFD Fuel Map detection, straight-line full braking (`|kappa| < 0.0022`), daylight close-range obstacle fallback, final-lap emergency-pit guard, and all Le Mans ILC `mu_map` safety caps.
4. **Verification Gate**: Always pass `python -m unittest discover -s . -p "test_*.py" -q` and offline digital-twin `off_track_steps == 0` before running on PS5 or pushing changes.
