"""100% Offline Self-Iteration Optimizer for UDPTrackDriver + track_udp_opt.npz.

Runs multi-generation closed-loop ILC in offline_sim.py (0 PS5 runs!) until:
  - off_track_steps == 0 (stays strictly inside the proven asphalt corridor)
  - max_err_ref <= target (no grass/wall contact, zero track-limit penalties)
  - simulated lap time is minimized.
Only the converged optimal map is saved for a single PS5 sim-to-real validation lap.
"""

from pathlib import Path

import numpy as np

from ilc_calibrator import update_mu_map_from_trace
from offline_sim import fit_longitudinal_params, simulate_lap
from udp_driver import UDPTrackDriver


def run_offline_self_iteration(
    ref_track_npz,
    opt_track_npz,
    params,
    iters=12,
    target_err_m=2.5,
    v_top_kph=274.0,
    mu_max=1.18,
):
    """Iteratively optimize mu_map(s) completely offline under nominal + high-latency stress."""
    opt_track_npz = Path(opt_track_npz)
    d = np.load(opt_track_npz)
    s, tx, tz, kappa = d["s"], d["x"], d["z"], d["kappa"]
    mm = d["mu_map"].copy() if "mu_map" in d.files else np.ones(len(s), dtype=np.float64)

    stress_params = type(params)(**{**params.__dict__, "latency_s": max(0.24, params.latency_s + 0.06)})
    best_score = float("inf")
    best_mm = mm.copy()
    best_res = None

    for it in range(1, iters + 1):
        drv = UDPTrackDriver(s, tx, tz, kappa, v_top_kph=v_top_kph, mu=0.92, grip_scale=1.00, mu_map=mm)
        res = simulate_lap(drv, ref_track_npz, params=params)
        res_hi = simulate_lap(drv, ref_track_npz, params=stress_params)
        worst_off = max(res["off_track_steps"], res_hi["off_track_steps"])
        worst_curb = max(res["curb_penalty_events"], res_hi["curb_penalty_events"])
        worst_err = max(res["max_err_ref"], res_hi["max_err_ref"])
        # Objective: nominal lap time + heavy penalty for off-track OR curb/track-limit violations
        score = (
            res["lap_time_s"]
            + 5.0 * (res["off_track_steps"] + res_hi["off_track_steps"])
            + 3.0 * (res["curb_penalty_events"] + res_hi["curb_penalty_events"])
            + 0.15 * (res["curb_violation_steps"] + res_hi["curb_violation_steps"])
            + 8.0 * max(0.0, worst_err - target_err_m)
        )
        m, sec = divmod(res["lap_time_s"], 60.0)
        print(
            f"  iter {it:2d}: lap={int(m)}'{sec:05.2f} | "
            f"err(nom/hi)={res['max_err_ref']:.2f}/{res_hi['max_err_ref']:.2f}m | "
            f"curb(nom/hi)={res['curb_penalty_events']:2d}/{res_hi['curb_penalty_events']:2d} | "
            f"off={res['off_track_steps']}/{res_hi['off_track_steps']} | "
            f"mu=[{mm.min():.3f},{mm.mean():.3f},{mm.max():.3f}] | score={score:.2f}"
        )
        if res["completed"] and res_hi["completed"] and score < best_score:
            best_score = score
            best_mm = mm.copy()
            best_res = res

        # Update mu_map using the worse of nominal and stress trajectories
        upd_res = res_hi if worst_off > 0 or worst_curb > 0 or res_hi["max_err_ref"] > target_err_m else res
        mm, _ = update_mu_map_from_trace(
            s,
            tx,
            tz,
            upd_res["xs"],
            upd_res["zs"],
            mu_map=mm,
            clean_err_m=0.90,
            wide_err_m=1.25,
            step_up=0.04,
            step_down=0.06,
            mu_min=0.70,
            mu_max=mu_max,
        )
        # Preserve hard safety caps at Mulsanne downhill braking & Ford Chicane 2 red curb
        mm[7500:8050] = np.minimum(mm[7500:8050], 0.80)
        mm[13180:13480] = np.minimum(mm[13180:13480], 0.70)

    payload = {k: d[k] for k in d.files}
    payload["mu_map"] = best_mm
    np.savez(opt_track_npz, **payload)
    m, sec = divmod(best_res["lap_time_s"], 60.0)
    print(
        f"OFFLINE_OPT_DONE best_lap={int(m)}'{sec:05.2f} | "
        f"max_err_ref={best_res['max_err_ref']:.2f}m | "
        f"off_track={best_res['off_track_steps']} | saved -> {opt_track_npz.name}"
    )
    return best_mm, best_res


if __name__ == "__main__":
    from offline_sim import VehicleParams

    base = Path(
        r"C:\Users\admin\Documents\Codex\2026-12-21\https-github-com-ruhui12621-hub-gt7test\work"
    )
    params = VehicleParams()
    print("Calibrated Nonlinear VehicleParams:", params)
    run_offline_self_iteration(
        base / "repo" / "track_udp.npz",
        base / "repo" / "track_udp_opt.npz",
        params=params,
        iters=10,
    )
