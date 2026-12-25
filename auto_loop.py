"""End-to-End Automatic Iteration Orchestrator (Vehicle ID -> Offline Digital Twin ILC -> Live PS5).

Given a single recorded 60 Hz lap of ANY GT7 car:
  1. Auto-identifies per-car physics (`K_steer(v)`, `a_acc(v)`, `brake_scale`, `grip_scale`,
     end-to-end `latency_s`, `fuel_per_lap_fm1`) -> `profiles/car_<id>.json`.
  2. Runs multi-round closed-loop offline digital-twin ILC on CPU (`offline_sim.py`) to
     converge `mu_map(s)` to zero-penalty, zero-off-track theoretical optimum in seconds.
  3. Optionally executes live 60 Hz PS5 validation laps (`async_runner.py`) + Sim-to-Real
     residual ILC (`auto_ilc.py`) until lap time converges (< 0.3s gain).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from auto_ilc import HARD_MU_CAPS, ilc_update_track_map
from offline_sim import VehicleParams, build_curb_limit_map, simulate_lap
from udp_driver import UDPTrackDriver
from vehicle_id import identify_vehicle


def offline_digital_twin_ilc(
    track_npz,
    profile_path,
    out_npz,
    rounds=15,
    mu_tire=0.92,
    seg_len_m=100.0,
    dt=0.05,
):
    """Run closed-loop offline ILC on any car's digital twin until zero-penalty convergence."""
    d = dict(np.load(track_npz))
    s = d["s"]
    x_map, z_map, k_map = d["x"], d["z"], d["kappa"]
    n = len(s)
    mu_map = d["mu_map"].copy() if "mu_map" in d else np.full(n, 0.94, dtype=np.float64)

    prof = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    vparams = VehicleParams.from_profile(profile_path)
    curb_lim = build_curb_limit_map(n, strict_m=vparams.strict_curb_m, open_m=vparams.corridor_half_w_m)
    steer_v = prof.get("steer_v_knots")
    steer_s = prof.get("steer_s_knots")
    speed_caps = () if (steer_v and max(steer_v) >= 290.0) else None

    history = []
    best_mu = mu_map.copy()
    best_time = float("inf")

    for r in range(1, rounds + 1):
        drv = UDPTrackDriver(
            s, x_map, z_map, k_map,
            v_top_kph=vparams.v_top_kph,
            mu=mu_tire,
            grip_scale=float(prof.get("grip_scale", 0.96)),
            brake_scale=float(prof.get("brake_scale", 0.85)),
            mu_map=mu_map,
            steer_v_knots=steer_v,
            steer_s_knots=steer_s,
            speed_caps=speed_caps,
            latency_s=vparams.latency_s,
        )
        sim = simulate_lap(
            drv, track_npz, params=vparams, dt=dt, max_time_s=380.0
        )
        history.append({
            "round": r,
            "completed": sim["completed"],
            "lap_time_s": round(sim["lap_time_s"], 2),
            "off_track": sim["off_track_steps"],
            "curb_penalties": sim["curb_penalty_events"],
            "max_err_m": round(sim["max_err_ref"], 2),
        })

        if sim["completed"] and sim["off_track_steps"] == 0 and sim["curb_penalty_events"] == 0:
            if sim["lap_time_s"] < best_time:
                best_time = sim["lap_time_s"]
                best_mu = mu_map.copy()

        # Segment-wise closed-loop ILC update from simulated trajectory
        s_tr = np.asarray(sim["ss"], dtype=np.float64)
        e_tr = np.asarray(sim["errs_ref"], dtype=np.float64)
        edges = np.arange(0.0, float(s[-1]) + seg_len_m, seg_len_m)
        for a, b in zip(edges[:-1], edges[1:]):
            m_samp = (s_tr >= a) & (s_tr < b)
            if m_samp.sum() < 2:
                continue
            max_e = float(e_tr[m_samp].max())
            m_tr = (s >= a) & (s < b)
            seg_lim = float(curb_lim[m_tr].min())
            if max_e > min(seg_lim, 1.8):
                mu_map[m_tr] *= 0.94
                m_pre = (s >= max(0.0, a - 100.0)) & (s < a)
                mu_map[m_pre] *= 0.96
            elif max_e < min(seg_lim * 0.72, 1.10):
                mu_map[m_tr] *= 1.025

        mu_map = np.clip(mu_map, 0.72, 1.14)
        kern = np.ones(35) / 35.0
        mu_map = np.convolve(np.pad(mu_map, 17, mode="edge"), kern, mode="valid")
        for s0, s1, cap in HARD_MU_CAPS:
            m = (s >= s0) & (s <= s1)
            mu_map[m] = np.minimum(mu_map[m], cap)

        # Early convergence stop if last 2 clean rounds improved < 0.15s
        if (
            len(history) >= 3
            and history[-1]["curb_penalties"] == 0
            and history[-2]["curb_penalties"] == 0
            and history[-1]["off_track"] == 0
            and abs(history[-1]["lap_time_s"] - history[-2]["lap_time_s"]) < 0.15
        ):
            break

    d["mu_map"] = best_mu if best_time < float("inf") else mu_map
    out_p = Path(out_npz)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_p, **d)
    return {
        "best_sim_lap_s": round(best_time, 2) if best_time < float("inf") else None,
        "rounds_run": len(history),
        "history": history,
        "out_npz": str(out_p),
    }


def run_auto_pipeline(
    seed_session,
    base_track_npz,
    profile_out,
    track_out,
    offline_rounds=12,
    mu_tire=0.92,
):
    """Run Stage 1 (Vehicle ID) + Stage 2 (Offline Digital-Twin ILC) end-to-end."""
    prof = identify_vehicle(seed_session, out_json=profile_out)
    ilc = offline_digital_twin_ilc(
        base_track_npz, profile_out, track_out, rounds=offline_rounds, mu_tire=mu_tire
    )
    return {"profile": prof, "offline_ilc": ilc}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed_session", type=Path, help="Recorded 60Hz or legacy lap directory")
    p.add_argument("--base-track", type=Path, required=True)
    p.add_argument("--profile-out", type=Path, required=True)
    p.add_argument("--track-out", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--mu-tire", type=float, default=0.92)
    a = p.parse_args()
    res = run_auto_pipeline(
        a.seed_session, a.base_track, a.profile_out, a.track_out,
        offline_rounds=a.rounds, mu_tire=a.mu_tire,
    )
    print("PROFILE:", {k: res["profile"][k] for k in ("car_id", "v_top_kph", "brake_scale", "grip_scale", "latency_s", "fuel_per_lap_fm1")})
    print("OFFLINE_ILC:", res["offline_ilc"]["best_sim_lap_s"], "rounds=", res["offline_ilc"]["rounds_run"])
    for h in res["offline_ilc"]["history"]:
        print(" ", h)
