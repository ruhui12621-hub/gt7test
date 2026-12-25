"""Race strategy and P1 win-probability model for Le Mans 30-minute WTC 700."""

import math
import time
from dataclasses import dataclass
import numpy as np

# Empirical GT7 Fuel Map (FM1..FM6): (fuel_burn_multiplier, dry_lap_time_penalty_s)
FUEL_MAP_TABLE = {
    1: (1.00, 0.0),
    2: (0.92, 2.2),
    3: (0.85, 4.6),
    4: (0.78, 7.2),
    5: (0.71, 10.2),
    6: (0.63, 13.8),
}


def fastest_fm_for_stint(laps, fuel_per_lap_fm1, tank_pct=100.0, reserve_pct=5.0):
    """Return lowest (fastest) FM in 1..6 that finishes `laps` with >= reserve_pct, or None."""
    for fm in range(1, 7):
        mult, _ = FUEL_MAP_TABLE[fm]
        need = laps * fuel_per_lap_fm1 * mult + reserve_pct
        if need <= tank_pct + 1e-6:
            return fm, need
    return None, float("inf")


def plan_race_stints(
    fuel_per_lap_fm1,
    total_laps=7,
    lap_time_fm1_s=285.0,
    pit_loss_s=45.0,
    refuel_s_per_pct=0.18,
    reserve_pct=5.0,
    tank_pct=100.0,
):
    """Plan upfront optimal pit lap (e.g. Lap 3 vs Lap 4) and Fuel Map per stint from Lap 1.

    Evaluates 0-stop, all 1-stop splits (s1 + s2 = total_laps), and 2-stop fallbacks.
    Tie-breaks near-equal total times (< 2.0 s) in favor of FM1 in Stint 1 so the car
    runs full power through opening traffic and stays flexible if rain shortens the race.
    """
    candidates = []

    def _eval_split(split):
        stints = []
        total_time = 0.0
        for idx, n_laps in enumerate(split):
            fm, need = fastest_fm_for_stint(
                n_laps, fuel_per_lap_fm1, tank_pct=tank_pct, reserve_pct=reserve_pct
            )
            if fm is None:
                return None
            mult, pen = FUEL_MAP_TABLE[fm]
            stint_burn = n_laps * fuel_per_lap_fm1 * mult
            total_time += n_laps * (lap_time_fm1_s + pen)
            refuel_to = min(tank_pct, need) if idx > 0 else tank_pct
            if idx > 0:
                prev_rem = max(0.0, stints[-1]["end_fuel_pct"])
                refuel_delta = max(0.0, refuel_to - prev_rem)
                total_time += pit_loss_s + refuel_delta * refuel_s_per_pct
            start_fuel = tank_pct if idx == 0 else refuel_to
            stints.append(
                {
                    "laps": n_laps,
                    "fm": fm,
                    "fuel_per_lap_pct": round(fuel_per_lap_fm1 * mult, 2),
                    "refuel_to_pct": round(refuel_to, 1),
                    "end_fuel_pct": round(start_fuel - stint_burn, 1),
                }
            )
        # Prefer FM1 in Stint 1 when two plans are within 2.0s (better P20->P1 traffic pace + rain hedge),
        # and among equal-time FM1 plans prefer pitting later (better weather visibility + lighter final stint).
        score = total_time - (1.5 if stints[0]["fm"] == 1 else 0.0) - 0.05 * split[0]
        return {
            "score": score,
            "total_time_est_s": round(total_time, 1),
            "n_pits": len(split) - 1,
            "pit_lap": split[0] if len(split) > 1 else None,
            "pit_laps": [sum(split[: i + 1]) for i in range(len(split) - 1)],
            "stints": stints,
        }

    # 0-stop
    c0 = _eval_split((total_laps,))
    if c0 is not None:
        candidates.append(c0)
    # 1-stop (e.g. 3+4 vs 4+3)
    for s1 in range(1, total_laps):
        c1 = _eval_split((s1, total_laps - s1))
        if c1 is not None:
            candidates.append(c1)
    # 2-stop fallback (for thirsty cars if 1-stop is infeasible or slower)
    if total_laps >= 3:
        for s1 in range(1, total_laps - 1):
            for s2 in range(1, total_laps - s1):
                s3 = total_laps - s1 - s2
                c2 = _eval_split((s1, s2, s3))
                if c2 is not None:
                    candidates.append(c2)

    best = min(candidates, key=lambda c: c["score"])
    split_str = "+".join(f"{st['laps']}L(FM{st['fm']})" for st in best["stints"])
    best["summary"] = (
        f"{best['n_pits']}-stop pit@L{best['pit_lap']} [{split_str}] est={best['total_time_est_s']:.1f}s"
    )
    del best["score"]
    return best


def recommend_live_fm(
    fuel_pct,
    s_m,
    laps_left_after_current,
    fuel_per_lap_fm1,
    track_len_m=13525.0,
    reserve_pct=4.5,
):
    """Recommend live FM (1..6) and whether an emergency pit-in is required on this lap.

    `laps_left_after_current` is the number of FULL laps remaining in the current stint
    AFTER the lap currently being driven (0 means pitting or finishing at end of this lap).
    """
    frac_rem = max(0.0, 1.0 - float(s_m) / max(float(track_len_m), 1.0))
    stint_laps_rem = frac_rem + max(0, int(laps_left_after_current))
    for fm in range(1, 7):
        mult, _ = FUEL_MAP_TABLE[fm]
        need = stint_laps_rem * fuel_per_lap_fm1 * mult + reserve_pct
        if fuel_pct >= need:
            return fm, False
    # Even FM6 cannot cover the remaining stint -> must pit at end of current lap!
    return 6, True


def apply_fuel_map_mfd(
    press_fn,
    current_fm,
    target_fm,
    on_fuel_page=False,
    mfd_left_taps=1,
    sleep_fn=time.sleep,
):
    """Adjust GT7 MFD Fuel Map from current_fm to target_fm.

    In GT7, from MFD page 1:
      - RWD cars (6 MFD pages): 'left' x 1 opens Fuel Map (page 6).
      - AWD cars with torque-vectoring center diff (7 MFD pages, e.g. R34):
        'left' x 1 opens Torque Distribution (page 7), 'left' x 2 opens Fuel Map (page 6).
    On the Fuel Map page, 'up' moves FM1 -> FM6 (leaner), 'down' moves FM6 -> FM1 (richer).
    """
    current_fm = int(np.clip(current_fm, 1, 6))
    target_fm = int(np.clip(target_fm, 1, 6))
    if target_fm == current_fm:
        return current_fm, on_fuel_page
    if not on_fuel_page:
        for _ in range(max(1, int(mfd_left_taps))):
            press_fn("left")
            sleep_fn(0.15)
        on_fuel_page = True
    btn = "up" if target_fm > current_fm else "down"
    for _ in range(abs(target_fm - current_fm)):
        press_fn(btn)
        sleep_fn(0.14)
    return target_fm, on_fuel_page


@dataclass(frozen=True)
class RaceState:
    lap: int  # Completed laps (1..7)
    elapsed_s: float  # Total race clock in seconds
    gap_to_p1_s: float  # Positive means we are behind P1
    our_lap_mean: float
    our_lap_std: float
    ai_lap_mean: float
    ai_lap_std: float
    fuel_pct: float  # 0..100
    fuel_per_lap_pct: float
    wetness: float  # 0..1
    tire: str = "RH"
    ai_pits_done: int = 0
    ai_total_pits: int = 2
    our_pits_done: int = 0
    pit_loss_s: float = 45.0
    race_limit_s: float = 1800.0
    rain_expected_laps: float = 0.0  # Estimated future laps with wet >= 0.36


def fuel_advice(fuel_pct, fuel_per_lap_pct, laps_left, reserve_pct=4.0):
    """Return whether we must pit for fuel and minimal refuel target %."""
    need = fuel_per_lap_pct * laps_left + reserve_pct
    if fuel_pct >= need:
        return False, 0.0, max(1, 1)  # stay on FM1
    deficit = need - fuel_pct
    # Check if raising fuel map slightly saves a whole pit stop.
    need_lean = fuel_per_lap_pct * 0.80 * laps_left + reserve_pct
    if fuel_pct >= need_lean:
        return False, 0.0, 4
    return True, min(100.0, need), 1


def tire_advice(tire, wetness, laps_left, pit_loss_s=45.0, rain_expected_laps=0.0):
    """Cost-benefit tire decision between RH and IM only."""
    # Approximate wet pace delta per lap: IM beats RH by ~18-30 s in wet,
    # RH beats IM by ~4-6 s on dry (plus overheat wear).
    if tire == "RH":
        wet_laps = max(rain_expected_laps, 1.0 if wetness >= 0.36 else 0.0)
        gain_per_wet_lap = 25.0 if wetness >= 0.55 else 18.0
        if wetness >= 0.36 and wet_laps * gain_per_wet_lap > pit_loss_s + 5.0:
            return "IM", wet_laps * gain_per_wet_lap
        return "RH", 0.0
    else:
        if wetness <= 0.18 and rain_expected_laps < 0.5 and laps_left >= 2:
            # Dry laps gain ~6 s/lap + tire durability vs pit cost
            dry_gain = laps_left * 7.0
            if dry_gain > pit_loss_s + 5.0:
                return "RH", dry_gain
        return "IM", 0.0


def simulate_p1(state: RaceState, n=6000, seed=42):
    """Estimate P(finish P1) and expected finish gap via Monte Carlo."""
    rng = np.random.default_rng(seed)
    rem_s = max(0.0, state.race_limit_s - state.elapsed_s)
    laps_left = max(1, math.ceil(rem_s / max(state.our_lap_mean, 180.0)))
    need_fuel, refuel_to, fm = fuel_advice(
        state.fuel_pct, state.fuel_per_lap_pct, laps_left
    )
    rec_tire, tire_gain = tire_advice(
        state.tire, state.wetness, laps_left, state.pit_loss_s, state.rain_expected_laps
    )
    pit_now = need_fuel or (rec_tire != state.tire)
    our_pits_left = 1 if pit_now else 0
    ai_pits_left = max(0, state.ai_total_pits - state.ai_pits_done)
    # If pitting now only for fuel, check remaining laps cover
    our_total = np.full(n, state.elapsed_s, dtype=float)
    ai_total = np.full(n, state.elapsed_s - state.gap_to_p1_s, dtype=float)
    # Add remaining pit costs (with uncertainty)
    if our_pits_left:
        our_total += rng.normal(state.pit_loss_s, 4.0, n)
        if need_fuel:
            our_total += max(0.0, (refuel_to - state.fuel_pct) * 0.18)
    if ai_pits_left:
        for _ in range(ai_pits_left):
            ai_total += rng.normal(state.pit_loss_s + 4.0, 5.0, n)
    # Simulate lap-by-lap until crossing race_limit_s (whichever hits 30:00 finishes that lap)
    # Fixed number of laps to check: typical 6 or 7
    wins = 0
    gaps = np.empty(n, dtype=float)
    for k in range(n):
        t_us = our_total[k]
        l_us = state.lap
        t_ai = ai_total[k]
        l_ai = state.lap
        while t_us < state.race_limit_s:
            t_us += max(210.0, rng.normal(state.our_lap_mean, state.our_lap_std))
            l_us += 1
        while t_ai < state.race_limit_s:
            t_ai += max(210.0, rng.normal(state.ai_lap_mean, state.ai_lap_std))
            l_ai += 1
        # Rank by (laps completed desc, finish time asc)
        gap_s = (l_ai - l_us) * state.ai_lap_mean + (t_us - t_ai)
        gaps[k] = gap_s
        if l_us > l_ai or (l_us == l_ai and t_us < t_ai):
            wins += 1
    return {
        "p_win": wins / n,
        "expected_gap_s": float(np.median(gaps)),
        "gap_p10_s": float(np.percentile(gaps, 10)),
        "gap_p90_s": float(np.percentile(gaps, 90)),
        "laps_left_est": laps_left,
        "pit_now": pit_now,
        "rec_tire": rec_tire,
        "refuel_to_pct": round(refuel_to, 1),
        "fuel_map": fm,
        "tire_gain_est_s": round(tire_gain, 1),
        "ai_pits_left": ai_pits_left,
    }
