"""Race strategy and P1 win-probability model for Le Mans 30-minute WTC 700."""

import math
from dataclasses import dataclass
import numpy as np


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
