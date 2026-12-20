"""Offline screening of measured candidate paths in SI units. No HUD-line target."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Car:
    lateral: float
    drive: float
    brake: float
    vmax: float


def estimate(points, car, entry, exit_cap=None):
    """Open path including the following bend. Return seconds and node speeds.
    Caller supplies in-bounds XY paths with equal timing gates, sampled evenly.
    Separate longitudinal/lateral limits give optimistic estimates.
    """
    p = np.asarray(points, dtype=float)
    limits = [car.lateral, car.drive, car.brake, car.vmax, entry]
    if exit_cap is not None:
        limits.append(exit_cap)
    if not np.isfinite(limits).all() or min(limits) <= 0:
        raise ValueError("Positive finite speeds and accelerations required")
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
        raise ValueError("Expected finite n x 2 path")
    d = np.diff(p, axis=0)
    ds = np.linalg.norm(d, axis=1)
    chord = np.linalg.norm(p[2:] - p[:-2], axis=1)
    if min(ds) < 1e-6 or min(chord) < 1e-6:
        raise ValueError("Duplicate point or reversal")
    cross = d[:-1, 0]*d[1:, 1] - d[:-1, 1]*d[1:, 0]
    curvature = np.pad(2*abs(cross)/(ds[:-1]*ds[1:]*chord), 1, mode="edge")
    v2 = np.minimum(car.vmax**2, car.lateral/np.maximum(curvature, 1e-12))
    if exit_cap is not None:
        v2[-1] = min(v2[-1], exit_cap**2)
    for i in range(len(ds)-1, -1, -1):
        v2[i] = min(v2[i], v2[i+1] + 2*car.brake*ds[i])
    if entry**2 > v2[0] + 1e-7:
        raise ValueError("Entry too fast for available braking distance")
    v2[0] = entry**2
    for i, length in enumerate(ds):
        v2[i+1] = min(v2[i+1], v2[i] + 2*car.drive*length)
    v = np.sqrt(v2)
    return float(np.sum(2*ds/(v[:-1]+v[1:]))), v
