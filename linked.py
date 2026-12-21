"""Speed envelope and smooth path search across consecutive turns, SI units."""

import itertools

import numpy as np


def envelope(ds, k, entry, grip, brake, drive, ceiling):
    """Per-node lateral limit, per-link braking and traction, friction circle."""
    if len(ds) + 1 != len(k) or np.any(ds <= 0) or min(entry, grip, brake, drive) <= 0:
        raise ValueError("Invalid path or vehicle")
    cap = np.minimum(ceiling**2, grip / np.maximum(abs(k), 1e-8))
    for i in range(len(ds) - 1, -1, -1):
        a = min(brake, np.sqrt(max(0, grip**2 - (cap[i + 1] * k[i + 1]) ** 2)))
        cap[i] = min(cap[i], cap[i + 1] + 2 * ds[i] * a)
    if cap[0] < entry**2 - 1e-6:
        raise ValueError("Entry too fast")
    cap[0] = entry**2
    for i, length in enumerate(ds):
        a = min(drive, np.sqrt(max(0, grip**2 - (cap[i] * k[i]) ** 2)))
        cap[i + 1] = min(cap[i + 1], cap[i] + 2 * length * a)
    v = np.sqrt(cap)
    return np.sum(2 * ds / (v[:-1] + v[1:])), v


def geometry(d, k, y):
    scale = 1 - k * y
    if np.any(scale <= 0):
        raise ValueError("Offset exceeds radius")
    a = np.arctan2(np.gradient(y, d), scale)
    stretch = np.hypot(scale, np.gradient(y, d))
    return np.diff(d) * (stretch[:-1] + stretch[1:]) / 2, (
        k + np.gradient(a, d)
    ) / stretch


def search_link(d, k, entry, ceiling, left, right, join):
    # Smooth lateral changes around initial braking, apex, and release.
    r = d - join
    basis = np.array(
        [
            np.maximum(0, 1 - ((r - c) / width) ** 2) ** 3
            for c, width in [(-5, 72), (59, 68), (122, 54)]
        ]
    )
    options = []
    for weights in itertools.product(
        [-1, -0.5, 0, 0.5, 1], [-1.5, -1, -0.5, 0, 0.5, 1], [0, 0.5, 1, 1.5]
    ):
        y = np.array(weights) @ basis
        if np.any(y < left) or np.any(y > right):
            continue
        ds, curve = geometry(d, k, y)
        try:
            tests = [
                envelope(ds, curve, entry, g, b, a, ceiling)
                for g, b, a in [(16, 12, 1.6), (17, 14, 2), (18, 16, 2.4)]
            ]
        except ValueError:
            continue
        options.append((np.mean([x[0] for x in tests]), weights, y, tests))
    return sorted(options, key=lambda x: x[0])
