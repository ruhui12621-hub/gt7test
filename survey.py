import itertools

import cv2
import numpy as np


def flow(a, b):
    a, b = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (a, b)]
    mask = np.zeros_like(a)
    mask[151:240, 191:780] = 255
    mask[70:151, 192:410] = 255
    mask[70:151, 550:755] = 255
    mask[a < 115] = 0
    p = cv2.goodFeaturesToTrack(a, 250, 0.0001, 7, mask=mask)
    if p is None:
        return []
    q, ok, err = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(25, 25))
    p = p.reshape(-1, 2)
    q = q.reshape(-1, 2)
    keep = (err.ravel() < 6) & (ok.ravel() == 1)
    return np.column_stack([p[keep], q[keep]])


def yaw(a, b, F=625):
    z = flow(a, b)
    if len(z) < 4:
        return np.nan
    dx = np.arctan((z[:, 0] - 480) / F) - np.arctan((z[:, 2] - 480) / F)
    return np.median(dx)


def edges(a):
    gray = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    for h in (315, 345):
        v = np.where((gray[h] > 157) & (a[h, :, 0] > 140))[0]
        yield [
            int(g.mean())
            for g in np.split(v, np.where(np.diff(v) > 1)[0] + 1)
            if len(g) >= 3
        ]


def reconstruct(samples, frames):
    # samples from check_pace.extract, already cropped to the desired section
    t, speed, s, g, _b, m, f = np.array(samples, float).T
    ok = np.isfinite(speed)
    if len(t) < 6 or len(frames) != len(t) or not ok.any() or np.any(np.diff(t) <= 0):
        raise ValueError("Need matching frames and increasing timestamps")
    v = np.interp(t, t[ok], speed[ok]) / 3.6
    turns = np.array([yaw(a, b) for a, b in itertools.pairwise(frames)])
    valid = np.isfinite(turns)
    if valid.mean() < 0.8:
        raise ValueError("Insufficient sky features")
    y = np.interp(t, t[:-1][valid], turns[valid])
    w = np.convolve(y, [1, 2, 2, 1], mode="same") / np.convolve(
        np.r_[np.diff(t), 0.2], [1, 2, 2, 1], mode="same"
    )
    d = np.cumsum(np.r_[0, np.diff(t) * (v[1:] + v[:-1]) * 0.5])
    return np.array([t, d, v, s / 10000, g, m, f, w, v * w, np.gradient(v, t)])
