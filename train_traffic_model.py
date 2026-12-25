"""Train TrafficNet (any-color AI car detector) from real PS5 GT7 race sessions.

Auto-labels positives from high-precision red-car/taillight detections + verified black sideways
NSX frames (AUDIT_L3 254..258), applies full HSV hue-rotation + desaturation + horizontal-flip
augmentation so the network generalizes to ALL car colors (black, white, blue, silver, red),
and mines hard negatives from solo/empty-road sessions + sky-through-trees frames (WIN2_L2).
"""

import glob
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from traffic import paired_lamps
from traffic_model import TrafficNet, preprocess_frame


def observe_red_only(frame):
    """High-precision red car / taillight detector used strictly for clean auto-labeling."""
    b, g, r = cv2.split(frame[230:360, 150:820])
    mask = (cv2.subtract(r, g) > 42) & (cv2.subtract(r, b) > 40)
    road = mask[40:, 50:610]
    raw = int(road.sum())
    blobs = cv2.dilate(mask.astype(np.uint8), np.ones((5, 9), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(blobs)
    cars = []
    for label, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if (
            y <= 33
            and y + h >= 64
            and w >= 78
            and h >= 34
            and 1.05 * h <= w <= 4.2 * h
            and area > 0.28 * w * h
        ):
            cars.append((label, x + w / 2 - 330, w))
    if not cars and raw < 1200:
        c = paired_lamps(mask)
        return (c.x, c.width) if c is not None else None
    if len(cars) != 1:
        return None
    label, cx, w = cars[0]
    outside = road & (labels[40:, 50:610] != label)
    if outside.sum() > 1200 or road.sum(axis=1).max() > 340:
        return None
    return (cx, w)


def augment_color(arr_chw, rng):
    """Hue/saturation/brightness augmentation so red-car labels generalize to black/white/blue cars."""
    img = (np.transpose(arr_chw, (1, 2, 0)) * 255.0).astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    mode = rng.random()
    if mode < 0.35:
        # Random hue shift (turns red into blue/green/yellow/cyan)
        hsv[:, :, 0] = (hsv[:, :, 0] + rng.uniform(25, 155)) % 180.0
    elif mode < 0.70:
        # Desaturate + darken/brighten (turns red into black/silver/white cars!)
        hsv[:, :, 1] *= rng.uniform(0.05, 0.35)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * rng.uniform(0.55, 1.15), 0, 255)
    else:
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * rng.uniform(0.75, 1.25), 0, 255)
    rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) * (1.0 / 255.0)
    return np.transpose(rgb, (2, 0, 1))


def build_dataset(work_dir):
    work = Path(work_dir)
    pos_samples = []  # (arr_chw, cx_norm, w_norm)
    neg_samples = []  # arr_chw

    # 1. Harvest high-precision positives from multi-car race sessions
    race_dirs = ["AUDIT_L1", "AUDIT_L2", "AUDIT_L3", "WIN_L1", "WIN_L2", "WIN2_L1", "WIN2_L2"]
    for d in race_dirs:
        p = work / d
        if not p.exists():
            continue
        files = sorted(glob.glob(str(p / "[0-9]*.jpg")))
        for fn in files[::2]:
            im = cv2.imread(fn)
            if im is None or im.shape != (540, 960, 3):
                continue
            res = observe_red_only(im)
            if res is not None:
                cx, w = res
                if abs(cx) <= 280 and 80 <= w <= 310:
                    pos_samples.append((preprocess_frame(im), cx / 320.0, w / 320.0))

    # 2. Add verified black sideways NSX frames (AUDIT_L3 254..258) as explicit positives
    v_gallo = [
        ("AUDIT_L3/254.jpg", -12.0, 116),
        ("AUDIT_L3/255.jpg", -8.0, 138),
        ("AUDIT_L3/256.jpg", -10.0, 163),
        ("AUDIT_L3/257.jpg", -9.5, 200),
        ("AUDIT_L3/258.jpg", -18.5, 260),
    ]
    for rel, cx, w in v_gallo:
        fp = work / rel
        if fp.exists():
            im = cv2.imread(str(fp))
            if im is not None:
                arr = preprocess_frame(im)
                for _ in range(6):  # Upweight sideways black crash car
                    pos_samples.append((arr, cx / 320.0, w / 320.0))

    # 3. Harvest clean + hard negatives (solo flying laps + known empty sky-through-trees frames)
    neg_dirs = ["S83_flying_lap2", "S82_nodouble_v1", "S81_curb_safe_lap2"]
    for d in neg_dirs:
        p = work / d
        if not p.exists():
            continue
        files = sorted(glob.glob(str(p / "[0-9]*.jpg")))
        for fn in files[::4]:
            im = cv2.imread(fn)
            if im is None or im.shape != (540, 960, 3):
                continue
            if observe_red_only(im) is None:
                neg_samples.append(preprocess_frame(im))

    # Add known empty-road sky-through-trees hard negatives from WIN2_L2 (frames 665..820)
    p_l2 = work / "WIN2_L2"
    if p_l2.exists():
        for i in range(665, 830, 3):
            fp = p_l2 / f"{i:03d}.jpg"
            if fp.exists():
                im = cv2.imread(str(fp))
                if im is not None and observe_red_only(im) is None:
                    neg_samples.append(preprocess_frame(im))

    print(f"Dataset built: {len(pos_samples)} raw positives, {len(neg_samples)} negatives", flush=True)
    return pos_samples, neg_samples


def train(work_dir, out_weights, epochs=16, batch_size=64, lr=2.5e-3):
    t0 = time.monotonic()
    rng = random.Random(42)
    torch.manual_seed(42)
    pos_raw, neg_raw = build_dataset(work_dir)
    if len(pos_raw) < 20 or len(neg_raw) < 50:
        raise RuntimeError(f"Insufficient training data: pos={len(pos_raw)} neg={len(neg_raw)}")

    # Expand positives with hue/desaturation + horizontal flip to balance negatives
    X_list, Y_cls, Y_box = [], [], []
    for arr, cx, w in pos_raw:
        X_list.append(arr)
        Y_cls.append(1.0)
        Y_box.append([cx, w])
        # Horizontal flip
        X_list.append(arr[:, :, ::-1].copy())
        Y_cls.append(1.0)
        Y_box.append([-cx, w])
        # Color-augmented copies (black/white/blue/silver)
        for _ in range(2):
            aug = augment_color(arr, rng)
            if rng.random() < 0.5:
                X_list.append(aug[:, :, ::-1].copy())
                Y_box.append([-cx, w])
            else:
                X_list.append(aug)
                Y_box.append([cx, w])
            Y_cls.append(1.0)

    for arr in neg_raw:
        X_list.append(arr)
        Y_cls.append(0.0)
        Y_box.append([0.0, 0.0])
        if rng.random() < 0.5:
            X_list.append(arr[:, :, ::-1].copy())
            Y_cls.append(0.0)
            Y_box.append([0.0, 0.0])

    X = torch.from_numpy(np.stack(X_list).astype(np.float32))
    yc = torch.tensor(Y_cls, dtype=torch.float32)
    yb = torch.tensor(Y_box, dtype=torch.float32)

    n = len(X)
    perm = torch.randperm(n)
    n_val = max(100, int(0.12 * n))
    tr_idx, va_idx = perm[n_val:], perm[:n_val]

    model = TrafficNet()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bce = nn.BCEWithLogitsLoss()
    reg = nn.SmoothL1Loss(reduction="none")

    for ep in range(1, epochs + 1):
        model.train()
        order = tr_idx[torch.randperm(len(tr_idx))]
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            out = model(X[idx])
            loss_c = bce(out[:, 0], yc[idx])
            pos_m = yc[idx] > 0.5
            loss_b = reg(out[pos_m, 1:], yb[idx][pos_m]).mean() if pos_m.any() else 0.0
            loss = loss_c + 2.5 * loss_b
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        vout = model(X[va_idx])
        vp = torch.sigmoid(vout[:, 0])
        vpred = (vp >= 0.72).float()
        tp = ((vpred == 1) & (yc[va_idx] == 1)).sum().item()
        fp = ((vpred == 1) & (yc[va_idx] == 0)).sum().item()
        fn = ((vpred == 0) & (yc[va_idx] == 1)).sum().item()
        tn = ((vpred == 0) & (yc[va_idx] == 0)).sum().item()
        pos_m = yc[va_idx] > 0.5
        cx_mae = (vout[pos_m, 1] - yb[va_idx][pos_m, 0]).abs().mean().item() * 320.0 if pos_m.any() else 0.0
        w_mae = (vout[pos_m, 2] - yb[va_idx][pos_m, 1]).abs().mean().item() * 320.0 if pos_m.any() else 0.0

    torch.save(model.state_dict(), str(out_weights))
    dt = time.monotonic() - t0
    print(
        f"Trained TrafficNet in {dt:.1f}s -> {out_weights} | "
        f"val TP={tp} FP={fp} FN={fn} TN={tn} | cx_MAE={cx_mae:.1f}px w_MAE={w_mae:.1f}px",
        flush=True,
    )


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    train(base.parent, base / "traffic_net.pt")
