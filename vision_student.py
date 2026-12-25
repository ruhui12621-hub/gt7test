"""Pure-vision ego-frame trajectory student CNN + ONNX DirectML inference.

Trained solely from UDP-labeled road-only crops (no HUD, no minimap, no track42).
Predicts 6 ego-frame lateral waypoints at [5, 12, 22, 35, 55, 80] m and converts
them into smooth Pure-Pursuit steering commands.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from teacher_dataset import IMG_H, IMG_W, LOOKAHEAD_M, build_dataset, crop_road


class RoadWaypointNet(nn.Module):
    """Compact spatial-preserving CNN (~250K params) for 60 fps road geometry."""

    def __init__(self, n_out=len(LOOKAHEAD_M)):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 48, 3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 96, 3, stride=2, padding=1),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
            nn.Conv2d(96, 128, 3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 6)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 2 * 6, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(128, n_out),
        )

    def forward(self, x):
        return self.head(self.conv(x))


def _augment_batch(x, y):
    """Symmetry flip + lighting/rain jitter for weather & lighting generalization."""
    # Random horizontal flip (negates lateral offsets)
    flip = torch.rand(x.size(0), device=x.device) < 0.5
    if flip.any():
        x = x.clone()
        y = y.clone()
        x[flip] = torch.flip(x[flip], dims=[3])
        y[flip] = -y[flip]
    # Brightness & contrast jitter (sun / overcast / dark rain)
    scale = 0.65 + 0.70 * torch.rand((x.size(0), 1, 1, 1), device=x.device)
    bias = -0.10 + 0.20 * torch.rand((x.size(0), 1, 1, 1), device=x.device)
    noise = 0.025 * torch.randn_like(x)
    x = torch.clamp(x * scale + bias + noise, 0.0, 1.0)
    return x, y


def train_student(run_dirs, out_onnx, epochs=35, batch_size=64, lr=1.5e-3):
    imgs, tgts, _ = build_dataset(run_dirs)
    if len(imgs) < 50:
        raise RuntimeError(f"Not enough valid UDP frames: {len(imgs)}")
    # Contiguous 85/15 train/val split (avoid leaking adjacent 0.2s frames!)
    split = int(len(imgs) * 0.85)
    x_tr = torch.from_numpy(imgs[:split]).permute(0, 3, 1, 2).float() / 255.0
    y_tr = torch.from_numpy(tgts[:split]).float()
    x_va = torch.from_numpy(imgs[split:]).permute(0, 3, 1, 2).float() / 255.0
    y_va = torch.from_numpy(tgts[split:]).float()

    model = RoadWaypointNet()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    weights = torch.tensor([1.5, 1.5, 1.2, 1.0, 0.8, 0.6], dtype=torch.float32)
    crit = nn.SmoothL1Loss(reduction="none", beta=0.5)
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True)

    best_mae = float("inf")
    best_state = None
    t0 = time.monotonic()
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = _augment_batch(xb, yb)
            pred = model(xb)
            loss = (crit(pred, yb) * weights).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            va_pred = model(x_va)
            mae_per_d = (va_pred - y_va).abs().mean(dim=0)
            mae_near = float(mae_per_d[:3].mean())
            if mae_near < best_mae:
                best_mae = mae_near
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep in (1, 10, 20, epochs):
            print(
                f"ep={ep:2d}/{epochs} val_MAE_near={mae_near:.3f}m "
                f"per_d={[round(float(m), 2) for m in mae_per_d]}",
                flush=True,
            )

    model.load_state_dict(best_state)
    model.eval()
    out_onnx = Path(out_onnx)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out_onnx.with_suffix(".pt"))
    dummy = torch.zeros(1, 3, IMG_H, IMG_W, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(out_onnx),
        input_names=["road_rgb"],
        output_names=["lat_waypoints_m"],
        opset_version=17,
        dynamo=False,
    )
    print(
        f"DONE train={len(x_tr)} val={len(x_va)} best_near_MAE={best_mae:.3f}m "
        f"elapsed={time.monotonic()-t0:.1f}s saved={out_onnx}"
    )
    return best_mae


def waypoints_to_steer(lat_m, v_kph, steer_gain=58000.0):
    """Monotonic Pure-Pursuit heading steering from predicted ego lateral waypoints."""
    # Speed-adaptive lookahead: tighter at low speed (pit/hairpin), longer at 250 kph.
    look_d = float(np.clip(8.0 + 0.11 * max(v_kph, 20.0), 10.0, 38.0))
    lat = float(np.interp(look_d, LOOKAHEAD_M, lat_m))
    angle = float(np.arctan2(lat, look_d))
    return int(np.clip(angle * steer_gain, -31500, 31500))


class VisionStudentDriver:
    """Real-time ONNX (DirectML GPU or CPU) pure-vision waypoint predictor."""

    def __init__(self, onnx_path):
        import onnxruntime as ort

        avail = ort.get_available_providers()
        provs = (
            ["DmlExecutionProvider", "CPUExecutionProvider"]
            if "DmlExecutionProvider" in avail
            else ["CPUExecutionProvider"]
        )
        self.sess = ort.InferenceSession(str(onnx_path), providers=provs)
        self.provider = self.sess.get_providers()[0]

    def predict_waypoints(self, frame_bgr):
        rgb = crop_road(frame_bgr)
        x = (rgb.transpose(2, 0, 1)[None, ...].astype(np.float32)) / 255.0
        return self.sess.run(None, {"road_rgb": x})[0][0]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("vision_student.onnx"))
    p.add_argument("--epochs", type=int, default=35)
    args = p.parse_args()
    train_student(args.runs, args.out, epochs=args.epochs)
    # Benchmark DirectML inference speed!
    drv = VisionStudentDriver(args.out)
    dummy = np.zeros((540, 960, 3), dtype=np.uint8)
    drv.predict_waypoints(dummy)
    t0 = time.monotonic()
    for _ in range(50):
        drv.predict_waypoints(dummy)
    ms = (time.monotonic() - t0) * 1000.0 / 50.0
    print(f"ONNX inference provider={drv.provider} avg={ms:.2f} ms/frame ({1000.0/ms:.0f} fps)")
