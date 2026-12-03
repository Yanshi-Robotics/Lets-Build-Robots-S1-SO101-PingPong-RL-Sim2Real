"""Dual-track overhead red-rubber white-ball position mapper for V2 direct-grasp balancing.

Both tracks consume red-rubber-normalized features from `real2sim/vision_white_ball.py`, making them
inherently resilient to centimeter-scale re-grasp shifts and lighting variation:
  - Track A (`Poly2Mapper`): 14-parameter Ridge degree-2 polynomial mapping
      (u_norm, v_norm, r_ratio) -> [u_blade/R, w_blade/R]. Transparent, zero overfitting.
  - Track B (`EstimatorV2` + `EstV2Runner`): 3-frame normalized residual MLP (15 -> 192 -> 192 -> 4)
      mapping last 3 frames of (u_norm, v_norm, r_ratio, aspect_ry_rx, visible) -> [u/R, w/R, vu/0.5, vw/0.5].

Both share the exact same feature extraction (`extract_vis_feature`) in sim and on the real SO-101 arm.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "real2sim") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "real2sim"))

from vision_white_ball import DetectionResult, detect_white_ball_on_blade
from rl_v2.env_cn2 import BLADE_RADIUS_M, CN2DirectGraspEnv
from rl_v2.ppo_v2 import controller_action_v2, load_controller_v2


def extract_vis_feature(det: DetectionResult) -> np.ndarray:
    """Extract 5-D red-rubber-normalized ball feature: [u_norm, v_norm, r_ratio, ry_over_rx, visible]."""
    if not det.blade_found or not det.ball_found:
        return np.zeros(5, dtype=np.float32)
    rx = max(1.0, float(det.blade_axes_px[0]))
    ry = max(1.0, float(det.blade_axes_px[1]))
    return np.array(
        [
            float(det.ball_norm_uv[0]),
            float(det.ball_norm_uv[1]),
            float(det.ball_radius_px) / rx,
            ry / rx,
            1.0,
        ],
        dtype=np.float32,
    )


def _poly2_design(feat5: np.ndarray) -> np.ndarray:
    """Design matrix [1, u, v, r, u*v, u^2, v^2] from shape (..., 5) features."""
    u = feat5[..., 0]
    v = feat5[..., 1]
    r = feat5[..., 2]
    return np.stack([np.ones_like(u), u, v, r, u * v, u * u, v * v], axis=-1)


class Poly2Mapper:
    """Track A: 14-parameter Ridge degree-2 polynomial mapper (interpretable geometric baseline)."""

    def __init__(self, coef_u: np.ndarray, coef_w: np.ndarray):
        self.coef_u = np.asarray(coef_u, dtype=np.float64)
        self.coef_w = np.asarray(coef_w, dtype=np.float64)

    @classmethod
    def fit(cls, x_feat5: np.ndarray, y_uw_norm: np.ndarray, ridge: float = 1e-3) -> "Poly2Mapper":
        phi = _poly2_design(x_feat5.astype(np.float64))
        reg = ridge * np.eye(phi.shape[1], dtype=np.float64)
        reg[0, 0] = 0.0
        A = phi.T @ phi + reg
        cu = np.linalg.solve(A, phi.T @ y_uw_norm[:, 0].astype(np.float64))
        cw = np.linalg.solve(A, phi.T @ y_uw_norm[:, 1].astype(np.float64))
        return cls(cu, cw)

    def predict_one(self, feat5: np.ndarray) -> tuple[np.ndarray, bool]:
        if feat5[4] <= 0.5:
            return np.zeros(2, dtype=np.float64), False
        phi = _poly2_design(feat5.astype(np.float64))
        return np.array([float(phi @ self.coef_u), float(phi @ self.coef_w)], dtype=np.float64), True

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"type": "poly2", "coef_u": self.coef_u.tolist(), "coef_w": self.coef_w.tolist()}, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "Poly2Mapper":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(np.asarray(d["coef_u"]), np.asarray(d["coef_w"]))


class EstimatorV2(nn.Module):
    """Track B: 3-frame red-rubber-normalized MLP (15 -> 192 -> 192 -> 4)."""

    def __init__(self, in_dim: int = 15, hidden: int = 192):
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EstV2Runner:
    """Stateful 3-frame runner for Track B EstimatorV2 (identical in sim eval and on hardware)."""

    def __init__(self, model: EstimatorV2):
        self.model = model.eval()
        self.buf: deque[np.ndarray] | None = None
        self.last_pos = np.zeros(2, dtype=np.float64)

    def reset(self) -> None:
        self.buf = None
        self.last_pos = np.zeros(2, dtype=np.float64)

    @torch.no_grad()
    def update(self, feat5: np.ndarray) -> tuple[np.ndarray, bool]:
        if self.buf is None:
            self.buf = deque([feat5.copy()] * 3, maxlen=3)
        else:
            self.buf.append(feat5.copy())
        if feat5[4] <= 0.5:
            return self.last_pos.copy(), False
        x = np.concatenate(list(self.buf)).astype(np.float32)
        out = self.model(torch.from_numpy(x)[None])[0].numpy()
        self.last_pos = out[:2].astype(np.float64)
        return self.last_pos.copy(), True


def load_estimator_v2(path: str | Path) -> EstimatorV2:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = EstimatorV2(**ck.get("arch", {}))
    m.load_state_dict(ck["model"])
    return m.eval()


def _collect_worker(args_tuple) -> dict:
    wid, out_dir, n_frames, ctrl_path, seed, image_hw, noise_max = args_tuple
    torch.set_num_threads(1)
    ctrl = load_controller_v2(ctrl_path) if ctrl_path else None
    env = CN2DirectGraspEnv(
        obs_mode="image",
        image_hw=image_hw,
        domain_rand=True,
        dr_scale=1.0,
        ball_noise=0.0,
        light_model=False,
        ball_start_radius=0.052,
        ball_start_speed=0.22,
        seed=seed,
    )
    rng = np.random.default_rng(seed + 777)
    X3 = np.zeros((n_frames, 15), dtype=np.float32)
    X1 = np.zeros((n_frames, 5), dtype=np.float32)
    Y = np.zeros((n_frames, 4), dtype=np.float32)
    EP = np.zeros((n_frames,), dtype=np.int64)
    n, ep = 0, wid * 1_000_000
    det_hits = 0
    t_w0 = time.time()
    next_log = max(1000, n_frames // 10)
    try:
        while n < n_frames:
            obs, _ = env.reset(seed=int(rng.integers(1 << 30)))
            buf: deque[np.ndarray] | None = None
            sigma = float(rng.uniform(0.05, noise_max))
            nudges = {int(t): float(rng.uniform(0, 2 * np.pi)) for t in rng.integers(20, 260, int(rng.integers(0, 3)))}
            for t in range(env.max_steps):
                rgb = obs["image"]
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                det = detect_white_ball_on_blade(bgr)
                f5 = extract_vis_feature(det)
                if f5[4] > 0.5:
                    det_hits += 1
                if buf is None:
                    buf = deque([f5.copy()] * 3, maxlen=3)
                else:
                    buf.append(f5.copy())
                tobs = env.controller_obs()
                X3[n] = np.concatenate(list(buf))
                X1[n] = f5
                Y[n] = tobs[:4]
                EP[n] = ep
                n += 1
                if n >= next_log:
                    dt_w = max(1e-3, time.time() - t_w0)
                    print(f"[COLLECT w{wid}] {n}/{n_frames} ({100.0*n/n_frames:.0f}%) | {n/dt_w:.0f} fps | det={100.0*det_hits/n:.1f}%", flush=True)
                    next_log += max(1000, n_frames // 10)
                if n >= n_frames:
                    break
                if ctrl is not None:
                    a = np.clip(controller_action_v2(ctrl, tobs) + rng.normal(0.0, sigma, 5), -1.0, 1.0)
                else:
                    a = rng.uniform(-0.35, 0.35, 5)
                if t in nudges:
                    env.d.qvel[env.ball_vadr : env.ball_vadr + 2] += 0.18 * np.array([np.cos(nudges[t]), np.sin(nudges[t])])
                obs, _, te, tr, _ = env.step(a)
                if te or tr:
                    break
            ep += 1
    finally:
        env.close()

    out_path = Path(out_dir) / f"shard_{wid:02d}.npz"
    np.savez_compressed(out_path, x3=X3[:n], x1=X1[:n], y=Y[:n], ep=EP[:n])
    return {"wid": wid, "frames": n, "detected": det_hits, "episodes": ep - wid * 1_000_000}


def train_both_tracks(
    data_dir: Path,
    out_dir: Path,
    epochs: int = 35,
    batch_size: int = 1024,
    lr: float = 1e-3,
    seed: int = 0,
) -> dict:
    parts = [np.load(f) for f in sorted(data_dir.glob("shard_*.npz"))]
    assert parts, f"No shards found in {data_dir}"
    x3 = np.concatenate([p["x3"] for p in parts], axis=0)
    x1 = np.concatenate([p["x1"] for p in parts], axis=0)
    y = np.concatenate([p["y"] for p in parts], axis=0)
    ep = np.concatenate([p["ep"] for p in parts], axis=0)

    vis = x1[:, 4] > 0.5
    val_mask = ((ep % 10) == 0) & vis  # 10% held-out episodes
    tr_mask = (~((ep % 10) == 0)) & vis
    print(f"[DATA] total={len(x1)} | visible={int(vis.sum())} ({vis.mean()*100:.1f}%) | train={int(tr_mask.sum())} | val={int(val_mask.sum())}", flush=True)

    # Track A: Poly2Mapper
    poly2 = Poly2Mapper.fit(x1[tr_mask], y[tr_mask, :2])
    phi_va = _poly2_design(x1[val_mask].astype(np.float64))
    pred_u = phi_va @ poly2.coef_u
    pred_w = phi_va @ poly2.coef_w
    poly_err_u_mm = float(np.mean(np.abs(pred_u - y[val_mask, 0])) * BLADE_RADIUS_M * 1000.0)
    poly_err_w_mm = float(np.mean(np.abs(pred_w - y[val_mask, 1])) * BLADE_RADIUS_M * 1000.0)
    out_dir.mkdir(parents=True, exist_ok=True)
    poly2.save(out_dir / "poly2_mapper.json")
    print(f"[Track A · Poly2Mapper] Held-out MAE: u(lat)={poly_err_u_mm:.2f} mm, w(depth)={poly_err_w_mm:.2f} mm", flush=True)

    # Track B: EstimatorV2 MLP
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    x3_t = torch.from_numpy(x3).to(dev)
    y_t = torch.from_numpy(y).to(dev)
    tr_idx = torch.from_numpy(np.flatnonzero(tr_mask)).to(dev)
    va_idx = torch.from_numpy(np.flatnonzero(val_mask)).to(dev)

    model = EstimatorV2(in_dim=15, hidden=192).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    w_loss = torch.tensor([1.0, 1.0, 0.25, 0.25], device=dev)
    g = torch.Generator(device=dev)
    g.manual_seed(seed)

    for ep_i in range(epochs):
        for pg in opt.param_groups:
            pg["lr"] = lr * max(0.05, 1.0 - ep_i / max(1, epochs))
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx), generator=g, device=dev)]
        for i in range(0, len(perm) - batch_size + 1, batch_size):
            j = perm[i : i + batch_size]
            xb = x3_t[j].reshape(-1, 3, 5).clone()
            # Mild scale + jitter + 3% random frame drop augmentation
            vis_b = xb[:, :, 4:5]
            xb[:, :, :2] += (0.015 * torch.randn(len(j), 1, 2, generator=g, device=dev) + 0.004 * torch.randn(len(j), 3, 2, generator=g, device=dev)) * vis_b
            xb[:, :, 2:3] *= 0.90 + 0.20 * torch.rand(len(j), 1, 1, generator=g, device=dev)
            drop = (torch.rand(len(j), 3, 1, generator=g, device=dev) > 0.03).float()
            drop[:, 2:3, :] = 1.0  # keep newest frame visible during loss eval
            xb = (xb * drop).reshape(len(j), 15)
            loss = (((model(xb) - y_t[j]) ** 2) * w_loss).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pv = model(x3_t[va_idx]).cpu().numpy()
        tv = y[val_mask]
    mlp_err_u_mm = float(np.mean(np.abs(pv[:, 0] - tv[:, 0])) * BLADE_RADIUS_M * 1000.0)
    mlp_err_w_mm = float(np.mean(np.abs(pv[:, 1] - tv[:, 1])) * BLADE_RADIUS_M * 1000.0)
    torch.save(
        {"model": model.cpu().state_dict(), "arch": {"in_dim": 15, "hidden": 192}},
        out_dir / "estimator_v2.pt",
    )
    print(f"[Track B · EstimatorV2] Held-out MAE: u(lat)={mlp_err_u_mm:.2f} mm, w(depth)={mlp_err_w_mm:.2f} mm", flush=True)

    summary = {
        "total_frames": int(len(x1)),
        "visible_pct": round(float(vis.mean() * 100.0), 2),
        "poly2_val_mae_u_mm": round(poly_err_u_mm, 3),
        "poly2_val_mae_w_mm": round(poly_err_w_mm, 3),
        "mlp_val_mae_u_mm": round(mlp_err_u_mm, 3),
        "mlp_val_mae_w_mm": round(mlp_err_w_mm, 3),
    }
    (out_dir / "vision_mapper_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Collect wrist-camera frames under Grasp DR and train Poly2 + EstimatorV2.")
    p.add_argument("--controller", type=Path, default=None, help="Trained PPO V2 checkpoint to drive collection")
    p.add_argument("--data-dir", type=Path, default=REPO_ROOT / "rl_v2/outputs/vision_data")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "rl_v2/outputs/vision_models")
    p.add_argument("--frames", type=int, default=200_000)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--image-h", type=int, default=240)
    p.add_argument("--image-w", type=int, default=320)
    p.add_argument("--noise-max", type=float, default=0.30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-collect", action="store_true")
    a = p.parse_args()

    if not a.skip_collect:
        a.data_dir.mkdir(parents=True, exist_ok=True)
        per = -(-a.frames // a.workers)
        t0 = time.time()
        jobs = [
            (w, str(a.data_dir), per, str(a.controller) if a.controller else None, a.seed + 1000 * w, (a.image_h, a.image_w), a.noise_max)
            for w in range(a.workers)
        ]
        with mp.get_context("spawn").Pool(a.workers) as pool:
            stats = pool.map(_collect_worker, jobs)
        print(f"[COLLECT] Done {sum(s['frames'] for s in stats)} frames in {(time.time()-t0)/60:.1f} min: {stats}", flush=True)

    train_both_tracks(a.data_dir, a.out_dir, epochs=a.epochs, seed=a.seed)


if __name__ == "__main__":
    main()
