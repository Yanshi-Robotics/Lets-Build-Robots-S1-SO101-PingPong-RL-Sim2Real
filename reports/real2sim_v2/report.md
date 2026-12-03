# Real2Sim V2 Verification Report (`SO-101 + YINHE CN-2 CS`)

- **Assembled Scene**: `real2sim/assets/scene_cn2_direct_grasp.xml`
- **Calibration Datasets**: `cn2_real2sim_20261202` (3 episodes, 4,827 frames) + `cn2_real2sim_10ep_120s_20261203` (2 episodes, 3,579 frames), 30.00 Hz zero-drop, `P=32, D=32`.

## Verification Gates Summary

| Stage | Metric | Result | Target Gate | Status |
|---|---|---|---|---|
| **M1 · Paddle Asset** | Mass / CoM / 3 s Ball Rest Drift | `118.0 g` / `138.0 mm` / `0.0000 mm` | `< 0.1 g` / `< 0.5 mm` / `< 0.5 mm` | PASS |
| **M2 · 5 V SysID (Held-Out Ep0)** | Overall Joint Tracking RMSE | **`0.517°`** (vs. upstream `1.789°`) | `< 1.5°` | PASS |
| **M2 · 5 V Gravity Sag** | Mean Static Sag Error (4 plateaus) | **`0.445°`** | `< 0.8°` | PASS |
| **M3 · Wrist Silhouette Alignment** | Reference Red-Rubber IoU | **`0.8965`** | `≥ 0.88` | PASS |
| **M4 · Vision Detector** | Blade Recall / Empty-Glare FP | `100.0%` / `0.21%` | `> 95%` / `< 1.0%` | PASS |

## Artifacts
- 6-view CN-2 CS asset audit: `cn2_paddle_6view_audit.png`
- M2 Held-out SysID & 5 V sag plot: `m2_sysid_validation.png`
- M3 Wrist grasp alignment overlay: `m3_wrist_grasp_alignment.jpg`
- M4 Real-video white-ball & glare check: `m4_vision_validation.jpg`
- M5 Sim-vs-Real wrist & 3D scene comparison: `m5_sim_vs_real_wrist_comparison.jpg`
