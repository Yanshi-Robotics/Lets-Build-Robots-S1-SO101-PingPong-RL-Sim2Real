# `posture/` · SO-101 水平持拍姿态与 200 g 力矩包络研究

本目录为 EP61「仿真、击球姿态与乒乓球拍」提供完全独立、一键可复跑的 MuJoCo `3.17.0` 运动学、逆动力学与 5V/7.4V/12V 前向仿真验证工程（含 `sim/r2_compare.py` 对比 R2 46.9 g 实心拍 vs 90 g vs 200 g；原 R1 参考工程已归档至 `../temp/2026-11-22-SO101-PING-PONG-r1-reference/`）。

## 快速复跑

```bash
# 首次建立独立纯 CPU 环境（Python 3.12 + MuJoCo 3.17.0）
cd posture
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt

# 一条命令完整复跑：静态扫描 -> 姿态优化 -> 晃动包络 -> 5V前向验证 -> 4张图
./run.sh
```

`run.sh` 显式设置 `CUDA_VISIBLE_DEVICES=""` 与单线程数值库，纯 CPU 运行（约 30–60 秒），不占用 GPU 队列、不触碰真机。

## 目录说明

| 路径 | 用途 |
|---|---|
| `requirements.txt`、`run.sh` | 锁定 `mujoco==3.17.0` 依赖与一键复跑入口 |
| `research/methodology.md`、`source-audit.md` | 6 个核心问题研究方法与 14 份一手来源审计 |
| `sim/model.py` | 从 `../balance/assets/so101/so101_new_calib_paddle.xml` 派生 5V/4.7V/7.4V/12V × 90/150/200g XML 变体并记 SHA-256 |
| `sim/ik.py` | 5 约束 / 5 关节水平与倾角拍面多初值阻尼最小二乘 IK（`r` 原点为 `shoulder_pan` 轴 `x=0.03884 m`） |
| `sim/torque.py` | 静态重力矩（`qfrc_bias`）与含阻尼/干摩擦的动态逆动力学（`mj_inverse`） |
| `sim/scan.py` | 可达带静态扫描、腕部下限不变性验证与最大拍重计算 |
| `sim/optimize.py` | 最小化动态峰值力矩（`max_j |τ_peak| / 0.876`）与稳健运动学余量选点 |
| `sim/wobble.py` | 垂直/倾斜/组合晃动工况矩阵与 `(振幅, 频率)` 可行包络 |
| `sim/validate.py` | 显式 `1.348 N·m`（5V）/ `1.91`（7.4V）/ `2.94`（12V）前向闭环与 `30Hz×0.04 rad` 动作率限幅验证 |
| `sim/plot.py` | 生成 4 张核心对比图至 `figures/` |
| `evidence/` | 纳入 Git 的确定性结果：`model_variants.json`、`pose_static.csv`、`pose_dynamic.csv`、`best_pose.json`、`envelope.json`、`validation_5v.json` |
| `figures/` | 4 张核心分析图（PNG） |
| `EP-notes.md` | 一页核心结论，直接供 EP61 写作与审阅 |
| `temp/` | 生成的中间 XML 变体（`.gitignore` 排除） |
