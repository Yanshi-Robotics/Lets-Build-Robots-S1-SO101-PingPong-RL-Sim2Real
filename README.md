# SO-101 · 乒乓球 Sim2Real 与强化学习（EP28–35）

本仓库为《一起手搓机器人》Season 1 **Module 5（`Sim2Real & RL：乒乓球平衡与击球`，`EP28–35`）** 的统一代码、物理标定与实验证据仓，坚持 **5 V 原装 SO-101 夹爪不拆、零 3D 打印任务道具主线**：以市售实购 **`118.0 g` 银河 `YINHE CN-2` 儿童单面胶直拍短柄（`CN-2 CS`）** 为主线末端（保留 R2 `46.92 g` 实心 3D 打印拍作为选修轻量化拓展对照），完整包含 `zecice/so101-pingpong-balance` 平衡球 RL 与分层视觉 Sim2Real 复现、EP29 **`Q_SAFE_RET (r=0.24 m, z=0.32 m)` 安全内收姿态**与四档球拍力矩包络对比，以及 EP34（垂直落球主动击球）与 EP35（里程碑 3：乒乓球验收）技术设计稿。

> **证据分层说明**：当前仓库内的定量结果为 **MuJoCo `3.17.0` 纯 CPU 仿真（含 `Mesa llvmpipe` 离屏渲染）** 与 **CadQuery B-Rep 几何校验**（零 GPU 占用、零真机执行、零长时训练）。`CN-2 CS` 实测总重为 **`118.0 g`**，其余精确外形尺寸、双面真实落球恢复系数（CoR）与 5 V 真机闭环成绩均待实物游标卡尺测量与真机实测后另行登记。

## 目录结构

| 目录 | 定位与入口 | 核心交付物 |
|---|---|---|
| [`balance/`](balance/README.md) | 上游 `zecice/so101-pingpong-balance` 全树锁定 vendor（`MANIFEST.json` 50 文件只读）+ `CN-2 CS (118 g)` 纯 CPU 评测 | `scripts/{pose_guide_5v,eval_cn2_paddle,plot_r2_comparison}.py`、`evidence/{eval_cn2_5v,eval_cn2_cam,p2_r2_vs_90g_vs_200g.png}` |
| [`posture/`](posture/README.md) | EP29 独立纯 CPU 姿态优化与四拍（`CN-2 CS 118 g` / `90 g` 裸木拍 / `200 g` 成人拍 / 选修 `R2 46.9 g`）5 V 力矩包络研究 | `sim/r2_compare.py`、`evidence/r2_vs_90g_vs_200g.json`、`figures/r2_vs_90g_vs_200g_torque.png` |
| [`paddle/`](paddle/README.md) | 50 组 5 V 垂直落球击球基准（`CN-2 CS` 正面胶皮 vs. 物理翻面 `180°` 五层纯木背面）+ 选修 R2 轻量化打印件 | [5 V 垂直击球基准](paddle/tools/eval_vertical_drop_5v.py)、`evidence/vertical_drop_hit_5v.json`、`deliverables/*.3mf` |
| [`design/`](design/EP34-active-hitting-design.md) | EP34（垂直落球主动击球）与 EP35（里程碑 3：乒乓球验收）设计规格 | [EP34-active-hitting-design.md](design/EP34-active-hitting-design.md)、[EP35-capstone-switching-design.md](design/EP35-capstone-switching-design.md) |

## 核心复现与实验摘要（2026-11-27 纯 CPU 核验基线）

1. **市售 `YINHE CN-2 CS`（实测 `118.0 g` 单面胶儿童直拍短柄）装夹与姿态救场**：
   - 短柄直拍（柄长约 `81.5 mm`）可完整落入 SO-101 夹爪内腔（柄底止于 `-38 mm` 掌根挡台外侧，拍颈留出 `13–15 mm` 无干涉余量），通过下段 3–4 圈、上段 1 圈 PU 防滑手胶抵消原装阶梯爪 `5.4 mm` 台阶倾角；
   - 在上游伸展姿态 `HOME_Q (r=0.356 m)` 下，`CN-2 CS (118 g)` 静态峰值力矩达 `0.856 N·m`，5 V 65% 上限（`0.876 N·m`）下肘部饱和高达 **`96.4%`**，零重训平衡存活率跌至 **`34/200 (17.0%)`**；而在过深内收姿 `Q_OPT (r=0.170 m, wrist=90.1°)` 叠加 `+6°` 重力下垂补偿时直接撞死 URDF `±95°` 腕部硬限位（**`0/200 (0.0%)`**，`wrist_clip = 97.0%`）；
   - 切入安全内收姿态 **`Q_SAFE_RET (r=0.24 m, z=0.32 m, 实机读数 [0.0°, -65.8°, -2.4°, +68.2°, +92.8°], 距 ±95° 限位 ≥ 26.8°)`** 后，静态力矩降至 **`0.508 N·m`（削减 `40.7%`；因仍高于 `0.350 N·m` 连续热载，真机须执行每 3–5 分钟歇机散热制度）**，零重训状态空间平衡在 `1.348 N·m`、`0.876 N·m` 及 `+6°` 下垂下全部恢复至 **`195/200 (97.5%)`**（饱和仅 **`2.0%`**，腕部撞限位 `0.0%`）。
2. **120 回合纯 CPU 腕部相机闭环与单面胶物理翻面 `180°` 双面特性**：
   - 在 `Q_SAFE_RET`（`5 V 0.876 N·m`，`r_corr_sim = 1.086`）下，**正面红胶皮朝上**与**夹爪内物理翻面 `180°` 五层纯木背面朝上**（严守 `--grip-rot -90` 不变，杜绝 `--grip-rot +90` 导致腕摄倒置 `0%` 启动）均取得 **`117/120 (97.5%)`** 闭环成功率；
   - 50 组随机扰动垂直落球主动击球基准（`Q_HIT_READY r=0.19 m, z=0.29 m`）：胶皮面因海绵吸能（`e ≈ 0.52`）在 5 V 下 `≥3` 次为 **`0/50 (0%)`**；而物理翻面至**五层纯木背面**（`e ≈ 0.80`）后，固定拍面 `≥5` 次仅 `1/50 (2%)`，5 V 主动轻托将 `≥3` 次推至 **`37/50 (74%)`**、`≥5` 次推至 **`19/50 (38%, 1.348 N·m)` / `10/50 (20%, 0.876 N·m)`**。
