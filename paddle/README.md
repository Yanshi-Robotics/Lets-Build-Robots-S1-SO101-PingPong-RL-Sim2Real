# SO-101 R2 开源免拆夹爪轻量化乒乓球拍（≤50 g · 100% 实心）

本工程是《一起手搓机器人》第一季（SO-101 Real2Sim & RL，EP60–67）的开源标准乒乓球拍设计。面向 **5V 标配 SO-101 机械臂**与**全员同质化复现**，实现**不拆原装夹爪、零螺钉紧固件、100% 实心 PLA 总重 < 50 g、免支撑单件直打**，并与上游 `zecice/so101-pingpong-balance` 腕部相机光学几何严格对齐（`z_c = -215.0 mm, X_top = +13.0 mm, grip_rot = -90°`）。

> **证据分级声明**：当前版本 **R2（2026-11-22）** 已完成参数化 CadQuery 2.6.1 B-Rep 实体校验、与官方 SO-101 固定爪/活动爪（`0°–45°`）及 `Ø40 mm` 近边球体零干涉检测、`0.2 mm` 逐层截面几何检查与纯 CPU MuJoCo 5V 仿真验证；**尚未进行实体 3D 打印、装夹试配、实拍恢复系数标定与真机平衡/击球验收**。

## 两个同源开源规格与试打检具

| 文件（`deliverables/`） | 规格说明 | 100% 实心 PLA 理论质量 | 外廓尺寸 (mm) | 适配热床 |
|---|---|---:|---|---|
| **`SO101_R2_clamp_paddle_print_mm.3mf` / `.stl`** | **主推默认（`R2-Align136-Solid`）**：`Ø136 mm` 圆形拍面、`1.2 mm` 肋板、3 条渐变加强脊、6-DOF 形锁夹柄 | **`46.92 g`**（PLA+ `47.67 g`） | `217.5 × 136.0 × 24.45` | `220×220` / `256×256` 平放直打（免支撑） |
| **`SO101_R2_A1mini_paddle_print_mm.3mf` / `.stl`** | **小热床伴随版（`R2-Align120-A1mini`）**：`Ø120 mm` 圆形拍面、`1.4 mm` 肋板（同源拍心 `-215 mm`） | **`44.37 g`**（PLA+ `45.09 g`） | `209.5 × 120.0 × 24.45` | `180×180`（Bambu A1 mini 45° 斜放 `173.7 mm`） |
| **`SO101_R2_clamp_test_coupon_mm.3mf` / `.stl`** | **公差试打检具**：仅保留夹持形锁段，约 15–20 分钟打完，先试装原装夹爪松紧再打整拍 | `14.11 g` | `43.1 × 22.1 × 24.45` | 任意机型 |
| `SO101_R2_clamp_paddle.step` / `SO101_R2_A1mini_paddle.step` | 可交换 B-Rep 实体模型 | — | — | CAD 二次开发 |
| `SO101_R2_gripper_assembly.step` | 含官方 SO-101 固定爪与活动爪（`q=0°`）的装配参考模型（**严禁整体打印**） | — | — | 装配检查 |
| `SO101_R2_Open_Paddle_Kit.zip` | 全套打印文件、图纸、审计与说明打包分发包 | — | — | 一键下载 |

## 核心工程指标与几何校验摘要

- **B-Rep 干涉检查**（相对官方 `TheRobotStudio/SO-ARM100@7629d2ad` STEP）：固定爪干涉 **`0.000000 mm³`**；活动爪 `0° / 5° / 15° / 30° / 45°` 干涉全部 **`0.000000 mm³`**；`Ø40 mm` 乒乓球滚至拍面最近边（`Z = -147 mm`）与爪尖干涉 **`0.000000 mm³`**。
- **网格与分层截面**（`deliverables/print_geometry_checks.json`）：STL 水密闭合、法向一致、单连通组件；`0.2 mm` 层高共 `122` 层、`0` 空层、`0` 开放轮廓；3MF 明确单位 `millimeter`，回读尺寸误差 `0.000000 mm`。
- **结构刚度估算**（基于真实 STL 截面数值积分，各向同性 PLA `E = 2.4 GPa`，非有限元验收）：`5 N` 端载挠度 **`1.16 mm`**，一阶悬臂估算频率 **`59.8 Hz`**（实际 `2.7 g` 球接触脉冲 `< 0.3 N`，对应挠度 `< 0.07 mm`）。
- **腕部相机视场**：主拍从相机位置 `(2.5, 58.0, -24.0) mm` 至拍面中心及四向边缘的 5 条检验射线均无遮挡（`all_clear: true`）。

## 目录结构与复现构建

- `cad/parameters.json`、`cad/build_cad.py`：唯一可编辑参数源与 CadQuery `2.6.1` 构建脚本；
- `tools/verify_paddle.py`：STL/3MF 分层切片审计、热床适配、相机视场、弯曲刚度及工程图生成脚本；
- `deliverables/`：STEP、STL、3MF、`CAD_design_sheet.{png,svg}`、`CAD_gripper_fit.png`、`cad_audit.json`、`print_geometry_checks.json` 与打包 ZIP；
- `evidence/`：R2 在 5V 标配机械臂上的垂直落球击球纯 CPU 仿真基准；
- `vendor/SO-ARM100/`：只读锁定的官方夹爪参考 STEP 与 Apache-2.0 许可（见 `vendor/source-manifest.json`）。

详见 [打印与装夹说明](打印与装夹说明.md) 与 [物料清单](物料清单.md)。许可见 [LICENSE](LICENSE)。
