# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-05

### Added
- **Standard Open-Source Packaging & Out-of-the-Box Weights**:
  - Root `pyproject.toml` (`uv sync` / `pip install -e .` with `[hardware]`, `[weights]`, `[dev]`, `[all]` extras) and console entrypoints `so101-balance-harness` and `so101-download-weights`.
  - Bundled frozen V2 weights (`rl_v2/weights/`, ~760 KB) with SHA-256 `MANIFEST.json` plus `rl_v2/weights_cli.py` & `scripts/download_weights.py` synced to HuggingFace Hub (`yanshi-robotics/so101-ppo-cn2-direct-grasp-v2-20261203`, supporting `HF_ENDPOINT` mirrors).
  - Cross-platform launchers (`scripts/launch_balance_harness.sh`, `.py`, `.ps1`) with portable Python discovery (`$HARNESS_PYTHON` → `$VIRTUAL_ENV` → `$CONDA_PREFIX` → `.venv`) and automatic `MUJOCO_GL` selection (macOS native CGL, Linux `egl → osmesa`).
  - Cross-platform `preflight.py` (Windows-safe conditional POSIX imports + Windows `COM*` serial discovery).
- **Default `STANDBY` Landing & Exclusive Disconnect-First Lock**:
  - Launching with zero arguments opens in `STANDBY` (zero serial ports, zero cameras, zero MuJoCo loop).
  - Step 0 right-sidebar `SIM` / `REAL` selector runs read-only system preflight inline; downstream controls stay locked until PASS + Connect, and switching modes strictly requires clicking **Disconnect** first (enforced on both UI and backend HTTP 400).
- **Single-Source-of-Truth Capability Gating & Safety**:
  - `rl_v2/harness/capabilities.py` enforces 5-item `RUN RL` admission (`HOLD + torque + non-dry-run`, paddle grasped, red blade `>= 5` consecutive frames, safe pose `tilt <= 15° / z >= 120 mm / wrist_flex <= 85°`, 5V power `> 4.4 V` & temp `< 55 °C`) on both UI and `POST /api/cmd` HTTP 400.
  - Explicit ungrasped FK (`gripperframe` pose instead of fake underground blade), `can_level` guard for leveling & tilt nudges, MuJoCo grasp collision stratification & orientation-gated SLERP grasp weld, real-time wrist vision diagnostics (`vision_diag.py`), and USB hot-unplug / camera-stall resilience.
- **Swiss Robotics Studio UI v2 & Synchronized Run Replay**:
  - Modular zero-CDN ES Modules frontend (`rl_v2/harness/static/`), collapsible connected lock bar, 3-tab engineering toolbox (`Cartesian` / `5V Servos` / `Virtual Leader`) with persistent 5V health mini-strip, 3D camera presets, bilingual `中文 / EN` toggle (`i18n.js`), keyboard shortcuts overlay (`?`), toast notices, and H.264 `206 Partial Content` video + 4-channel SVG telemetry curve replay with speed control (`0.25×/0.5×/1.0×`) and ledger filters.
- **Open-Source Governance & CI**:
  - Added `LICENSE` (Apache-2.0), `CONTRIBUTING.md`, `CITATION.cff`, `SECURITY.md`, GitHub Issue/PR templates, `scripts/check_oss_hygiene.py`, `.github/workflows/ci.yml` (Ubuntu + macOS + Windows), and bilingual `README.md` / `README_EN.md`.

### Removed
- Removed monolithic 1,904-line `rl_v2/harness/web_ui.html` (replaced by modular `rl_v2/harness/static/`).

## [0.1.0] - 2026-12-04

### Added
- **Real2Sim V2 (`real2sim/`)**: Measured `118.0 g` `YINHE CN-2 CS` paddle asset, 5V STS3215 actuator SysID (`0.517°` holdout RMSE), pinhole wrist-camera alignment (`IoU = 0.8965`), glare-resistant white-ball detector, and 4-layer motor/gripper protection (`gripper_guard.py`).
- **RL V2 (`rl_v2/`)**: Clamped-grasp 6-DoF DR MuJoCo training environment, 30.72M-step Colab L4 PPO policy, 200k-frame `Poly2Mapper` (`92.0%` realistic `DR=0.5` closed-loop vision pass rate) & `EstimatorV2` 3-frame MLP, and initial interactive Web Test Harness (`:8180`).
