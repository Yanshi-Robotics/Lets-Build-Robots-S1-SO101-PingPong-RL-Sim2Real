#!/usr/bin/env python3
"""Build self-contained single-cell Google Colab training notebook for RL V2 (PPO + EstimatorV2).

Follows S1-SO101 Google-Colab V2 standard:
  - Zero `git push` required: embeds SHA-256-locked gzip+base64 payload of `rl_v2/`,
    `real2sim/vision_white_ball.py`, calibrated `cn2_paddle` STLs, `scene_cn2_direct_grasp.xml`,
    and `configs/cn2_paddle_default.json` (~120 KB total).
  - Fetches public Apache-2.0 SO-101 base meshes from pinned upstream `zecice/so101-pingpong-balance` (a2e6f88b).
  - Single-Cell `try/finally` execution engine with Pre-flight pytest gate, 4-stage resumable
    `stage_status.json`, HF Hub + Google Drive dual archival, and 60 s `runtime.unassign()` CU cutoff.
  - Mirrors byte-identically to `P1/notebooks/` and `P3/templates/`.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
COLAB_TEMPLATES_DIR = REPO.parent.parent / "05-工具与云端训练" / "Google-Colab支持" / "templates"

BUNDLE_FILES = [
    "configs/cn2_paddle_default.json",
    "real2sim/vision_white_ball.py",
    "real2sim/assets/cn2_paddle/cn2_paddle.xml",
    "real2sim/assets/cn2_paddle/cn2_wood_core.stl",
    "real2sim/assets/cn2_paddle/cn2_red_rubber.stl",
    "real2sim/assets/cn2_paddle/cn2_handle.stl",
    "real2sim/assets/cn2_paddle/cn2_blade_col.stl",
    "real2sim/assets/cn2_paddle/cn2_handle_col.stl",
    "real2sim/assets/scene_cn2_direct_grasp.xml",
    "rl_v2/__init__.py",
    "rl_v2/env_cn2.py",
    "rl_v2/vec_env_v2.py",
    "rl_v2/ppo_v2.py",
    "rl_v2/train_ppo_v2.py",
    "rl_v2/estimator_v2.py",
    "rl_v2/eval_closed_loop_v2.py",
    "rl_v2/tests/test_env_invariants.py",
]


def pack_payload() -> tuple[str, str, int]:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tf:
        for rel in BUNDLE_FILES:
            p = REPO / rel
            assert p.exists(), f"Missing bundle file: {p}"
            data = p.read_bytes()
            # Safety guard: refuse to embed any private /home/ paths or tokens
            if p.suffix in {".py", ".json", ".xml"}:
                txt = data.decode("utf-8")
                assert "/home/" not in txt, f"Refusing to embed /home/ path from {rel}"
                assert "hf_" not in txt, f"Refusing to embed potential token from {rel}"
            ti = tarfile.TarInfo(name=rel)
            ti.size = len(data)
            ti.mtime = 0
            tf.addfile(ti, io.BytesIO(data))
    raw = buf.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    b64 = base64.b64encode(raw).decode("ascii")
    return b64, sha, len(raw)


def build_notebook() -> dict:
    b64, sha, raw_bytes = pack_payload()
    # Split base64 into clean 100-char lines for readable git diff
    b64_lines = [b64[i : i + 100] for i in range(0, len(b64), 100)]
    b64_literal = "\n".join(f'    "{line}"' for line in b64_lines)

    md_intro = """# SO-101 Module 5 · Real2Sim V2.1 5 V 抗抓握偏差 + 轻放/低空落球稳态平衡 RL 全量云端训练本

本 Notebook 遵循 S1-SO101 **AI-Native 三支柱云端训练规范（单文件免 `git push` + 单 Cell `try/finally` + 断点续训 + 自动停计 CU）**，用于在 **Google Colab L4 / T4 High-RAM / A100** 上一键完成：

1. **Pre-Flight 门禁**：校验内嵌 `rl_v2/` 源码与校准 `CN-2 CS` 资产 SHA-256、拉取锁定版本（`a2e6f88b`）的 SO-101 基础 STL、安装 `mujoco==3.3.7` 并跑通 `pytest rl_v2/tests/test_env_invariants.py`（零 NaN、DR 非坍缩、物理无源弹跳检验、反颠球稳态奖励检验、1 万步零崩溃）；
2. **Stage 1（Exp A · 奖励消融，10M 步）**：对照「死区 `10° / hp=0.04`」vs「高罚项 `0° / hp=0.30`」在抓歪下的存活率差异；
3. **Stage 2 & 3（Exp B · 双种子充分主训，`seed=0, 1`）**：课程渐进 `dr_scale: 0.3 → 1.0` + 实测 5 V `[0.876, 1.348] N·m` + 延迟 `[0, 3]` 步 + Grasp-Pose DR + Ready-Pose DR + **轻放（40%）与低空垂直落球（60%，`12–120 mm`）混合初始化 + 物理无源真实弹跳 DR（`e ∈ [0, 0.78]`）+ 单目高度视差与防弹跳跳变 `FdVelV2` + 贴拍抑振奖励（禁止颠球）**；
4. **Stage 4（Exp C · 25 万帧腕摄 EGL 采集 + `Poly2Mapper` vs `EstimatorV2` 盲测 + 200 回合轻放与低空落球闭环验收）**：自动产出对照指标与 4 格审片视频，同步备份至 **Hugging Face Hub** 与 **Google Drive**，完成后 60 秒自动调用 `runtime.unassign()` 停计 CU。

> **运行时推荐**：**L4 High-RAM** 或 **T4 High-RAM**（总消耗约 `2–4 CU`）或 **A100 High-RAM**。在左侧 Secrets 中可选填入 `HF_TOKEN`（开启 Notebook 访问）以自动推回权重，不填则自动完整归档至 Google Drive。
"""

    code_cell = f'''#@title 一键全量训练（Pre-Flight -> 奖励消融 -> 双种子 PPO -> 视觉估计器 -> 200回合闭环 -> 自动停计 CU）
HF_REPO_ID = "yanshi-robotics/so101-ppo-cn2-direct-grasp-v2-20261203"  #@param {{type:"string"}}
HF_PRIVATE = False  #@param {{type:"boolean"}}
DRIVE_BACKUP_DIR = "/content/drive/MyDrive/Yanshi-SO101-RL-V2-20261203"  #@param {{type:"string"}}
RUN_ABLATION = True  #@param {{type:"boolean"}}
ABLATION_ITERS = 2000  #@param {{type:"integer"}}
MAIN_ITERS = 6000  #@param {{type:"integer"}}
SEEDS_CSV = "0,1"  #@param {{type:"string"}}
VISION_FRAMES = 250000  #@param {{type:"integer"}}
WORKERS = 10  #@param {{type:"integer"}}
ENVS_PER_WORKER = 4  #@param {{type:"integer"}}
AUTO_UNASSIGN = True  #@param {{type:"boolean"}}

import base64
import hashlib
import io
import json
import os
import select
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

T_SESSION_START = time.time()
IS_COLAB = "COLAB_GPU" in os.environ or Path("/content").exists()
if Path("/root/autodl-tmp").exists():
    BASE_WORK = Path("/root/autodl-tmp/rl_v2_work")
elif Path("/workspace").exists():
    BASE_WORK = Path("/workspace/rl_v2_work")
elif IS_COLAB:
    BASE_WORK = Path("/content/work")
else:
    BASE_WORK = Path.cwd() / "_rl_v2_work"

WORK = BASE_WORK / "repo"
OUT_ROOT = BASE_WORK / "outputs"
WATCHDOG_TIMEOUT_S = 1800
PAYLOAD_SHA256 = "{sha}"
PAYLOAD_B64 = (
{b64_literal}
)


def run_cmd(cmd: list[str], cwd: Path | None = None, env: dict | None = None, timeout_s: int = WATCHDOG_TIMEOUT_S) -> None:
    print(f"\\n$ {{' '.join(cmd)}}", flush=True)
    proc = subprocess.Popen(cmd, cwd=str(cwd) if cwd else None, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    last_out = time.time()
    while True:
        rlist, _, _ = select.select([proc.stdout], [], [], 30.0)
        if rlist:
            line = proc.stdout.readline()
            if line:
                print(line, end="", flush=True)
                last_out = time.time()
            elif proc.poll() is not None:
                break
        else:
            if proc.poll() is not None:
                break
            silent = time.time() - last_out
            if silent > timeout_s:
                proc.kill()
                raise TimeoutError(f"Watchdog killed stalled process after {{silent:.0f}}s: {{' '.join(cmd)}}")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed with exit code {{rc}}: {{' '.join(cmd)}}")


def get_hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip()
    if IS_COLAB:
        try:
            from google.colab import userdata
            tok = userdata.get("HF_TOKEN")
            return tok.strip() if tok else None
        except Exception:
            return None
    return None


def sync_to_drive_and_hf(stage_name: str, local_dir: Path, drive_dir: Path | None, hf_token: str | None) -> None:
    if drive_dir is not None and local_dir.exists():
        dst = drive_dir / stage_name
        dst.mkdir(parents=True, exist_ok=True)
        for p in local_dir.rglob("*"):
            if p.is_file() and p.suffix in {{".pt", ".json", ".csv", ".jpg", ".png", ".mp4", ".md"}}:
                rel = p.relative_to(local_dir)
                target = dst / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)
        print(f"[DRIVE] Backed up {{stage_name}} -> {{dst}}", flush=True)

    if hf_token and HF_REPO_ID.strip() and local_dir.exists():
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=hf_token)
            api.create_repo(repo_id=HF_REPO_ID.strip(), repo_type="model", private=HF_PRIVATE, exist_ok=True)
            api.upload_folder(
                folder_path=str(local_dir),
                path_in_repo=stage_name,
                repo_id=HF_REPO_ID.strip(),
                repo_type="model",
                allow_patterns=["*.pt", "*.json", "*.csv", "*.jpg", "*.png", "*.mp4", "*.md"],
                commit_message=f"Upload RL V2 stage: {{stage_name}}",
            )
            print(f"[HF HUB] Uploaded {{stage_name}} -> https://huggingface.co/{{HF_REPO_ID.strip()}}", flush=True)
        except Exception as exc:
            print(f"[HF HUB WARN] Upload failed for {{stage_name}} (Drive backup preserved): {{exc}}", flush=True)


def load_status(path: Path | None) -> dict:
    if path and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {{"completed": [], "metrics": {{}}}}


def save_status(path: Path | None, status: dict) -> None:
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(status, indent=2) + "\\n", encoding="utf-8")


drive_dir: Path | None = None
status_path: Path | None = None
all_done = False

try:
    # 0. Mount Drive (Colab only; for resumable stage_status.json & backup; NEVER train directly off Drive!)
    if IS_COLAB:
        try:
            from google.colab import drive
            drive.mount("/content/drive", force_remount=False)
            drive_dir = Path(DRIVE_BACKUP_DIR)
            drive_dir.mkdir(parents=True, exist_ok=True)
            status_path = drive_dir / "stage_status.json"
            print(f"[OK] Google Drive ready: {{drive_dir}}", flush=True)
        except Exception as exc:
            print(f"[INFO] Running without Drive mount ({{exc}}); outputs stay in {{OUT_ROOT}}", flush=True)
    else:
        status_path = OUT_ROOT / "stage_status.json"
        print(f"[OK] Cross-cloud/local mode: WORK={{WORK}}, OUT_ROOT={{OUT_ROOT}}", flush=True)

    status = load_status(status_path)
    hf_token = get_hf_token()
    print(f"[ENV] IS_COLAB={{IS_COLAB}} | CPU={{os.cpu_count()}} | HF_TOKEN={{'SET' if hf_token else 'NOT SET (Drive/local backup)'}}", flush=True)
    run_cmd(["nvidia-smi"])

    # 1. Install exact pinned dependencies on local fast SSD
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "mujoco==3.3.7", "gymnasium", "opencv-python-headless", "scipy", "pytest", "huggingface_hub"])

    # 2. Unpack SHA-256 verified rl_v2 + CN-2 CS assets
    raw = base64.b64decode(PAYLOAD_B64)
    actual_sha = hashlib.sha256(raw).hexdigest()
    assert actual_sha == PAYLOAD_SHA256, f"Payload SHA-256 mismatch: {{actual_sha}} != {{PAYLOAD_SHA256}}"
    WORK.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        tf.extractall(path=WORK)
    print(f"[OK] Unpacked SHA-256 verified rl_v2 payload ({{len(raw)//1024}} KB, sha={{actual_sha[:12]}})", flush=True)

    # 3. Fetch public Apache-2.0 SO-101 base meshes (pinned upstream commit a2e6f88b)
    so101_dst = WORK / "balance/assets/so101/assets"
    if not (so101_dst / "base_so101_v2.stl").exists():
        up_tmp = BASE_WORK / "upstream_so101"
        if up_tmp.exists():
            shutil.rmtree(up_tmp)
        run_cmd(["git", "clone", "--filter=blob:none", "--no-checkout", "https://github.com/zecice/so101-pingpong-balance.git", str(up_tmp)])
        run_cmd(["git", "sparse-checkout", "set", "assets/so101/assets"], cwd=up_tmp)
        run_cmd(["git", "checkout", "a2e6f88b"], cwd=up_tmp)
        so101_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(up_tmp / "assets/so101/assets", so101_dst, dirs_exist_ok=True)
        shutil.rmtree(up_tmp)
    print(f"[OK] SO-101 base meshes verified at {{so101_dst}}", flush=True)

    # 3b. Probe offscreen MuJoCo OpenGL backend (register NVIDIA GLVND ICD on Colab for 300x HW EGL speedup!)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(WORK)
    if Path("/usr/lib64-nvidia/libEGL_nvidia.so.0").exists() and not Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json").exists():
        Path("/usr/share/glvnd/egl_vendor.d").mkdir(parents=True, exist_ok=True)
        Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json").write_text(
            '{{"file_format_version":"1.0.0","ICD":{{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0"}}}}\\n',
            encoding="utf-8",
        )
        env["LD_LIBRARY_PATH"] = f"/usr/lib64-nvidia:{{env.get('LD_LIBRARY_PATH', '')}}".rstrip(":")
    gl_probe_code = (
        "import mujoco; "
        "xml = '<mujoco><worldbody><geom type=\\"sphere\\" size=\\"0.1\\"/></worldbody></mujoco>'; "
        "m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m); "
        "r = mujoco.Renderer(m, 64, 64); r.update_scene(d); _ = r.render()"
    )
    gl_backend = None
    for cand in ("egl", "osmesa"):
        probe_env = dict(env, MUJOCO_GL=cand)
        rc = subprocess.run([sys.executable, "-c", gl_probe_code], env=probe_env, capture_output=True, text=True)
        if rc.returncode == 0:
            gl_backend = cand
            break
    if gl_backend is None:
        print("[GL] Installing libegl1 + libosmesa6 for headless MuJoCo rendering...", flush=True)
        subprocess.run(["apt-get", "update", "-qq"], check=False)
        subprocess.run(["apt-get", "install", "-y", "-qq", "libegl1", "libosmesa6"], check=False)
        for cand in ("egl", "osmesa"):
            probe_env = dict(env, MUJOCO_GL=cand)
            rc = subprocess.run([sys.executable, "-c", gl_probe_code], env=probe_env, capture_output=True, text=True)
            if rc.returncode == 0:
                gl_backend = cand
                break
    assert gl_backend is not None, "Neither MUJOCO_GL=egl nor osmesa works in this runtime!"
    env["MUJOCO_GL"] = gl_backend
    print(f"[OK] MuJoCo headless renderer verified: MUJOCO_GL={{gl_backend}}", flush=True)
    n_workers = min(WORKERS, max(2, (os.cpu_count() or 4) - 1))

    # 4. Pre-Flight Invariant Gate (MANDATORY before training!)
    run_cmd([sys.executable, "-m", "pytest", "-v", "rl_v2/tests/test_env_invariants.py"], cwd=WORK, env=env)

    # 5. Stage 1: Reward Ablation (deadzone=10 deg / hp=0.04 vs no-deadzone / hp=0.30)
    if RUN_ABLATION and "stage1_ablation" not in status["completed"]:
        for ab_name, hp, dz in [("ablation_hp004_dz10", 0.04, 10.0), ("ablation_hp030_dz00", 0.30, 0.0)]:
            run_cmd(
                [
                    sys.executable, "-m", "rl_v2.train_ppo_v2",
                    "--name", ab_name,
                    "--out-root", str(OUT_ROOT / "ppo"),
                    "--iters", str(ABLATION_ITERS),
                    "--workers", str(n_workers),
                    "--envs-per-worker", str(ENVS_PER_WORKER),
                    "--home-penalty", str(hp),
                    "--home-deadzone-deg", str(dz),
                    "--curriculum-steps", "2500000",
                    "--val-every", "250",
                    "--val-episodes", "32",
                    "--seed", "42",
                ],
                cwd=WORK,
                env=env,
            )
            sync_to_drive_and_hf(f"ppo/{{ab_name}}", OUT_ROOT / "ppo" / ab_name, drive_dir, hf_token)
        status["completed"].append("stage1_ablation")
        save_status(status_path, status)

    # 6. Stage 2 & 3: Main Multi-Seed PPO V2 Training (30.7M steps/seed)
    seeds = [int(s.strip()) for s in SEEDS_CSV.split(",") if s.strip()]
    best_seed_ckpt = None
    best_seed_val = -1.0
    for seed in seeds:
        stage_id = f"stage_ppo_seed{{seed}}"
        run_name = f"cn2_v2_seed{{seed}}"
        run_dir = OUT_ROOT / "ppo" / run_name
        if stage_id not in status["completed"]:
            # Check Drive backup for resume
            if drive_dir and (drive_dir / f"ppo/{{run_name}}/last.pt").exists() and not (run_dir / "last.pt").exists():
                run_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(drive_dir / f"ppo/{{run_name}}/last.pt", run_dir / "last.pt")
                if (drive_dir / f"ppo/{{run_name}}/log.csv").exists():
                    shutil.copy2(drive_dir / f"ppo/{{run_name}}/log.csv", run_dir / "log.csv")
            cmd = [
                sys.executable, "-m", "rl_v2.train_ppo_v2",
                "--name", run_name,
                "--out-root", str(OUT_ROOT / "ppo"),
                "--iters", str(MAIN_ITERS),
                "--workers", str(n_workers),
                "--envs-per-worker", str(ENVS_PER_WORKER),
                "--home-penalty", "0.04",
                "--home-deadzone-deg", "10.0",
                "--curriculum-steps", "5000000",
                "--val-every", "250",
                "--val-episodes", "32",
                "--seed", str(seed),
            ]
            if (run_dir / "last.pt").exists():
                cmd.append("--resume")
            run_cmd(cmd, cwd=WORK, env=env)
            sync_to_drive_and_hf(f"ppo/{{run_name}}", run_dir, drive_dir, hf_token)
            status["completed"].append(stage_id)
            save_status(status_path, status)

        # Recover best.pt path (local or Drive) and compare val score
        cand_dir = run_dir if (run_dir / "summary.json").exists() else (drive_dir / f"ppo/{{run_name}}" if drive_dir else run_dir)
        if (cand_dir / "summary.json").exists():
            sm = json.loads((cand_dir / "summary.json").read_text(encoding="utf-8"))
            status["metrics"][run_name] = sm
            if sm.get("best_val_success", -1.0) >= best_seed_val and (cand_dir / "best.pt").exists():
                best_seed_val = float(sm["best_val_success"])
                best_seed_ckpt = cand_dir / "best.pt"

    assert best_seed_ckpt is not None, "No trained PPO best.pt found!"
    print(f"\\n[SELECTED BEST CONTROLLER] {{best_seed_ckpt}} (val_success={{best_seed_val:.3f}})", flush=True)

    # 7. Stage 4: 250k EGL Vision Collection + Poly2 vs EstimatorV2 + 200-Episode Blind Closed-Loop Eval
    vis_models_dir = OUT_ROOT / "vision_models"
    eval_dir = OUT_ROOT / "eval_200ep"
    if "stage4_vision_and_eval" not in status["completed"]:
        vis_workers = min(6, n_workers)
        run_cmd(
            [
                sys.executable, "-m", "rl_v2.estimator_v2",
                "--controller", str(best_seed_ckpt),
                "--data-dir", str(OUT_ROOT / "vision_data"),
                "--out-dir", str(vis_models_dir),
                "--frames", str(VISION_FRAMES),
                "--workers", str(vis_workers),
                "--epochs", "40",
            ],
            cwd=WORK,
            env=env,
        )
        sync_to_drive_and_hf("vision_models", vis_models_dir, drive_dir, hf_token)

        eval_dir.mkdir(parents=True, exist_ok=True)
        # 200-ep state-space eval (nominal + full DR)
        run_cmd(
            [
                sys.executable, "-m", "rl_v2.eval_closed_loop_v2",
                "--controller", str(best_seed_ckpt),
                "--mode", "state", "--no-dr", "--latency", "0,1,2,3", "--episodes", "50",
                "--out-json", str(eval_dir / "state_nominal_200ep.json"),
            ],
            cwd=WORK, env=env,
        )
        run_cmd(
            [
                sys.executable, "-m", "rl_v2.eval_closed_loop_v2",
                "--controller", str(best_seed_ckpt),
                "--mode", "state", "--latency", "0,1,2,3", "--episodes", "50",
                "--out-json", str(eval_dir / "state_fulldr_200ep.json"),
            ],
            cwd=WORK, env=env,
        )
        # 200-ep full vision closed-loop eval: Track A (Poly2 put-down & drop) vs Track B (MLP)
        run_cmd(
            [
                sys.executable, "-m", "rl_v2.eval_closed_loop_v2",
                "--controller", str(best_seed_ckpt),
                "--mode", "vision", "--mapper-type", "poly2",
                "--mapper-path", str(vis_models_dir / "poly2_mapper.json"),
                "--dr-scale", "0.5", "--drop-height-mm", "3.0", "--bounce-solref", "0.010,0.22",
                "--latency", "0,1,2,3", "--episodes", "50",
                "--out-json", str(eval_dir / "vision_poly2_200ep.json"),
                "--render-audit-img", str(eval_dir / "audit_4panel_poly2.jpg"),
                "--render-audit-mp4", str(eval_dir / "audit_video_poly2.mp4"),
            ],
            cwd=WORK, env=env,
        )
        run_cmd(
            [
                sys.executable, "-m", "rl_v2.eval_closed_loop_v2",
                "--controller", str(best_seed_ckpt),
                "--mode", "vision", "--mapper-type", "poly2",
                "--mapper-path", str(vis_models_dir / "poly2_mapper.json"),
                "--dr-scale", "0.5", "--drop-prob", "1.0", "--drop-max-mm", "100.0", "--bounce-solref", "0.010,0.16",
                "--latency", "0,1,2,3", "--episodes", "50",
                "--out-json", str(eval_dir / "vision_poly2_drop_200ep.json"),
                "--render-audit-img", str(eval_dir / "audit_4panel_drop_poly2.jpg"),
                "--render-audit-mp4", str(eval_dir / "audit_video_drop_poly2.mp4"),
            ],
            cwd=WORK, env=env,
        )
        run_cmd(
            [
                sys.executable, "-m", "rl_v2.eval_closed_loop_v2",
                "--controller", str(best_seed_ckpt),
                "--mode", "vision", "--mapper-type", "mlp",
                "--mapper-path", str(vis_models_dir / "estimator_v2.pt"),
                "--dr-scale", "0.5", "--drop-prob", "1.0", "--drop-max-mm", "100.0", "--bounce-solref", "0.010,0.16",
                "--latency", "0,1,2,3", "--episodes", "50",
                "--out-json", str(eval_dir / "vision_mlp_200ep.json"),
                "--render-audit-img", str(eval_dir / "audit_4panel_mlp.jpg"),
                "--render-audit-mp4", str(eval_dir / "audit_video_mlp.mp4"),
            ],
            cwd=WORK, env=env,
        )
        sync_to_drive_and_hf("eval_200ep", eval_dir, drive_dir, hf_token)
        status["completed"].append("stage4_vision_and_eval")
        save_status(status_path, status)

    all_done = True
    print(f"\\n[ALL STAGES COMPLETE] Total wall time: {{(time.time() - T_SESSION_START)/60:.1f}} min", flush=True)

finally:
    elapsed_min = (time.time() - T_SESSION_START) / 60.0
    if AUTO_UNASSIGN and (all_done or elapsed_min >= 15.0):
        print(f"\\n[AUTO-STOP] Elapsed {{elapsed_min:.1f}} min (all_done={{all_done}}). Calling runtime.unassign() in 60 s to save CU...", flush=True)
        time.sleep(60)
        try:
            from google.colab import runtime
            runtime.unassign()
        except Exception as exc:
            print(f"[AUTO-STOP INFO] runtime.unassign() skipped outside Colab: {{exc}}", flush=True)
    else:
        print(f"\\n[KEEP-ALIVE] Early exit at {{elapsed_min:.1f}} min (< 15 min) — keeping GPU allocated for quick debugging.", flush=True)
'''

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "colab": {"provenance": [], "gpuType": "L4"},
            "accelerator": "GPU",
        },
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in md_intro.splitlines()]},
            {"cell_type": "code", "execution_count": None, "metadata": {"cellView": "form"}, "outputs": [], "source": [line + "\n" for line in code_cell.splitlines()]},
        ],
    }


def main() -> None:
    nb = build_notebook()
    txt = json.dumps(nb, ensure_ascii=False, indent=2) + "\n"
    p1 = REPO / "notebooks" / "rl_v2_cn2_ppo_and_estimator_colab.ipynb"
    p1.parent.mkdir(parents=True, exist_ok=True)
    p1.write_text(txt, encoding="utf-8")
    p1_sha = hashlib.sha256(p1.read_bytes()).hexdigest()
    print(f"[OK] Wrote {p1} ({len(txt)//1024} KB, sha256={p1_sha[:12]})")

    if COLAB_TEMPLATES_DIR.exists():
        p3 = COLAB_TEMPLATES_DIR / "rl_v2_cn2_ppo_and_estimator_colab.ipynb"
        p3.write_text(txt, encoding="utf-8")
        p3_sha = hashlib.sha256(p3.read_bytes()).hexdigest()
        assert p1_sha == p3_sha
        print(f"[OK] Mirrored byte-identically to {p3}")


if __name__ == "__main__":
    main()
