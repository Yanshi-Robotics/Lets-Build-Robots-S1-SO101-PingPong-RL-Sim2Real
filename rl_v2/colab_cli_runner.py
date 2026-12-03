#!/usr/bin/env python3
"""Headless Google Colab CLI + tmux training orchestrator for SO-101 RL V2.

Implements `MLOPS-SOP-COLAB-DUAL-CHANNEL` (v1.0.0):
  - No `drive.mount` (headless-safe): dual persistence via HF Hub + `/content/work/state_backup/`.
  - Pre-flight gate: SHA-256 payload check, pinned Apache-2.0 SO-101 base meshes, EGL probe,
    HF auth/repo check, `pytest` invariant gate, and 25-iter smoke gate.
  - Auto-tuned MuJoCo CPU parallelism preserving EXACT 40 parallel envs (5,120 transitions/iter):
      >= 40 vCPU (G4 48 vCPU): 40 workers x 1 env
      >= 20 vCPU:              20 workers x 2 envs
      otherwise (L4 12 vCPU):  10 workers x 4 envs
  - Stages:
      1. Exp A Reward Ablation: deadzone 10 deg / hp=0.04 vs 0 deg / hp=0.30 (2 x 10.24M steps)
      2. Exp B Dual-Seed Full PPO: seed 0 & seed 1 (2 x 30.72M steps, curriculum 5M)
      3. Exp C Vision & 200-ep Blind Eval: 250k EGL frames, Poly2 vs EstimatorV2, 4x200-ep eval,
         4-panel visual audit JPG + MP4.
  - Writes `/content/work/state_backup/runner_done.json` in `finally:` for monitor handoff.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import select
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from pathlib import Path

WORK_ROOT = Path("/content/work")
REPO_DIR = WORK_ROOT / "repo"
OUT_ROOT = WORK_ROOT / "outputs"
STATE_DIR = WORK_ROOT / "state_backup"
ARTIFACTS_DIR = STATE_DIR / "artifacts"
STATUS_PATH = STATE_DIR / "stage_status.json"
DONE_PATH = STATE_DIR / "runner_done.json"

DEFAULT_HF_REPO = "yanshi-robotics/so101-ppo-cn2-direct-grasp-v2-20261203"
WATCHDOG_TIMEOUT_S = 1800


def run_cmd(
    cmd: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout_s: int = WATCHDOG_TIMEOUT_S,
) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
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
                raise TimeoutError(f"Watchdog killed stalled process after {silent:.0f}s: {' '.join(cmd)}")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")


def load_status() -> dict:
    if STATUS_PATH.exists():
        return json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    return {"completed": [], "metrics": {}, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def save_status(status: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    status["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    tmp = STATUS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    tmp.replace(STATUS_PATH)


def mirror_artifacts(stage_name: str, local_dir: Path) -> None:
    if not local_dir.exists():
        return
    dst = ARTIFACTS_DIR / stage_name
    dst.mkdir(parents=True, exist_ok=True)
    for p in local_dir.rglob("*"):
        if p.is_file() and p.suffix in {".pt", ".json", ".csv", ".jpg", ".png", ".mp4", ".md"}:
            rel = p.relative_to(local_dir)
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)


def upload_stage_hf(stage_name: str, local_dir: Path, hf_repo: str, hf_private: bool) -> bool:
    if not hf_repo or not local_dir.exists():
        return False
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=hf_repo, repo_type="model", private=hf_private, exist_ok=True)
        api.upload_folder(
            folder_path=str(local_dir),
            path_in_repo=stage_name,
            repo_id=hf_repo,
            repo_type="model",
            allow_patterns=["*.pt", "*.json", "*.csv", "*.jpg", "*.png", "*.mp4", "*.md"],
            commit_message=f"Upload RL V2 stage: {stage_name}",
        )
        print(f"[HF HUB] Uploaded {stage_name} -> https://huggingface.co/{hf_repo}", flush=True)
        return True
    except Exception as exc:
        print(f"[HF HUB WARN] Upload failed for {stage_name}: {exc}", flush=True)
        return False


def upload_file_hf(local_file: Path, path_in_repo: str, hf_repo: str, hf_private: bool) -> None:
    if not hf_repo or not local_file.exists():
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=hf_repo, repo_type="model", private=hf_private, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(local_file),
            path_in_repo=path_in_repo,
            repo_id=hf_repo,
            repo_type="model",
            commit_message=f"Update {path_in_repo}",
        )
    except Exception as exc:
        print(f"[HF HUB WARN] Single-file upload failed for {path_in_repo}: {exc}", flush=True)


def restore_from_hf(hf_repo: str, status: dict) -> None:
    """Pull already-completed stages or partial last.pt checkpoints from HF Hub for seamless preemption recovery."""
    if not hf_repo:
        return
    try:
        from huggingface_hub import HfApi, snapshot_download

        api = HfApi()
        files = api.list_repo_files(hf_repo, repo_type="model")
        wanted = [f for f in files if f.startswith("ppo/") or f.startswith("vision_models/")]
        if not wanted:
            return
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=hf_repo,
            repo_type="model",
            local_dir=str(OUT_ROOT),
            allow_patterns=["ppo/**", "vision_models/**"],
        )
        print(f"[HF RESTORE] Restored {len(wanted)} files from {hf_repo} -> {OUT_ROOT}", flush=True)
        for ab_name in ("ablation_hp004_dz10", "ablation_hp030_dz00"):
            sm_path = OUT_ROOT / "ppo" / ab_name / "summary.json"
            stage_key = f"stage1_{ab_name}"
            if sm_path.exists() and stage_key not in status["completed"]:
                status["metrics"][ab_name] = json.loads(sm_path.read_text(encoding="utf-8"))
                status["completed"].append(stage_key)
                print(f"[HF RESTORE] Marked {stage_key} already DONE (skipping re-train)", flush=True)
        if all(f"stage1_{n}" in status["completed"] for n in ("ablation_hp004_dz10", "ablation_hp030_dz00")):
            if "stage1_ablation" not in status["completed"]:
                status["completed"].append("stage1_ablation")
        for p_sum in sorted((OUT_ROOT / "ppo").glob("cn2_v2_seed*/summary.json")):
            run_name = p_sum.parent.name
            seed_str = run_name.replace("cn2_v2_seed", "")
            stage_key = f"stage_ppo_seed{seed_str}"
            if stage_key not in status["completed"]:
                status["metrics"][run_name] = json.loads(p_sum.read_text(encoding="utf-8"))
                status["completed"].append(stage_key)
                print(f"[HF RESTORE] Marked {stage_key} already DONE (skipping re-train)", flush=True)
    except Exception as exc:
        print(f"[HF RESTORE INFO] Fresh repo or restore skipped: {exc}", flush=True)


class PeriodicHFSync:
    """Background checkpoint uploader (~1.8 MB every 15 min) for preemption-proof Colab L4 resume."""

    def __init__(self, stage_name: str, local_dir: Path, hf_repo: str, hf_private: bool, interval_s: int = 900):
        self.stage_name = stage_name
        self.local_dir = local_dir
        self.hf_repo = hf_repo
        self.hf_private = hf_private
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            if (self.local_dir / "last.pt").exists():
                upload_stage_hf(self.stage_name, self.local_dir, self.hf_repo, self.hf_private)

    def __enter__(self):
        if self.hf_repo:
            self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5)


def probe_gl(base_env: dict[str, str]) -> str:
    # Colab GPU containers ship /usr/lib64-nvidia/libEGL_nvidia.so.0 without GLVND 10_nvidia.json -> 317x speedup!
    nv_egl = Path("/usr/lib64-nvidia/libEGL_nvidia.so.0")
    icd_path = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    if nv_egl.exists() and not icd_path.exists():
        try:
            icd_path.parent.mkdir(parents=True, exist_ok=True)
            icd_path.write_text(
                '{"file_format_version":"1.0.0","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0"}}\n',
                encoding="utf-8",
            )
            base_env["LD_LIBRARY_PATH"] = f"/usr/lib64-nvidia:{base_env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
            print("[GL] Installed NVIDIA GLVND EGL ICD (10_nvidia.json) for hardware EGL acceleration", flush=True)
        except Exception as exc:
            print(f"[GL WARN] Could not write 10_nvidia.json: {exc}", flush=True)
    gl_probe_code = (
        "import mujoco; "
        "xml = '<mujoco><worldbody><geom type=\"sphere\" size=\"0.1\"/></worldbody></mujoco>'; "
        "m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m); "
        "r = mujoco.Renderer(m, 64, 64); r.update_scene(d); _ = r.render()"
    )
    for cand in ("egl", "osmesa"):
        rc = subprocess.run([sys.executable, "-c", gl_probe_code], env=dict(base_env, MUJOCO_GL=cand), capture_output=True, text=True)
        if rc.returncode == 0:
            return cand
    print("[GL] Installing libegl1 + libosmesa6...", flush=True)
    subprocess.run(["apt-get", "update", "-qq"], check=False)
    subprocess.run(["apt-get", "install", "-y", "-qq", "libegl1", "libosmesa6"], check=False)
    for cand in ("egl", "osmesa"):
        rc = subprocess.run([sys.executable, "-c", gl_probe_code], env=dict(base_env, MUJOCO_GL=cand), capture_output=True, text=True)
        if rc.returncode == 0:
            return cand
    raise RuntimeError("Neither MUJOCO_GL=egl nor osmesa succeeded!")


def choose_parallelism(cpu_count: int) -> tuple[int, int]:
    """Keep EXACT 40 parallel envs (5,120 transitions/iter) while scaling worker processes to vCPUs."""
    if cpu_count >= 40:
        return 40, 1
    if cpu_count >= 20:
        return 20, 2
    return 10, 4


def main() -> int:
    ap = argparse.ArgumentParser(description="Headless Colab CLI orchestrator for SO-101 RL V2.")
    ap.add_argument("--payload", type=Path, default=WORK_ROOT / "rl_v2_payload.tar.gz")
    ap.add_argument("--payload-sha256", required=True)
    ap.add_argument("--hf-repo", default=DEFAULT_HF_REPO)
    ap.add_argument("--hf-private", action="store_true", help="Default False (public) per HF policy.")
    ap.add_argument("--ablation-iters", type=int, default=2000)
    ap.add_argument("--main-iters", type=int, default=6000)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--vision-frames", type=int, default=250_000)
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    status = load_status()
    done_payload: dict = {"status": "running", "started_at": status["started_at"]}

    try:
        cpu_count = os.cpu_count() or 8
        workers, envs_per_worker = choose_parallelism(cpu_count)
        vis_workers = min(12, max(4, cpu_count // 4))
        print(
            f"[BOOT] cpu={cpu_count} | ppo_parallel={workers}x{envs_per_worker}={workers*envs_per_worker} envs | vis_workers={vis_workers}",
            flush=True,
        )
        run_cmd(["nvidia-smi"])
        run_cmd(["df", "-h", "/content"])

        # 1. Verify & unpack SHA-256 payload
        assert args.payload.exists(), f"Missing payload: {args.payload}"
        actual_sha = hashlib.sha256(args.payload.read_bytes()).hexdigest()
        assert actual_sha == args.payload_sha256, f"Payload SHA-256 mismatch: {actual_sha} != {args.payload_sha256}"
        REPO_DIR.mkdir(parents=True, exist_ok=True)
        with tarfile.open(args.payload, mode="r:gz") as tf:
            tf.extractall(path=REPO_DIR)
        print(f"[OK] Unpacked SHA-256 verified payload ({actual_sha[:12]}) -> {REPO_DIR}", flush=True)

        # 2. Fetch pinned Apache-2.0 SO-101 base STL meshes
        so101_dst = REPO_DIR / "balance/assets/so101/assets"
        if not (so101_dst / "base_so101_v2.stl").exists():
            up_tmp = WORK_ROOT / "upstream_so101"
            if up_tmp.exists():
                shutil.rmtree(up_tmp)
            run_cmd(["git", "clone", "--filter=blob:none", "--no-checkout", "https://github.com/zecice/so101-pingpong-balance.git", str(up_tmp)])
            run_cmd(["git", "sparse-checkout", "set", "assets/so101/assets"], cwd=up_tmp)
            run_cmd(["git", "checkout", "a2e6f88b"], cwd=up_tmp)
            so101_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(up_tmp / "assets/so101/assets", so101_dst, dirs_exist_ok=True)
            shutil.rmtree(up_tmp)
        print(f"[OK] SO-101 base meshes verified: {so101_dst}", flush=True)

        # 3. Install pinned dependencies
        pip_pkgs = ["mujoco==3.17.0", "gymnasium", "opencv-python-headless", "scipy", "pytest", "huggingface_hub"]
        if shutil.which("uv"):
            run_cmd(["uv", "pip", "install", "--system", "-q", *pip_pkgs])
        else:
            run_cmd([sys.executable, "-m", "pip", "install", "-q", *pip_pkgs])

        # 4. Build single-thread BLAS subprocess environment + probe EGL
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_DIR)
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["HF_XET_HIGH_PERFORMANCE"] = "1"
        gl_backend = probe_gl(env)
        env["MUJOCO_GL"] = gl_backend
        status["hardware"] = {"cpu_count": cpu_count, "ppo_workers": workers, "envs_per_worker": envs_per_worker, "gl_backend": gl_backend}
        save_status(status)
        print(f"[OK] Headless renderer: MUJOCO_GL={gl_backend}", flush=True)

        # 5. 0-CU Pre-Flight: HF auth/repo + restore any completed/partial stages + pytest + smoke gate
        restore_from_hf(args.hf_repo, status)
        save_status(status)
        if "preflight" not in status["completed"]:
            if args.hf_repo:
                from huggingface_hub import HfApi

                api = HfApi()
                who = api.whoami()
                print(f"[HF PREFLIGHT] Authenticated as {who.get('name', 'unknown')} | target={args.hf_repo} (private={args.hf_private})", flush=True)
                api.create_repo(repo_id=args.hf_repo, repo_type="model", private=args.hf_private, exist_ok=True)
            run_cmd([sys.executable, "-m", "pytest", "-v", "rl_v2/tests/test_env_invariants.py"], cwd=REPO_DIR, env=env)
            smoke_root = WORK_ROOT / "smoke_tmp"
            run_cmd(
                [
                    sys.executable, "-m", "rl_v2.train_ppo_v2",
                    "--name", "smoke_gate",
                    "--out-root", str(smoke_root),
                    "--iters", "25",
                    "--workers", str(workers),
                    "--envs-per-worker", str(envs_per_worker),
                    "--val-every", "25",
                    "--val-episodes", "8",
                    "--seed", "99",
                ],
                cwd=REPO_DIR,
                env=env,
            )
            smoke_sum = json.loads((smoke_root / "smoke_gate" / "summary.json").read_text(encoding="utf-8"))
            status["metrics"]["smoke_gate"] = smoke_sum
            shutil.rmtree(smoke_root, ignore_errors=True)
            status["completed"].append("preflight")
            save_status(status)
            print(f"[PREFLIGHT PASS] smoke_gate={smoke_sum}", flush=True)

        # 6. Stage 1: Reward Ablation (Exp A: deadzone 10 deg / hp=0.04 vs 0 deg / hp=0.30)
        if not args.skip_ablation and "stage1_ablation" not in status["completed"]:
            for ab_name, hp, dz in [("ablation_hp004_dz10", 0.04, 10.0), ("ablation_hp030_dz00", 0.30, 0.0)]:
                ab_stage = f"stage1_{ab_name}"
                ab_dir = OUT_ROOT / "ppo" / ab_name
                if ab_stage not in status["completed"]:
                    cmd = [
                        sys.executable, "-m", "rl_v2.train_ppo_v2",
                        "--name", ab_name,
                        "--out-root", str(OUT_ROOT / "ppo"),
                        "--iters", str(args.ablation_iters),
                        "--workers", str(workers),
                        "--envs-per-worker", str(envs_per_worker),
                        "--home-penalty", str(hp),
                        "--home-deadzone-deg", str(dz),
                        "--curriculum-steps", "2500000",
                        "--val-every", "250",
                        "--val-episodes", "32",
                        "--seed", "42",
                    ]
                    if (ab_dir / "last.pt").exists():
                        cmd.append("--resume")
                    with PeriodicHFSync(f"ppo/{ab_name}", ab_dir, args.hf_repo, args.hf_private, interval_s=900):
                        run_cmd(cmd, cwd=REPO_DIR, env=env)
                    sm = json.loads((ab_dir / "summary.json").read_text(encoding="utf-8"))
                    status["metrics"][ab_name] = sm
                    mirror_artifacts(f"ppo/{ab_name}", ab_dir)
                    upload_stage_hf(f"ppo/{ab_name}", ab_dir, args.hf_repo, args.hf_private)
                    status["completed"].append(ab_stage)
                    save_status(status)
            status["completed"].append("stage1_ablation")
            save_status(status)

        # 7. Stage 2 & 3: Main Dual-Seed Full PPO V2 (30.72M steps/seed)
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        best_seed_ckpt: Path | None = None
        best_seed_score: tuple[float, float] = (-1.0, -1.0)
        for seed in seeds:
            stage_id = f"stage_ppo_seed{seed}"
            run_name = f"cn2_v2_seed{seed}"
            run_dir = OUT_ROOT / "ppo" / run_name
            if stage_id not in status["completed"]:
                cmd = [
                    sys.executable, "-m", "rl_v2.train_ppo_v2",
                    "--name", run_name,
                    "--out-root", str(OUT_ROOT / "ppo"),
                    "--iters", str(args.main_iters),
                    "--workers", str(workers),
                    "--envs-per-worker", str(envs_per_worker),
                    "--home-penalty", "0.04",
                    "--home-deadzone-deg", "10.0",
                    "--curriculum-steps", "5000000",
                    "--val-every", "250",
                    "--val-episodes", "32",
                    "--seed", str(seed),
                ]
                if (run_dir / "last.pt").exists():
                    cmd.append("--resume")
                with PeriodicHFSync(f"ppo/{run_name}", run_dir, args.hf_repo, args.hf_private, interval_s=900):
                    run_cmd(cmd, cwd=REPO_DIR, env=env)
                sm = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
                status["metrics"][run_name] = sm
                mirror_artifacts(f"ppo/{run_name}", run_dir)
                upload_stage_hf(f"ppo/{run_name}", run_dir, args.hf_repo, args.hf_private)
                status["completed"].append(stage_id)
                save_status(status)

            sm = status["metrics"].get(run_name) or json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            score = (float(sm.get("best_val_success", -1.0)), -float(sm.get("best_val_elbow_sat", 1.0)))
            if score > best_seed_score and (run_dir / "best.pt").exists():
                best_seed_score = score
                best_seed_ckpt = run_dir / "best.pt"
                status["best_controller"] = {"run_name": run_name, "best_val_success": score[0]}
        assert best_seed_ckpt is not None, "No trained PPO best.pt found!"
        save_status(status)
        print(f"\n[SELECTED BEST CONTROLLER] {best_seed_ckpt} (score={best_seed_score})", flush=True)

        # 8. Stage 4: 250k EGL Vision Collection + Poly2 vs EstimatorV2 + 4x200-ep Blind Closed-Loop Eval
        vis_models_dir = OUT_ROOT / "vision_models"
        eval_dir = OUT_ROOT / "eval_200ep"
        if "stage4_vision_and_eval" not in status["completed"]:
            run_cmd(
                [
                    sys.executable, "-m", "rl_v2.estimator_v2",
                    "--controller", str(best_seed_ckpt),
                    "--data-dir", str(OUT_ROOT / "vision_data"),
                    "--out-dir", str(vis_models_dir),
                    "--frames", str(args.vision_frames),
                    "--workers", str(vis_workers),
                    "--epochs", "40",
                ],
                cwd=REPO_DIR,
                env=env,
            )
            status["metrics"]["vision_mappers"] = json.loads((vis_models_dir / "vision_mapper_summary.json").read_text(encoding="utf-8"))
            mirror_artifacts("vision_models", vis_models_dir)
            upload_stage_hf("vision_models", vis_models_dir, args.hf_repo, args.hf_private)
            # Clean raw vision_data shards after training to save disk
            shutil.rmtree(OUT_ROOT / "vision_data", ignore_errors=True)

            eval_dir.mkdir(parents=True, exist_ok=True)
            eval_jobs = [
                ("state_nominal_200ep", ["--mode", "state", "--no-dr", "--latency", "0,1,2,3", "--episodes", "50"]),
                ("state_fulldr_200ep", ["--mode", "state", "--latency", "0,1,2,3", "--episodes", "50"]),
                (
                    "vision_poly2_200ep",
                    [
                        "--mode", "vision", "--mapper-type", "poly2",
                        "--mapper-path", str(vis_models_dir / "poly2_mapper.json"),
                        "--latency", "0,1,2,3", "--episodes", "50",
                        "--render-audit-img", str(eval_dir / "audit_4panel_poly2.jpg"),
                        "--render-audit-mp4", str(eval_dir / "audit_video_poly2.mp4"),
                    ],
                ),
                (
                    "vision_mlp_200ep",
                    [
                        "--mode", "vision", "--mapper-type", "mlp",
                        "--mapper-path", str(vis_models_dir / "estimator_v2.pt"),
                        "--latency", "0,1,2,3", "--episodes", "50",
                        "--render-audit-img", str(eval_dir / "audit_4panel_mlp.jpg"),
                        "--render-audit-mp4", str(eval_dir / "audit_video_mlp.mp4"),
                    ],
                ),
            ]
            for name, extra in eval_jobs:
                out_json = eval_dir / f"{name}.json"
                run_cmd(
                    [sys.executable, "-m", "rl_v2.eval_closed_loop_v2", "--controller", str(best_seed_ckpt), *extra, "--out-json", str(out_json)],
                    cwd=REPO_DIR,
                    env=env,
                )
                status["metrics"][name] = json.loads(out_json.read_text(encoding="utf-8"))

            mirror_artifacts("eval_200ep", eval_dir)
            upload_stage_hf("eval_200ep", eval_dir, args.hf_repo, args.hf_private)
            status["completed"].append("stage4_vision_and_eval")
            save_status(status)

        elapsed_min = round((time.time() - t0) / 60.0, 2)
        done_payload = {
            "status": "ok",
            "elapsed_min": elapsed_min,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "hf_repo": args.hf_repo,
            "best_controller": status.get("best_controller"),
            "completed": status["completed"],
        }
        print(f"\n[ALL STAGES COMPLETE] Total wall time: {elapsed_min:.2f} min", flush=True)
        return 0
    except Exception as exc:
        done_payload = {
            "status": "error",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "error": str(exc),
            "traceback": traceback.format_exc()[-2000:],
            "completed": status.get("completed", []),
        }
        print(f"\n[FATAL ERROR] {exc}", flush=True)
        traceback.print_exc()
        return 1
    finally:
        save_status(status)
        DONE_PATH.write_text(json.dumps(done_payload, indent=2) + "\n", encoding="utf-8")
        upload_file_hf(STATUS_PATH, "stage_status.json", args.hf_repo, args.hf_private)
        upload_file_hf(DONE_PATH, "runner_done.json", args.hf_repo, args.hf_private)


if __name__ == "__main__":
    raise SystemExit(main())
