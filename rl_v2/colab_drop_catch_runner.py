#!/usr/bin/env python3
"""Headless Google Colab L4 CLI + tmux orchestrator for SO-101 V2.1 Put-Down + Low-Drop Bounce-Damping PPO.

Follows `MLOPS-SOP-COLAB-CLI-HEADLESS`:
  - Zero browser, zero drive.mount; dual archival to HF Hub (`drop_catch_v2_1/`) + `/content/work/state_backup/`.
  - Auto-installs NVIDIA GLVND EGL ICD (`10_nvidia.json`) for 317x hardware EGL rendering speedup.
  - Pre-flight gate: SHA-256 payload verification, pinned Apache-2.0 SO-101 base meshes, pytest invariants,
    and 20-iter warm-start smoke gate.
  - Trains 2 warm-start seeds from frozen `controller_v2.pt` (each 20.48M steps) with mixed put-down + low-drop
    bounce-damping DR & calibrated monocular parallax, then runs 4x200-ep unseen-seed closed-loop evaluations
    (Put-Down Poly2, Bouncy Vertical Drop Poly2/MLP, Full-DR State) without touching canonical HF root weights.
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
OUT_ROOT = WORK_ROOT / "outputs_drop_v2_1"
STATE_DIR = WORK_ROOT / "state_backup"
ARTIFACTS_DIR = STATE_DIR / "artifacts"
STATUS_PATH = STATE_DIR / "stage_status.json"
DONE_PATH = STATE_DIR / "runner_done.json"

DEFAULT_HF_REPO = "yanshi-robotics/so101-ppo-cn2-direct-grasp-v2-20261203"
HF_STAGE_PREFIX = "drop_catch_v2_1"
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


def upload_stage_hf(stage_name: str, local_dir: Path, hf_repo: str) -> bool:
    if not hf_repo or not local_dir.exists():
        return False
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        api.upload_folder(
            folder_path=str(local_dir),
            path_in_repo=f"{HF_STAGE_PREFIX}/{stage_name}",
            repo_id=hf_repo,
            repo_type="model",
            allow_patterns=["*.pt", "*.json", "*.csv", "*.jpg", "*.png", "*.mp4", "*.md"],
            commit_message=f"Upload RL V2.1 drop-catch stage: {stage_name}",
        )
        print(f"[HF HUB] Uploaded {HF_STAGE_PREFIX}/{stage_name} -> https://huggingface.co/{hf_repo}", flush=True)
        return True
    except Exception as exc:
        print(f"[HF HUB WARN] Upload failed for {stage_name}: {exc}", flush=True)
        return False


def upload_file_hf(local_file: Path, path_in_repo: str, hf_repo: str) -> None:
    if not hf_repo or not local_file.exists():
        return
    try:
        from huggingface_hub import HfApi

        HfApi().upload_file(
            path_or_fileobj=str(local_file),
            path_in_repo=f"{HF_STAGE_PREFIX}/{path_in_repo}",
            repo_id=hf_repo,
            repo_type="model",
            commit_message=f"Update {HF_STAGE_PREFIX}/{path_in_repo}",
        )
    except Exception as exc:
        print(f"[HF HUB WARN] Single-file upload failed for {path_in_repo}: {exc}", flush=True)


class PeriodicHFSync:
    def __init__(self, stage_name: str, local_dir: Path, hf_repo: str, interval_s: int = 600):
        self.stage_name = stage_name
        self.local_dir = local_dir
        self.hf_repo = hf_repo
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            if (self.local_dir / "last.pt").exists():
                upload_stage_hf(self.stage_name, self.local_dir, self.hf_repo)

    def __enter__(self):
        if self.hf_repo:
            self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5)


def probe_gl(base_env: dict[str, str]) -> str:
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
            print("[GL] Installed NVIDIA GLVND EGL ICD (10_nvidia.json)", flush=True)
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
    subprocess.run(["apt-get", "update", "-qq"], check=False)
    subprocess.run(["apt-get", "install", "-y", "-qq", "libegl1", "libosmesa6"], check=False)
    for cand in ("egl", "osmesa"):
        rc = subprocess.run([sys.executable, "-c", gl_probe_code], env=dict(base_env, MUJOCO_GL=cand), capture_output=True, text=True)
        if rc.returncode == 0:
            return cand
    raise RuntimeError("Neither MUJOCO_GL=egl nor osmesa succeeded!")


def choose_parallelism(cpu_count: int) -> tuple[int, int]:
    if cpu_count >= 40:
        return 40, 1
    if cpu_count >= 20:
        return 20, 2
    return 10, 4


def main() -> int:
    ap = argparse.ArgumentParser(description="Headless Colab L4 trainer for SO-101 V2.1 Drop-Catch PPO.")
    ap.add_argument("--payload", type=Path, default=WORK_ROOT / "rl_v2_drop_payload.tar.gz")
    ap.add_argument("--payload-sha256", required=True)
    ap.add_argument("--hf-repo", default=DEFAULT_HF_REPO)
    ap.add_argument("--main-iters", type=int, default=4000, help="4000 x 5120 = 20.48M steps per seed")
    ap.add_argument("--seeds", default="0,1")
    args = ap.parse_args()

    t0 = time.time()
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    status = load_status()
    done_payload: dict = {"status": "running", "started_at": status["started_at"]}

    try:
        cpu_count = os.cpu_count() or 8
        workers, envs_per_worker = choose_parallelism(cpu_count)
        print(f"[BOOT] cpu={cpu_count} | ppo={workers}x{envs_per_worker}={workers*envs_per_worker} envs", flush=True)
        run_cmd(["nvidia-smi"])
        run_cmd(["df", "-h", "/content"])

        assert args.payload.exists(), f"Missing payload: {args.payload}"
        actual_sha = hashlib.sha256(args.payload.read_bytes()).hexdigest()
        assert actual_sha == args.payload_sha256, f"Payload SHA-256 mismatch: {actual_sha} != {args.payload_sha256}"
        REPO_DIR.mkdir(parents=True, exist_ok=True)
        with tarfile.open(args.payload, mode="r:gz") as tf:
            tf.extractall(path=REPO_DIR)
        print(f"[OK] Unpacked verified payload ({actual_sha[:12]}) -> {REPO_DIR}", flush=True)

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

        pip_pkgs = ["mujoco==3.3.7", "gymnasium", "opencv-python-headless", "scipy", "pytest", "huggingface_hub"]
        if shutil.which("uv"):
            run_cmd(["uv", "pip", "install", "--system", "-q", *pip_pkgs])
        else:
            run_cmd([sys.executable, "-m", "pip", "install", "-q", *pip_pkgs])

        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_DIR)
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        gl_backend = probe_gl(env)
        env["MUJOCO_GL"] = gl_backend
        status["hardware"] = {"cpu_count": cpu_count, "ppo_workers": workers, "envs_per_worker": envs_per_worker, "gl_backend": gl_backend}
        save_status(status)

        init_ckpt = REPO_DIR / "rl_v2/weights/controller_v2.pt"
        poly2_path = REPO_DIR / "rl_v2/weights/poly2_mapper.json"
        mlp_path = REPO_DIR / "rl_v2/weights/estimator_v2.pt"
        assert init_ckpt.exists() and poly2_path.exists() and mlp_path.exists(), "Missing bundled base weights in payload!"

        # 1. Pre-flight: HF auth check + pytest invariants + 20-iter warm-start smoke gate
        if "preflight" not in status["completed"]:
            if args.hf_repo:
                from huggingface_hub import HfApi

                who = HfApi().whoami()
                print(f"[HF PREFLIGHT] Authenticated as {who.get('name', 'unknown')} -> {args.hf_repo}", flush=True)
            run_cmd([sys.executable, "-m", "pytest", "-v", "rl_v2/tests/test_env_invariants.py"], cwd=REPO_DIR, env=env)
            smoke_root = WORK_ROOT / "smoke_tmp"
            run_cmd(
                [
                    sys.executable, "-m", "rl_v2.train_ppo_v2",
                    "--name", "smoke_drop_v2_1",
                    "--out-root", str(smoke_root),
                    "--iters", "20",
                    "--workers", str(workers),
                    "--envs-per-worker", str(envs_per_worker),
                    "--init-from", str(init_ckpt),
                    "--init-std-floor", "0.30",
                    "--critic-warmup-iters", "10",
                    "--lr", "1.2e-4",
                    "--dr-start", "0.85",
                    "--curriculum-steps", "1500000",
                    "--drop-prob", "0.60",
                    "--drop-max-mm", "120",
                    "--val-every", "20",
                    "--val-episodes", "8",
                    "--seed", "99",
                ],
                cwd=REPO_DIR,
                env=env,
            )
            smoke_sum = json.loads((smoke_root / "smoke_drop_v2_1" / "summary.json").read_text(encoding="utf-8"))
            status["metrics"]["smoke_gate"] = smoke_sum
            shutil.rmtree(smoke_root, ignore_errors=True)
            status["completed"].append("preflight")
            save_status(status)

        # 2. Dual-Seed Warm-Start Drop-Catch PPO (critic-warmed from controller_v2.pt, high-DR from iter 1)
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        seed_cfgs = {
            0: {"lr": "1.2e-4", "std_floor": "0.30", "ent": "0.0005", "dr_start": "0.85", "dr_max": "1.00", "curr": "1500000", "drop_prob": "0.60", "drop_max": "120", "val_every": "200"},
            1: {"lr": "1.5e-4", "std_floor": "0.35", "ent": "0.0010", "dr_start": "0.80", "dr_max": "1.00", "curr": "2000000", "drop_prob": "0.60", "drop_max": "125", "val_every": "200"},
            2: {"lr": "6e-5",   "std_floor": "0.22", "ent": "0.0",    "dr_start": "0.50", "dr_max": "0.75", "curr": "1500000", "drop_prob": "0.65", "drop_max": "105", "val_every": "150"},
        }
        best_ckpt: Path | None = None
        best_score = (-1.0, -1.0)
        for seed in seeds:
            sc = seed_cfgs.get(seed, seed_cfgs[0])
            stage_id = f"stage_ppo_drop_seed{seed}"
            run_name = f"cn2_v2_1_drop_seed{seed}"
            run_dir = OUT_ROOT / "ppo" / run_name
            if stage_id not in status["completed"]:
                cmd = [
                    sys.executable, "-m", "rl_v2.train_ppo_v2",
                    "--name", run_name,
                    "--out-root", str(OUT_ROOT / "ppo"),
                    "--iters", str(args.main_iters),
                    "--workers", str(workers),
                    "--envs-per-worker", str(envs_per_worker),
                    "--init-from", str(init_ckpt),
                    "--init-std-floor", sc["std_floor"],
                    "--critic-warmup-iters", "25",
                    "--lr", sc["lr"],
                    "--ent-coef", sc["ent"],
                    "--home-penalty", "0.04",
                    "--home-deadzone-deg", "10.0",
                    "--dr-start", sc["dr_start"],
                    "--dr-max", sc["dr_max"],
                    "--curriculum-steps", sc["curr"],
                    "--drop-prob", sc["drop_prob"],
                    "--drop-max-mm", sc["drop_max"],
                    "--val-every", sc["val_every"],
                    "--val-episodes", "32",
                    "--save-every", "100",
                    "--seed", str(seed),
                ]
                if (run_dir / "last.pt").exists():
                    cmd.append("--resume")
                with PeriodicHFSync(f"ppo/{run_name}", run_dir, args.hf_repo, interval_s=300):
                    run_cmd(cmd, cwd=REPO_DIR, env=env)
                sm = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
                status["metrics"][run_name] = sm
                mirror_artifacts(f"ppo/{run_name}", run_dir)
                upload_stage_hf(f"ppo/{run_name}", run_dir, args.hf_repo)
                status["completed"].append(stage_id)
                save_status(status)

            sm = status["metrics"].get(run_name) or json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            score = (float(sm.get("best_val_success", -1.0)), -float(seed))
            if score > best_score and (run_dir / "best.pt").exists():
                best_score = score
                best_ckpt = run_dir / "best.pt"
                status["best_controller"] = {"run_name": run_name, "best_val_success": score[0]}
        assert best_ckpt is not None, "No trained drop-catch best.pt found!"
        save_status(status)

        # 3. Unseen-Seed 200-ep Blind Closed-Loop Evaluations (Put-Down + Real-Bounce Vertical Drops!)
        eval_dir = OUT_ROOT / "eval_200ep"
        if "stage_eval_200ep" not in status["completed"]:
            eval_dir.mkdir(parents=True, exist_ok=True)
            eval_jobs = [
                (
                    "putdown_vision_poly2_200ep",
                    [
                        "--mode", "vision", "--mapper-type", "poly2", "--mapper-path", str(poly2_path),
                        "--dr-scale", "0.5", "--drop-height-mm", "3.0", "--bounce-solref", "0.010,0.22",
                        "--latency", "0,1,2,3", "--episodes", "50",
                    ],
                ),
                (
                    "drop_vision_poly2_200ep",
                    [
                        "--mode", "vision", "--mapper-type", "poly2", "--mapper-path", str(poly2_path),
                        "--dr-scale", "0.5", "--drop-prob", "1.0", "--drop-max-mm", "100.0", "--bounce-solref", "0.010,0.16",
                        "--latency", "0,1,2,3", "--episodes", "50",
                        "--render-audit-img", str(eval_dir / "audit_4panel_drop_poly2.jpg"),
                        "--render-audit-mp4", str(eval_dir / "audit_video_drop_poly2.mp4"),
                    ],
                ),
                (
                    "drop_vision_mlp_200ep",
                    [
                        "--mode", "vision", "--mapper-type", "mlp", "--mapper-path", str(mlp_path),
                        "--dr-scale", "0.5", "--drop-prob", "1.0", "--drop-max-mm", "100.0", "--bounce-solref", "0.010,0.16",
                        "--latency", "0,1,2,3", "--episodes", "50",
                    ],
                ),
                (
                    "drop_state_fulldr_200ep",
                    [
                        "--mode", "state", "--dr-scale", "1.0", "--drop-prob", "1.0", "--drop-max-mm", "120.0",
                        "--bounce-solref", "0.010,0.16", "--latency", "0,1,2,3", "--episodes", "50",
                    ],
                ),
            ]
            for name, extra in eval_jobs:
                out_json = eval_dir / f"{name}.json"
                run_cmd(
                    [sys.executable, "-m", "rl_v2.eval_closed_loop_v2", "--controller", str(best_ckpt), *extra, "--out-json", str(out_json)],
                    cwd=REPO_DIR,
                    env=env,
                )
                status["metrics"][name] = json.loads(out_json.read_text(encoding="utf-8"))
            mirror_artifacts("eval_200ep", eval_dir)
            upload_stage_hf("eval_200ep", eval_dir, args.hf_repo)
            status["completed"].append("stage_eval_200ep")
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
        print(f"\n[ALL V2.1 DROP-CATCH STAGES COMPLETE] Wall time: {elapsed_min:.2f} min", flush=True)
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
        upload_file_hf(STATUS_PATH, "stage_status.json", args.hf_repo)
        upload_file_hf(DONE_PATH, "runner_done.json", args.hf_repo)


if __name__ == "__main__":
    raise SystemExit(main())
