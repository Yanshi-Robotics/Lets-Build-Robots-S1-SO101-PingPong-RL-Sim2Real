#!/usr/bin/env python3
"""Host-side asset copy, shared-dependency SHA-256 refresh, and full website gate verification
for LC-20261122-R2S-RL-002 (Season 1 Module 9 EP60-67, 5V + R2 <=50g paddle).

Strictly read-only on hardware/GPU/resident services:
- Does NOT run GPU jobs, RL training, 3D printing, robot hardware, git push, deploy, or restart :4600.
- Copies 7 verified binary PNG/3MF assets from RL_REPO into yanshirobotics.com/public/learn/...
- Stamps exact SHA-256 hashes into 2026-11-22-Real2Sim-RL/production-record.json.
- Refreshes ONLY changed shared-file SHA-256 entries in the 11 active VLA/WAM bindings & records
  (never touching archived s1-l109/s1-l110, lesson content, status, or userApproval).
- Runs style.sh, tsc, Module 9 & Season 1 gates, check:all, agent_workspace_check.py,
  and optionally isolated `npm run build:local -- -- --webpack` when `--build` is passed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import os
import subprocess
import sys
from pathlib import Path

RL_REPO = Path(__file__).resolve().parents[1]
SITE = Path(os.environ.get("YANSHI_SITE_ROOT", RL_REPO.parents[3] / "06-Websites/yanshirobotics.com"))
WS_CHECK = Path(
    os.environ.get(
        "BAIGONG_WS_CHECK",
        RL_REPO.parents[4] / "0000-百工大厦/AGENTS/S00-哈巴狗-规则治理与IT运维/AGENT-RULES/PRIVATE/organization/agent_workspace_check.py",
    )
)

ASSET_COPIES: list[tuple[Path, Path]] = [
    (
        RL_REPO / "paddle/deliverables/CAD_design_sheet.png",
        SITE / "public/learn/lets-build-robots/season-1/real2sim-ball-bouncing/CAD_design_sheet.png",
    ),
    (
        RL_REPO / "paddle/deliverables/CAD_gripper_fit.png",
        SITE / "public/learn/lets-build-robots/season-1/real2sim-ball-bouncing/CAD_gripper_fit.png",
    ),
    (
        RL_REPO / "posture/figures/r2_vs_90g_vs_200g_torque.png",
        SITE / "public/learn/lets-build-robots/season-1/real2sim-ball-bouncing/r2_vs_90g_vs_200g_torque.png",
    ),
    (
        RL_REPO / "paddle/deliverables/SO101_R2_clamp_paddle_print_mm.3mf",
        SITE / "public/learn/lets-build-robots/season-1/real2sim-ball-bouncing/SO101_R2_clamp_paddle_print_mm.3mf",
    ),
    (
        RL_REPO / "paddle/deliverables/SO101_R2_A1mini_paddle_print_mm.3mf",
        SITE / "public/learn/lets-build-robots/season-1/real2sim-ball-bouncing/SO101_R2_A1mini_paddle_print_mm.3mf",
    ),
    (
        RL_REPO / "paddle/deliverables/SO101_R2_clamp_test_coupon_mm.3mf",
        SITE / "public/learn/lets-build-robots/season-1/real2sim-ball-bouncing/SO101_R2_clamp_test_coupon_mm.3mf",
    ),
    (
        RL_REPO / "balance/evidence/p2_r2_vs_90g_vs_200g.png",
        SITE / "public/learn/lets-build-robots/season-1/ball-bouncing-randomization-and-vision/p2_r2_vs_90g_vs_200g.png",
    ),
]

ACTIVE_VLA_WAM_IDS = [
    "s1-l104",
    "s1-l50",
    "s1-l29",
    "s1-l105",
    "s1-l106",
    "s1-l107",
    "s1-l115",
    "s1-l52",
    "s1-l53",
    "s1-l92",
    "s1-l93",
]

SHARED_FILES = [
    "src/lib/lerobot-season-1.ts",
    "src/lib/lerobot-platform-commands.ts",
    "src/lib/course-command-arguments.ts",
    "src/lib/course-asset-policy.ts",
    "scripts/check-lerobot-course.ts",
    "scripts/test-course-command-chain.ts",
]

ZH_MODULE9_FILES = [
    "content/learn/lets-build-robots/season-1/09-real2sim-rl/rl-introduction-ball-bouncing.zh.md",
    "content/learn/lets-build-robots/season-1/09-real2sim-rl/real2sim-ball-bouncing.zh.md",
    "content/learn/lets-build-robots/season-1/10-policy-improvement/reward-and-progress-annotation.zh.md",
    "content/learn/lets-build-robots/season-1/10-policy-improvement/reinforcement-learning-from-scratch.zh.md",
    "content/learn/lets-build-robots/season-1/09-real2sim-rl/ball-bouncing-randomization-and-vision.zh.md",
    "content/learn/lets-build-robots/season-1/09-real2sim-rl/ball-bouncing-sim2real.zh.md",
    "content/learn/lets-build-robots/season-1/09-real2sim-rl/vertical-drop-and-hit-5v.zh.md",
    "content/learn/lets-build-robots/season-1/09-real2sim-rl/capstone-balance-and-vertical-hit.zh.md",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_step(cmd: list[str], cwd: Path, label: str) -> None:
    print(f"\n=== [{label}] {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=cwd)
    if res.returncode != 0:
        raise SystemExit(f"FAILED [{label}] with exit code {res.returncode}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="Also run isolated npm run build:local -- -- --webpack")
    ap.add_argument("--skip-gates", action="store_true", help="Only copy assets and refresh SHA-256 hashes")
    args = ap.parse_args()

    if not SITE.is_dir():
        print(f"ERROR: website directory not visible from current environment: {SITE}", file=sys.stderr)
        return 2

    # Step 1: Copy binary assets & verify byte-for-byte SHA-256
    print("=== [Step 1] Copying 7 binary PNG/3MF assets to public/learn/...")
    for src, dst in ASSET_COPIES:
        if not src.is_file():
            raise SystemExit(f"Missing source asset: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        h_src, h_dst = sha256(src), sha256(dst)
        assert h_src == h_dst, f"Copy SHA mismatch: {dst}"
        print(f"  OK {dst.relative_to(SITE)} ({dst.stat().st_size:,} B, sha256={h_dst[:12]}...)")

    # Step 2: Stamp exact SHA-256 hashes into 2026-11-22-Real2Sim-RL/production-record.json
    print("\n=== [Step 2] Stamping exact SHA-256 hashes into 2026-11-22-Real2Sim-RL/production-record.json")
    task_dir = SITE / "docs/modules/learning-production/任务/2026-11-22-Real2Sim-RL"
    prod_path = task_dir / "production-record.json"
    prod = json.loads(prod_path.read_text(encoding="utf-8"))
    for lesson in prod["lessons"]:
        for src in lesson["sources"]:
            f = SITE / src["path"]
            if not f.is_file():
                raise SystemExit(f"Missing lesson source: {f}")
            src["sha256"] = sha256(f)
    prod_path.write_text(json.dumps(prod, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  Stamped 16 bilingual source hashes in {prod_path.relative_to(SITE)}")

    # Step 3: Refresh ONLY shared-dependency hashes in 11 active VLA/WAM bindings & records
    print("\n=== [Step 3] Refreshing shared-dependency SHA-256 hashes in 11 active VLA/WAM bindings")
    shared_hashes = {rel: sha256(SITE / rel) for rel in SHARED_FILES}
    backup_dir = SITE / "temp/20261122-r2s-rl-ep60-67/before-bindings"
    backup_dir.mkdir(parents=True, exist_ok=True)
    refreshed_log = []

    for lid in ACTIVE_VLA_WAM_IDS:
        targets = [
            SITE / f"docs/modules/learning-production/{lid}-handover.binding.json",
            SITE / f"docs/modules/learning-production/任务/2026-11-11-VLA-WAM-3D/{lid}/production-record.json",
        ]
        for path in targets:
            if not path.is_file():
                continue
            bak = backup_dir / f"{lid}-{path.name}"
            if not bak.exists():
                shutil.copy2(path, bak)
            data = json.loads(path.read_text(encoding="utf-8"))
            impl = data.get("sources", {}).get("implementation", [])
            changed = []
            for entry in impl:
                p = entry.get("path")
                if p in shared_hashes and entry.get("sha256") != shared_hashes[p]:
                    changed.append({"path": p, "before": entry["sha256"], "after": shared_hashes[p]})
                    entry["sha256"] = shared_hashes[p]
            if changed:
                path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                print(f"  Updated {path.relative_to(SITE)} ({len(changed)} shared hash(es))")
            # Build cumulative diff against original backup so re-runs never lose the audit trail.
            orig = json.loads(bak.read_text(encoding="utf-8"))
            orig_map = {e.get("path"): e.get("sha256") for e in orig.get("sources", {}).get("implementation", [])}
            cur_map = {e.get("path"): e.get("sha256") for e in impl}
            cum_changes = [
                {"path": p, "before": orig_map[p], "after": cur_map[p]}
                for p in SHARED_FILES
                if p in orig_map and p in cur_map and orig_map[p] != cur_map[p]
            ]
            if cum_changes:
                refreshed_log.append({"file": str(path.relative_to(SITE)), "changes": cum_changes})

    dep_path = task_dir / "dependency-review-20261122.json"
    dep = json.loads(dep_path.read_text(encoding="utf-8"))
    dep["status"] = "verified_hashes_refreshed"
    dep["sharedHashes"] = shared_hashes
    dep["refreshed"] = refreshed_log
    dep_path.write_text(json.dumps(dep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  Recorded {len(refreshed_log)} file updates in {dep_path.relative_to(SITE)}")

    if args.skip_gates:
        print("\nDone (--skip-gates).")
        return 0

    # Step 4: Run style, TypeScript, Module 9, Season 1, full gates, and workspace governance check
    run_step(["bash", "scripts/style.sh", *ZH_MODULE9_FILES], SITE, "style.sh (EP60-67 zh)")
    run_step(["npx", "tsc", "--noEmit"], SITE, "TypeScript")
    run_step(["npx", "tsx", "scripts/check-r2s-rl-course.ts"], SITE, "check-r2s-rl-course")
    run_step(["npm", "run", "check:lerobot-course"], SITE, "check:lerobot-course")
    run_step(["npm", "run", "check:so101-port-settings"], SITE, "check:so101-port-settings")
    run_step(["npm", "run", "check:curriculum-migration"], SITE, "check:curriculum-migration")
    run_step(["npm", "run", "check:learning-production"], SITE, "check:learning-production")
    run_step(["npm", "run", "check:docs"], SITE, "check:docs")
    run_step(["npm", "run", "check:release-ledger"], SITE, "check:release-ledger")
    run_step(["npm", "run", "check:all"], SITE, "npm run check:all")
    if WS_CHECK.is_file():
        run_step(["python3", "-B", str(WS_CHECK)], SITE, "agent_workspace_check.py")
    if args.build:
        run_step(["npm", "run", "build:local", "--", "--", "--webpack"], SITE, "build:local (webpack)")

    print("\nALL HOST SYNC & VERIFICATION GATES PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
