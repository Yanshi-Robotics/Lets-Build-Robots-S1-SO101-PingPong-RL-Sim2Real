#!/usr/bin/env python3
"""Unified Open-Source Hygiene, Manifest Integrity, Notebook AST, and Link Checker.

Runs identically in local development and GitHub Actions CI.
Exit code 0 = PASS, non-zero = VIOLATION.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

SKIP_LEAK_FILES = {
    "scripts/check_oss_hygiene.py",
    ".github/workflows/ci.yml",
    "CONTRIBUTING.md",
    ".github/PULL_REQUEST_TEMPLATE.md",
    "AGENTS.md",
}

BINARY_SUFFIXES = {
    ".stl",
    ".3mf",
    ".step",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".pdf",
    ".mp4",
    ".pt",
    ".pth",
    ".npz",
    ".safetensors",
    ".pyc",
    ".ico",
}

LEAK_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private_linux_home", re.compile(r"/home/[a-zA-Z0-9_.-]+/")),
    ("private_macos_home", re.compile(r"/Users/[a-zA-Z0-9_.-]+/")),
    ("private_internal_dir", re.compile(r"(0000-百工|0001-偃师|M3-Trained-Models|R1-Experiment)")),
    ("openai_key", re.compile(r"sk-[a-zA-Z0-9]{20,}")),
    ("hf_token", re.compile(r"hf_[a-zA-Z0-9]{20,}")),
    ("github_pat", re.compile(r"ghp_[a-zA-Z0-9]{20,}")),
    ("local_pci_camera", re.compile(r"/dev/v4l/by-path/pci-0000:")),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_balance_manifest() -> list[str]:
    errs: list[str] = []
    bdir = REPO_ROOT / "balance"
    mpath = bdir / "MANIFEST.json"
    if not mpath.is_file():
        return ["Missing balance/MANIFEST.json"]
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    if len(files) != 50:
        errs.append(f"Expected 50 files in balance/MANIFEST.json, found {len(files)}")
    for entry in files:
        p = bdir / entry["path"]
        if not p.is_file():
            errs.append(f"Missing frozen balance file: balance/{entry['path']}")
            continue
        if _sha256(p) != entry["sha256"]:
            errs.append(f"Modified frozen balance file (SHA-256 mismatch): balance/{entry['path']}")
    return errs


def check_weights_manifest() -> list[str]:
    wdir = REPO_ROOT / "rl_v2" / "weights"
    mpath = wdir / "MANIFEST.json"
    if not mpath.is_file():
        return ["Missing rl_v2/weights/MANIFEST.json"]
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    errs: list[str] = []
    for fname, meta in files.items():
        fpath = wdir / fname
        if not fpath.is_file():
            errs.append(f"Missing bundled weight artifact: rl_v2/weights/{fname}")
            continue
        if _sha256(fpath) != meta["sha256"]:
            errs.append(f"SHA-256 mismatch in rl_v2/weights/{fname}")
    return errs


def check_notebooks() -> list[str]:
    errs: list[str] = []
    nb_dir = REPO_ROOT / "notebooks"
    if not nb_dir.is_dir():
        return errs
    for nb_path in sorted(nb_dir.glob("*.ipynb")):
        try:
            data = json.loads(nb_path.read_text(encoding="utf-8"))
            cells = data.get("cells", [])
            if not cells:
                errs.append(f"Empty notebook: {nb_path.name}")
                continue
            for idx, cell in enumerate(cells):
                if cell.get("cell_type") != "code":
                    continue
                lines = []
                for raw in cell.get("source", []):
                    lines.append(("# " + raw) if raw.lstrip().startswith(("!", "%")) else raw)
                ast.parse("".join(lines), filename=f"{nb_path.name}#cell{idx}")
        except Exception as exc:
            errs.append(f"Notebook validation failed ({nb_path.name}): {exc}")
    return errs


def check_readme_links() -> list[str]:
    errs: list[str] = []
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    for rel in ("README.md", "README_EN.md", "rl_v2/README.md"):
        doc = REPO_ROOT / rel
        if not doc.is_file():
            continue
        text = doc.read_text(encoding="utf-8")
        # Strip fenced code blocks before checking links
        text = re.sub(r"```.*?```", "", text, flags=re.S)
        for m in link_re.finditer(text):
            target = m.group(1).strip().split("#", 1)[0].strip()
            if not target or target.startswith(("http://", "https://", "mailto:", "file://")):
                continue
            resolved = (doc.parent / target).resolve()
            if not resolved.exists():
                errs.append(f"Broken relative link in {rel}: ({target})")
    return errs


def check_tracked_leaks() -> list[str]:
    errs: list[str] = []
    # Check both git-tracked and untracked non-ignored files so brand-new files are scanned before commit!
    out = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=str(REPO_ROOT),
        text=True,
    )
    rels = [line.strip() for line in out.splitlines() if line.strip()]
    for rel in rels:
        if rel in SKIP_LEAK_FILES or rel.startswith("balance/"):
            continue
        p = REPO_ROOT / rel
        if not p.is_file() or p.suffix.lower() in BINARY_SUFFIXES:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for name, pat in LEAK_PATTERNS:
            for m in pat.finditer(text):
                line_no = text.count("\n", 0, m.start()) + 1
                errs.append(f"Leak [{name}] in {rel}:{line_no} -> {m.group(0)!r}")
    return errs


def main() -> int:
    checks = [
        ("balance/MANIFEST.json (50/50 SHA-256)", check_balance_manifest),
        ("rl_v2/weights/MANIFEST.json (SHA-256)", check_weights_manifest),
        ("notebooks/*.ipynb AST & JSON", check_notebooks),
        ("README relative links", check_readme_links),
        ("OSS leak & private-path scan", check_tracked_leaks),
    ]
    all_errs: list[str] = []
    for title, fn in checks:
        errs = fn()
        if errs:
            print(f"[FAIL] {title} ({len(errs)} issues)", file=sys.stderr)
            for e in errs[:30]:
                print(f"  - {e}", file=sys.stderr)
            all_errs.extend(errs)
        else:
            print(f"[PASS] {title}", flush=True)
    if all_errs:
        return 1
    print("ALL OSS HYGIENE & INTEGRITY GATES PASSED.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
