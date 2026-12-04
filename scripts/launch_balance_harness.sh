#!/usr/bin/env bash
# One-command launcher for the SO-101 5 V RL Ping-Pong Balance Test Harness (http://127.0.0.1:8180)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLA_PY="$REPO_ROOT/../Lets-Build-Robots-S1-SO101-VLA/.venv/bin/python"
BAL_PY="$REPO_ROOT/balance/.venv/bin/python"

if [[ -x "$VLA_PY" ]]; then
  PY="$VLA_PY"
elif [[ -x "$BAL_PY" ]]; then
  PY="$BAL_PY"
else
  PY="python3"
fi

export MUJOCO_GL="${MUJOCO_GL:-egl}"
cd "$REPO_ROOT"
exec "$PY" -m rl_v2.harness.app "$@"
