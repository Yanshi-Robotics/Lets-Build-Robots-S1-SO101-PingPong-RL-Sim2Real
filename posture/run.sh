#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH="$SCRIPT_DIR:${PYTHONPATH:-}"

PYTHON="$SCRIPT_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "ERROR: $PYTHON not found. Run: uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements.txt" >&2
  exit 1
fi

"$PYTHON" -c "import mujoco; assert mujoco.__version__ == '3.17.0', f'Expected MuJoCo 3.17.0, got {mujoco.__version__}'; print('MuJoCo verified:', mujoco.__version__)"
"$PYTHON" -m sim.scan
"$PYTHON" -m sim.optimize
"$PYTHON" -m sim.wobble
"$PYTHON" -m sim.validate
"$PYTHON" -m sim.plot
echo "ALL POSTURE PIPELINE STEPS COMPLETED."
