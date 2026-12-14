#!/usr/bin/env bash
# Stock vLLM environment for dense traces and plain-decoding timings (Tasks 4 and 7).
# Run on a login node (it only installs wheels):  bash scripts/cluster/setup_vllm_env.sh
#
# Version: vLLM 0.11.2. Our cluster ran Rocky Linux 8.10 (glibc 2.28). The wheels of vLLM 0.12.0 and
# later are tagged manylinux_2_31 and do not install there; 0.11.2 is the newest release whose wheel
# does (manylinux1), checked on PyPI on 2026-11-24. Safe to re-run: it reuses the environment.
set -euo pipefail
source "$(dirname "$0")/env.sh"
# Python with development headers: a conda Python 3.12 from the miniforge module.
if [ ! -x "$GRASS_PY312/bin/python" ]; then
  module load miniforge 2>/dev/null || true
  conda create -y -p "$GRASS_PY312" python=3.12
fi
[ -f "$GRASS_PY312/include/python3.12/Python.h" ] || { echo "no Python.h under $GRASS_PY312" >&2; exit 1; }
[ -x "$GRASS_ENV/bin/python" ] || "$GRASS_PY312/bin/python" -m venv "$GRASS_ENV"
source "$GRASS_ENV/bin/activate"
pip install --upgrade pip
# One pip call, so the resolver picks transformers and datasets versions that vLLM 0.11.2 accepts
# (it needs transformers<5). Two separate calls let the second one upgrade transformers again,
# which happened on the first run on 2026-11-24.
pip install "vllm==0.11.2" -e "$GRASS_REPO[data,dev]"
pip check || echo "pip check reported conflicts (see above); gen_traces.py and time_dense.py need vllm, torch, transformers and pandas only"
python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
pip freeze > "$GRASS_SCRATCH/logs/vllm-env-freeze.txt"
python -m pytest -q "$GRASS_REPO/tests"
