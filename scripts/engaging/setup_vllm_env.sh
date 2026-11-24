#!/usr/bin/env bash
# Stock vLLM 0.12.0 environment for dense traces and plain-decoding timings (Tasks 4 and 7).
# Run once on a login node:  bash scripts/engaging/setup_vllm_env.sh
# NOT YET RUN on Engaging. If `python3.12` is missing, load a Python or miniforge module first
# (`module avail python miniforge`).
set -euo pipefail
source "$(dirname "$0")/env.sh"
python3.12 -m venv "$GRASS_ENV"
source "$GRASS_ENV/bin/activate"
pip install --upgrade pip
pip install "vllm==0.12.0"
pip install -e "$GRASS_REPO[data,dev]"
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"
python -m pytest -q "$GRASS_REPO/tests"
