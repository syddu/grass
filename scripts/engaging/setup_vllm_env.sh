#!/usr/bin/env bash
# Stock vLLM environment for dense traces and plain-decoding timings (Tasks 4 and 7).
# Run on a login node (it only installs wheels):  bash scripts/engaging/setup_vllm_env.sh
#
# Version: vLLM 0.11.2. Engaging runs Rocky Linux 8.10 (glibc 2.28). The wheels of vLLM 0.12.0 and
# later are tagged manylinux_2_31 and do not install there; 0.11.2 is the newest release whose wheel
# does (manylinux1), checked on PyPI on 2026-11-24. Safe to re-run: it reuses the environment.
set -euo pipefail
source "$(dirname "$0")/env.sh"
[ -x "$GRASS_ENV/bin/python" ] || python3.12 -m venv "$GRASS_ENV"
source "$GRASS_ENV/bin/activate"
pip install --upgrade pip
pip install "vllm==0.11.2"
pip install -e "$GRASS_REPO[data,dev]"
python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
pip freeze > "$GRASS_SCRATCH/logs/vllm-env-freeze.txt"
python -m pytest -q "$GRASS_REPO/tests"
