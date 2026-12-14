# Source this in every shell and job:  source scripts/cluster/env.sh
# Set GRASS_SCRATCH to a large scratch directory first (traces, engine builds, model weights: ~100 GB);
# the default is ~/grass-scratch.
export GRASS_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export GRASS_SCRATCH="${GRASS_SCRATCH:-$HOME/grass-scratch}"
# vllm-py312 is a venv on a conda Python 3.12. The system /usr/bin/python3.12 has no Python.h, and
# vLLM's Triton compiles a C helper at start-up that needs it (first jobs failed on this, 2026-11-24).
export GRASS_PY312="${GRASS_PY312:-$GRASS_SCRATCH/envs/py312}"
export GRASS_ENV="${GRASS_ENV:-$GRASS_SCRATCH/envs/vllm-py312}"
# Kernel cache of the FlashInfer bundled with vLLM: keep it in scratch, not in the home directory.
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$GRASS_SCRATCH}"
export HF_HOME="${HF_HOME:-$GRASS_SCRATCH/hf}"
mkdir -p "$GRASS_SCRATCH/traces" "$GRASS_SCRATCH/runs" "$GRASS_SCRATCH/envs" "$GRASS_SCRATCH/logs" "$HF_HOME"
