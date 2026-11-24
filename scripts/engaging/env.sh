# Source this in every shell and job on Engaging:  source scripts/engaging/env.sh
# Edit GRASS_SCRATCH once to your scratch directory (see `df -h` or the ORCD storage page).
export GRASS_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export GRASS_SCRATCH="${GRASS_SCRATCH:-$HOME/orcd/scratch/grass}"
export GRASS_ENV="${GRASS_ENV:-$GRASS_SCRATCH/envs/vllm}"
export HF_HOME="${HF_HOME:-$GRASS_SCRATCH/hf}"
mkdir -p "$GRASS_SCRATCH/traces" "$GRASS_SCRATCH/runs" "$GRASS_SCRATCH/envs" "$GRASS_SCRATCH/logs" "$HF_HOME"
