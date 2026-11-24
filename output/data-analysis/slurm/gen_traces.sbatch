#!/usr/bin/env bash
#SBATCH -J grass-traces
#SBATCH -G l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
# Usage: slurm/submit.sh sweep slurm/gen_traces.sbatch profiling|evaluation [gen_traces.py arguments]
# Expects: GRASS_ENV (path of the stock-vLLM virtualenv) and GRASS_SCRATCH (scratch directory).
set -euo pipefail
split="${1:?profiling or evaluation}"
: "${GRASS_ENV:?set GRASS_ENV}" "${GRASS_SCRATCH:?set GRASS_SCRATCH}"
source "$GRASS_ENV/bin/activate"
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
# extra arguments go to gen_traces.py, for example: --batches 5 6 7 8 9 (to split a sweep over jobs)
python gen_traces.py --split "$split" --prompts prompts --out "$GRASS_SCRATCH/traces" "${@:2}"
