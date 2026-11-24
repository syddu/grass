#!/usr/bin/env bash
#SBATCH -J grass-dense-timing
#SBATCH -G l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
# Provisional cost model (Task 7): time plain decoding in stock vLLM, then fit.
# Usage, from output/data-analysis:  slurm/submit.sh sweep slurm/time_dense.sbatch
# Writes results/dense_timing_<gpu>.jsonl and results/cost_model_provisional_<gpu>.json (small, committed).
# GRASS_TAG=<word> adds "-<word>" to both file names, for a repeat run or a second person's run, so that
# two runs never write the same file:  GRASS_TAG=repeat2 slurm/submit.sh sweep slurm/time_dense.sbatch
set -euo pipefail
: "${GRASS_ENV:?set GRASS_ENV}" "${GRASS_SCRATCH:?set GRASS_SCRATCH}"
source "$GRASS_ENV/bin/activate"
cd "$SLURM_SUBMIT_DIR"
case "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" in
  *L40S*) gpu=l40s ;; *H100*) gpu=h100 ;; *H200*) gpu=h200 ;; *) gpu=other ;;
esac
nvidia-smi --query-gpu=name,memory.total --format=csv
tag="${GRASS_TAG:+-$GRASS_TAG}"
out="results/dense_timing_${gpu}${tag}.jsonl"
[ -e "$out" ] && mv "$out" "$out.prev-$SLURM_JOB_ID"   # never append to an earlier run's file
python time_dense.py --out "$out"
python fit_cost_model.py "$out" --out "results/cost_model_provisional_${gpu}${tag}.json" --provisional
