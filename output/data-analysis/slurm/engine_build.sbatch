#!/usr/bin/env bash
#SBATCH -J grass-engine
#SBATCH -G l40s:1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 03:00:00
# Build the engine on this job's GPU type, then run a small smoke test (Task 3).
# Usage, from output/data-analysis:
#   slurm/submit.sh timing slurm/engine_build.sbatch                    # L40S (default above)
#   GRASS_GRES=h200:1 slurm/submit.sh timing slurm/engine_build.sbatch  # H200
# The smoke test is 16 requests of the engine's own example workload (AIME prompts), output capped at
# 2,048 tokens, once without speculation and once with sparse self-speculation (k=6, minimum budget
# 192, sparse ratio 0.05). It answers one question: does the public engine run Qwen3-1.7B on this card.
# Its timings are NOT results: 16 requests, one run, no warm-up control.
set -euo pipefail
repo="$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)"
source "$repo/scripts/cluster/engine_env.sh"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
bash "$repo/scripts/cluster/build_engine.sh"

module load miniforge 2>/dev/null || true   # conda is not on PATH in the batch shell; build_engine.sh loads it only in its own shell
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
set +u; conda activate "$GRASS_ENGINE_ENV"; set -u
module load cuda/12.9.1 gcc/12.2.0 2>&1 || true
out="$GRASS_SCRATCH/runs/smoke/$GRASS_GPU_TAG-$SLURM_JOB_ID"
mkdir -p "$out"
cd "$GRASS_ENGINE_SRC/serve"
common=(--model_name Qwen/Qwen3-1.7B --tp_ranks 1 --num_requests 16 --max_batch_size 16
        --admit_policy offloading --clip_length 2048 --mem_fraction "$GRASS_MEM_FRACTION" --chunk_size 2048
        --temperature 1.0 --dtype bfloat16 --dataset_name aime --cuda_graph --async_cpu)
status=0
echo "== mem_fraction $GRASS_MEM_FRACTION"
# GRASS_SMOKE_MODES="pillar" reruns one mode only.
for mode in ${GRASS_SMOKE_MODES:-full pillar}; do
  extra=()
  [ "$mode" = pillar ] && extra=(--spec_stride 6 --budget_ratio 0.05 --num_min_budget 192)
  echo "== smoke test: kv_cache=$mode"
  if torchrun --standalone --nproc_per_node=1 run.py "${common[@]}" --kv_cache "$mode" "${extra[@]}" \
       --result_dir "$out/$mode"; then
    echo "== SMOKE OK: $mode on $GRASS_GPU_TAG"
  else
    echo "== SMOKE FAILED: $mode on $GRASS_GPU_TAG"; status=4
  fi
done
ls -R "$out" | head -40
exit $status
