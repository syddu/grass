#!/usr/bin/env bash
# The only way jobs are submitted in this project.
# Usage: slurm/submit.sh timing|sweep <sbatch file> [args...]
# Run it from output/data-analysis: job logs go to ./logs and the sbatch files expect that directory.
#   timing : evaluation and timing runs. mit_normal_gpu only, at most 2 queued or running,
#            because one account gets 2 GPUs there and a preempted timing run is wasted.
#   sweep  : trace generation and profiling. mit_preemptable with --requeue, at most 4.
set -euo pipefail
kind="${1:?timing or sweep}"; job="${2:?sbatch file}"; shift 2
case "$kind" in
  timing) part=mit_normal_gpu;  limit=2; extra=() ;;
  sweep)  part=mit_preemptable; limit=4; extra=(--requeue) ;;
  *) echo "first argument must be timing or sweep" >&2; exit 2 ;;
esac
n=$(squeue -u "$USER" -p "$part" -h -t pending,running | wc -l)
if [ "$n" -ge "$limit" ]; then
  echo "refusing: $n jobs already queued or running on $part (limit $limit)" >&2
  exit 1
fi
# GRASS_GRES overrides the GPU request of the sbatch file, for example GRASS_GRES=h200:1.
[ -n "${GRASS_GRES:-}" ] && extra+=(-G "$GRASS_GRES")
# GRASS_TIME and GRASS_JOBNAME override the time limit and the job name of the sbatch file.
[ -n "${GRASS_TIME:-}" ] && extra+=(-t "$GRASS_TIME")
[ -n "${GRASS_JOBNAME:-}" ] && extra+=(-J "$GRASS_JOBNAME")
# GRASS_NICE lowers the priority, so the job starts after the account's other queued jobs.
[ -n "${GRASS_NICE:-}" ] && extra+=("--nice=$GRASS_NICE")
# GRASS_EXCLUDE keeps the job off these nodes (a rerun of a run disturbed by a slow node).
[ -n "${GRASS_EXCLUDE:-}" ] && extra+=("--exclude=$GRASS_EXCLUDE")
mkdir -p logs
sbatch -p "$part" "${extra[@]}" -o "logs/%x-%j.out" "$job" "$@"
