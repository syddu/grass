#!/usr/bin/env bash
# Submit one Slurm job. Usage (from output/data-analysis): slurm/submit.sh timing|sweep <sbatch file> [args...]
# Job logs go to ./logs.
#   timing : timing runs, which must not be preempted (a preempted timing run is wasted).
#   sweep  : trace generation and profiling, which may be preempted (--requeue).
# Settings (environment variables, all optional):
#   GRASS_PARTITION_TIMING / GRASS_PARTITION_SWEEP   Slurm partitions (default: the cluster's default partition)
#   GRASS_MAX_TIMING / GRASS_MAX_SWEEP              jobs queued or running at once per kind (default 2 / 4)
#   GRASS_GRES     GPU request instead of the sbatch file's (-G l40s:1), e.g. GRASS_GRES=h100:1 or gpu:1
#   GRASS_TIME, GRASS_JOBNAME, GRASS_NICE, GRASS_EXCLUDE   time limit, job name, --nice, --exclude nodes
#   GRASS_SBATCH_EXTRA   any further sbatch arguments (e.g. "--account=myproject --qos=normal")
set -euo pipefail
kind="${1:?timing or sweep}"; job="${2:?sbatch file}"; shift 2
case "$kind" in
  timing) part="${GRASS_PARTITION_TIMING:-}"; limit="${GRASS_MAX_TIMING:-2}"; extra=() ;;
  sweep)  part="${GRASS_PARTITION_SWEEP:-}";  limit="${GRASS_MAX_SWEEP:-4}";  extra=(--requeue) ;;
  *) echo "first argument must be timing or sweep" >&2; exit 2 ;;
esac
pflag=(); [ -n "$part" ] && pflag=(-p "$part")
n=$(squeue -u "$USER" -h -t pending,running -o '%j' | grep -c "@$kind\$" || true)
if [ "$n" -ge "$limit" ]; then
  echo "refusing: $n $kind jobs already queued or running (limit $limit)" >&2
  exit 1
fi
[ -n "${GRASS_GRES:-}" ] && extra+=(-G "$GRASS_GRES")
[ -n "${GRASS_TIME:-}" ] && extra+=(-t "$GRASS_TIME")
extra+=(-J "${GRASS_JOBNAME:-$(basename "$job" .sbatch)}@$kind")
[ -n "${GRASS_NICE:-}" ] && extra+=("--nice=$GRASS_NICE")
[ -n "${GRASS_EXCLUDE:-}" ] && extra+=("--exclude=$GRASS_EXCLUDE")
# shellcheck disable=SC2206
[ -n "${GRASS_SBATCH_EXTRA:-}" ] && extra+=($GRASS_SBATCH_EXTRA)
mkdir -p logs
sbatch "${pflag[@]}" "${extra[@]}" -o "logs/%x-%j.out" "$job" "$@"
