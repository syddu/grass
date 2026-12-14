#!/usr/bin/env bash
#SBATCH -J grass-engine-prof
#SBATCH -G l40s:1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 06:00:00
# Measured cost model (Task 7): engine runs with the per-iteration log, on this job's GPU type.
# The engine must have been built for that GPU type on this account (slurm/engine_build.sbatch).
# Usage, from output/data-analysis:
#   GRASS_SET=grid GRASS_STRIDES="0 6" slurm/submit.sh sweep slurm/engine_profile.sbatch
#   GRASS_SET=replay                   slurm/submit.sh sweep slurm/engine_profile.sbatch
#   GRASS_GRES=h200:1 GRASS_SET=grid   slurm/submit.sh sweep slurm/engine_profile.sbatch
# GRASS_SET=grid    synchronized batches: every batch size in GRASS_BATCHES for every draft length
#                   in GRASS_STRIDES (0 = plain decoding). Defaults: 8 batch sizes x 6 draft lengths.
# GRASS_SET=replay  one profiling batch (256 requests, at most 128 active) once per entry of
#                   GRASS_REPLAY_ARMS, each "<lengths>:<draft length>" with lengths "forced" (the
#                   lengths recorded in the dense trace) or "natural" (the engine stops by itself)
#                   and draft length 0 for plain decoding. Default: "forced:6 forced:0 natural:6
#                   natural:0". GRASS_BATCH_ID picks the profiling batch (default 0); its length
#                   table results/lengths/profiling-batch<NN>.csv must exist.
# Each run writes results/engine_timing/<gpu>/<run>.csv and .json (small, committed). A run whose
# .json exists is skipped, so a requeued or resubmitted job continues where it stopped. Jobs that
# run at the same time must not contain the same run: give them different GRASS_STRIDES or
# different GRASS_REPLAY_ARMS. GRASS_TAG=<word> writes to <gpu>-<word> instead.
# GRASS_REPLAY_SUBSET="P,S" replays only the first P prompts with their first S responses (R3: "8,4",
# with GRASS_REPLAY_BATCH=32 active at most); GRASS_BATCH_ID may then list several batches.
# GRASS_SHARDS="1 2 4" replays the batch as split over 1, 2 and 4 GPUs: one run per share, one after
# the other on this GPU (the shares do not interact, so the rollout time is the slowest share).
# GRASS_PLACEMENTS="rr prompt" says how requests are split (grass/placement.py); default rr. groups_est
# balances whole prompts on results/lengths-est/<split>-batchNN.csv, an independent trace of the batch;
# prompt_est spreads single answers longest-first on the same per-prompt estimate (siblings split).
# joint_est is GRASS-J (grass/joint.py): shares and each share's tail draft length from one cost model on
# the same length estimate plus results/acceptance-est/<split>-batchNN.csv (acceptance_table.py); its arm
# is forced:6:greedy:joint. GRASS_COMBOS="<arm>/<placement> ..." lists the runs of a batch and N
# explicitly instead of every arm with every placement (N = 1 then needs its own job), e.g.
# "forced:6/rr forced:6:greedy:12x4,4x6/prompt_est forced:6:greedy:joint/joint_est".
# GRASS_LENGTH_DIR=results/lengths-est replays the independent estimate trace instead of the batch's own
# (with its own GRASS_TAG): the 1-GPU run at draft length 6 is what acceptance_table.py reads.
# Within a batch and N, the arms and placements run in an order shuffled with the seed 1000*batch+N.
# GRASS_SPLIT=evaluation replays evaluation batches (only after the freeze); default profiling.
# GRASS_SET may name both, "grid replay": the job then does one after the other.
# GRASS_BATCH_POLICY picks how the engine assigns the phase of the speculation cycle; runs with
# another value than the default get it in their name ("-step", "-naive").
#   greedy (default)  a new request gets the least-loaded phase: a mix of drafts, verifies and
#                     waits in every iteration, also when requests start together
#   step              all requests in one phase, new and restored ones (engine fork, step_policy.py)
#   adaptive          greedy while more than GRASS_STEP_BELOW (default 16) requests are active, in
#                     step below that (engine fork, step_policy.py)
#   naive             the engine's own "most-loaded phase": about 5 of 8 new requests end up in
#                     step with draft length 6, restored requests keep the phase they left with
# What each run measures is described at the top of profile_engine.py.
set -euo pipefail
repo="$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)"
source "$repo/scripts/cluster/engine_env.sh"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# --- engine source at the commit this repository pins (Python only; no rebuild needed) --------------
[ -d "$GRASS_ENGINE_SRC/.git" ] || { echo "== no engine build for $GRASS_GPU_TAG on this account: run slurm/engine_build.sbatch first"; exit 2; }
sha="$(git -C "$repo" rev-parse HEAD:output/code/SparseSpec)"
for attempt in 1 2 3; do
  [ "$(git -C "$GRASS_ENGINE_SRC" rev-parse HEAD)" = "$sha" ] && break
  # another job of this account may be doing the same checkout at this moment: wait and look again
  { git -C "$GRASS_ENGINE_SRC" fetch origin && git -C "$GRASS_ENGINE_SRC" checkout --detach "$sha"; } || sleep 30
done
[ "$(git -C "$GRASS_ENGINE_SRC" rev-parse HEAD)" = "$sha" ] || { echo "== engine source is not at $sha"; exit 2; }
echo "== engine source at $sha"

module load miniforge 2>/dev/null || true
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
set +u; conda activate "$GRASS_ENGINE_ENV"; set -u
module load cuda/12.9.1 gcc/12.2.0 2>&1 || true

tag="$GRASS_GPU_TAG${GRASS_TAG:+-$GRASS_TAG}"
results="$SLURM_SUBMIT_DIR/results/engine_timing/$tag"
scratch="$GRASS_SCRATCH/runs/engine_timing/$tag"
mkdir -p "$results" "$scratch"
cd "$GRASS_ENGINE_SRC/serve"   # the directory the engine's own scripts run from
run() {
  torchrun --standalone --nproc_per_node=1 "$SLURM_SUBMIT_DIR/profile_engine.py" "$@" \
    --scratch "$scratch" --results "$results" --kv-token-budget "$GRASS_KV_TOKEN_BUDGET"
}
echo "== set ${GRASS_SET:-grid}  mem_fraction $GRASS_MEM_FRACTION  kv token budget $GRASS_KV_TOKEN_BUDGET"

# GPU utilization and memory every 5 s for the whole job (small; committed with the results), so that
# how busy the card was can be looked at afterwards next to each run's start and end in its .json
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw --format=csv -l 5 \
  > "$results/gpu-$SLURM_JOB_ID.csv" 2>/dev/null &
smi_pid=$!
trap 'kill $smi_pid 2>/dev/null || true' EXIT

# --- two short runs first, so that a broken setup shows within minutes ------------------------------
# They write to a directory of this job only (nothing to commit), so that jobs started together do
# not touch each other's files.
shake="$scratch/shakedown-$SLURM_JOB_ID"
shakedown() {
  torchrun --standalone --nproc_per_node=1 "$SLURM_SUBMIT_DIR/profile_engine.py" grid "$@" --batch 16 --tokens 512 \
    --scratch "$shake" --results "$shake"
}
shakedown --mode full || { echo "== SHAKEDOWN FAILED: plain decoding"; exit 4; }
shakedown --mode pillar --stride 6 || { echo "== SHAKEDOWN FAILED: speculation"; exit 4; }
echo "== SHAKEDOWN OK"

status=0
for set in ${GRASS_SET:-grid}; do
case "$set" in
  grid)
    for k in ${GRASS_STRIDES:-0 2 4 6 8 10}; do
      for b in ${GRASS_BATCHES:-1 4 16 32 48 64 96 128}; do
        if [ "$k" = 0 ]; then mode=(--mode full); else mode=(--mode pillar --stride "$k"); fi
        run grid "${mode[@]}" --batch "$b" || { echo "== RUN FAILED: grid batch $b draft length $k"; status=4; }
      done
    done ;;
  replay)
    # Size of the host store for paused KV in a replay; see engine_env.sh for the reasoning.
    export GRASS_HOST_KV_FACTOR="$GRASS_HOST_KV_FACTOR_REPLAY"
    echo "== host KV store factor for the replay: $GRASS_HOST_KV_FACTOR"
    split="${GRASS_SPLIT:-profiling}"
    for bid in ${GRASS_BATCH_ID:-0}; do
    table="$SLURM_SUBMIT_DIR/${GRASS_LENGTH_DIR:-results/lengths}/$split-batch$(printf %02d "$bid").csv"
    est="$SLURM_SUBMIT_DIR/results/lengths-est/$split-batch$(printf %02d "$bid").csv"
    acc="$SLURM_SUBMIT_DIR/results/acceptance-est/$split-batch$(printf %02d "$bid").csv"
    [ -f "$table" ] || { echo "== no length table $table: export_lengths.py makes it from the traces"; exit 2; }
    for n in ${GRASS_SHARDS:-1}; do
      # every (arm, placement) of this batch and N, in an order shuffled with a seed fixed by batch and N,
      # so that drift within the job does not always favour the same arm
      combos=()
      for arm in ${GRASS_REPLAY_ARMS:-forced:6 forced:0 natural:6 natural:0}; do
        for pl in $( [ "$n" = 1 ] && echo rr || echo ${GRASS_PLACEMENTS:-rr} ); do combos+=("$arm/$pl"); done
      done
      if [ -n "${GRASS_COMBOS:-}" ]; then combos=(${GRASS_COMBOS}); fi
      order=$(printf '%s\n' "${combos[@]}" | python3 -c 'import sys, random; l = sys.stdin.read().split(); random.Random(int(sys.argv[1])).shuffle(l); print(" ".join(l))' "$((1000 * bid + n))")
      echo "== batch $bid, $n GPU(s), order: $order"
      for combo in $order; do
        arm="${combo%/*}"; pl="${combo##*/}"
        # "<lengths>:<draft length>[:<batch policy>[:<draft rule>]]", the rule written with x for ':'
        # (e.g. forced:6:greedy:12x4 drafts 4 tokens while at most 12 requests run)
        IFS=: read -r lengths k policy rule <<< "$arm"
        if [ "$k" = 0 ]; then mode=(--mode full); else mode=(--mode pillar --stride "$k"); fi
        if [ -n "$policy" ]; then mode+=(--batch-policy "$policy"); fi
        if [ -n "$rule" ]; then mode+=(--draft-rule "${rule//x/:}"); fi
        if [ "$pl" = groups_est ] || [ "$pl" = prompt_est ] || [ "$pl" = joint_est ]; then
          [ -f "$est" ] || { echo "== no estimate table $est (independent trace, gen_traces.py --seed-offset 1)"; exit 2; }
          mode+=(--estimate-table "$est")
        fi
        if [ "$pl" = joint_est ]; then
          [ -f "$acc" ] || { echo "== no acceptance table $acc (acceptance_table.py on an independent replay)"; exit 2; }
          mode+=(--acceptance-table "$acc")
        fi
        # GRASS_G0 / GRASS_G1: only shares G0 .. G1-1 (a 32-GPU set split over two jobs)
        for ((g = ${GRASS_G0:-0}; g < ${GRASS_G1:-$n}; g++)); do
          run replay "${mode[@]}" --batch "${GRASS_REPLAY_BATCH:-128}" --lengths "$lengths" --batch-id "$bid" --length-table "$table" \
            --shards "$n" --shard "$g" --placement "$pl" \
            || { echo "== RUN FAILED: replay batch $bid $arm shards $n $pl share $g"; status=4; }
        done
      done
    done
    done ;;
  *) echo "GRASS_SET must be grid, replay or both" >&2; exit 2 ;;
esac
done

# --- first look at the fit, printed only (the committed fit is made from the same files later) -------
python "$SLURM_SUBMIT_DIR/fit_engine_cost.py" "$results" --gpu "$GRASS_GPU_TAG" \
  --out "$scratch/engine_cost-$SLURM_JOB_ID.json" || echo "== no fit yet (it needs grid runs)"
ls "$results" | head -80 || true   # head closes the pipe early (exit 141); not a failure
exit $status
