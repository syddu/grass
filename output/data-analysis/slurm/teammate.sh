#!/usr/bin/env bash
# One command for Alice and Rebecca: runs the third and fourth round of docs/instructions.md for
# their batches (multi-GPU replays of profiling batches at N = 1, 2, 4, 8, 16) and pushes the results.
#
# Since Dec 1 (Sydney): the replays time S3R and the group-aware placements at the fixed draft length 6
# only. The arm that changed the draft length with the number of running requests ("12x4,4x6") is no
# longer submitted; it was not the adaptive draft length of the proposal. Runs of it that already
# exist stay in the results. A job submitted by an older copy of this script still runs both arms:
# to drop the extra half, cancel it (`scancel <job id>`, the ids are in `squeue -u $USER`) and run this
# script again; finished runs are kept and only the missing ones are submitted.
#
#   cd ~/grass && git pull && bash output/data-analysis/slurm/teammate.sh alice      # batches 4 5 6
#   cd ~/grass && git pull && bash output/data-analysis/slurm/teammate.sh rebecca    # batches 7 8 9
#
# Run it on an Engaging login node. It is safe to run again at any time: each run looks at what
# exists, submits what is missing and fits the job limits, commits and pushes finished results, and
# prints what is left. Add --loop to let it repeat every 15 minutes until everything is done (keep
# it in tmux or screen: `tmux new -s grass`, start it, detach with Ctrl-b d).
#
# It only submits through slurm/submit.sh, only the profiling split, and only adds result files and
# your status file to git. It never cancels or deletes anything.
#   GRASS_DRY=1   print the submit commands instead of running them, and do not commit
#   GRASS_NS="4 16"   restrict the GPU counts (default "4 16 1,2 8": the two poster numbers first)
set -euo pipefail

who="${1:-}"; loop=0; [ "${2:-}" = "--loop" ] && loop=1
case "$who" in
  alice)   batches="4 5 6" ;;
  rebecca) batches="7 8 9" ;;
  *) echo "usage: bash slurm/teammate.sh alice|rebecca [--loop]" >&2; exit 2 ;;
esac
[ -n "${GRASS_BATCHES_OVERRIDE:-}" ] && batches="$GRASS_BATCHES_OVERRIDE"

here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"       # output/data-analysis
repo="$(cd "$here/../.." && pwd)"
# shellcheck disable=SC1091
source "$repo/scripts/engaging/env.sh"
cd "$here"
state="$GRASS_SCRATCH/teammate-$who.jobs"; touch "$state"      # lines: <key> <job id>
est_dir="$GRASS_SCRATCH/traces-est"
res="results/engine_timing/l40s-mg"
ARMS="forced:6"     # draft length 6 only (see the note at the top)
MAX_TRIES=3
dry="${GRASS_DRY:-0}"

say() { echo "[$(date +%H:%M)] $*"; }
nn() { printf %02d "$1"; }

# --- what Slurm knows --------------------------------------------------------------------------
active_jobs() { squeue -u "${USER:-$(id -un)}" -h -o %i 2>/dev/null || true; }
job_active() {   # <key>: is the last job submitted for this key still queued or running?
  local id; id=$(awk -v k="$1" '$1==k{j=$2} END{print j}' "$state")
  [ -n "$id" ] && grep -qx "$id" <<< "$ACTIVE"
}
tries() { awk -v k="$1" '$1==k{n++} END{print n+0}' "$state"; }

submit() {   # <key> <env assignments...> -- <sbatch file> [args...]; tries timing, then sweep
  local key="$1"; shift
  local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  if [ "$(tries "$key")" -ge "$MAX_TRIES" ]; then
    say "STOP $key: submitted $MAX_TRIES times and still incomplete. Send Sydney the tail of the newest logs/ file for it."
    PROBLEMS=1; return 0
  fi
  if [ "$dry" = 1 ]; then say "would submit $key: ${envs[*]} slurm/submit.sh <timing|sweep> $*"; return 0; fi
  local out kind
  for kind in ${KINDS:-timing sweep}; do
    if out=$(env "${envs[@]}" slurm/submit.sh "$kind" "$@" 2>&1); then
      local id; id=$(grep -o '[0-9]\+' <<< "$out" | tail -1)
      echo "$key $id" >> "$state"; ACTIVE+=$'\n'"$id"
      say "submitted $key as job $id ($kind)"; SUBMITTED+=" $key=$id"; return 0
    fi
    grep -q refusing <<< "$out" || { say "submit failed for $key: $out"; PROBLEMS=1; return 0; }
  done
  say "waiting $key: job limit reached (2 timing, 4 sweep). It goes in on a later run."
  FULL=1
}

# --- how many runs of (batch, N) are finished ----------------------------------------------------
have() {   # <batch> <n>
  local b; b=$(nn "$1")
  if [ "$2" = 1 ]; then ls "$res"/replay-b"$b"-forced-k06.json 2>/dev/null | wc -l
  else ls "$res"/replay-b"$b"-forced-k06-n"$2"[a-z]*-g[0-9].json "$res"/replay-b"$b"-forced-k06-n"$2"[a-z]*-g[0-9][0-9].json 2>/dev/null | wc -l; fi
}
want() { if [ "$1" = 1 ]; then echo 1; else echo $(( 4 * $1 )); fi; }   # 4 placements x N shares, draft length 6
placements() { if [ "$1" -ge 8 ]; then echo "rr contig prompt_est groups_est"; else echo "rr contig groups_est groups_bal"; fi; }

publish() {  # commit and push result files and the status file
  [ "$dry" = 1 ] && return 0
  local p; for p in results/lengths-est "$res"; do [ -e "$p" ] && git add "$p"; done
  local status="$repo/docs/status/$who.md"; mkdir -p "$(dirname "$status")"
  if ! git diff --cached --quiet || [ -n "${SUBMITTED:-}" ]; then
    { echo; echo "### $(date '+%Y-%m-%d %H:%M %Z') (teammate.sh)"; echo
      [ -n "${SUBMITTED:-}" ] && echo "- submitted:$SUBMITTED"
      echo "- finished runs (have/want): $SUMMARY"; } >> "$status"
    git add "$status"
    git commit -q -m "Multi-GPU replays and estimate tables: profiling batches $batches ($who)" || true
    if git pull -q --rebase origin main && git push -q origin HEAD:main; then say "pushed results to main"
    else say "could not push (is your GitHub login set up on Engaging?). The commit is local; tell Sydney."; PROBLEMS=1; fi
  fi
}

once() {
  ACTIVE="$(active_jobs)"; SUBMITTED=""; SUMMARY=""; FULL=0; PROBLEMS=0; local left=0
  if [ ! -d "$GRASS_SCRATCH/engine/l40s/SparseSpec/.git" ]; then
    say "No L40S engine build on this account yet."
    if job_active build; then say "The build job is still queued or running. Run this script again when it is done."
    else KINDS=timing submit build -- slurm/engine_build.sbatch; fi
    return 1
  fi

  # step 1: the independent estimate trace of every batch (about 40 minutes each)
  local need_export=0
  for b in $batches; do
    [ -f "results/lengths-est/profiling-batch$(nn "$b").csv" ] && continue
    left=1
    if [ -f "$est_dir/profiling-batch$(nn "$b")-16k.parquet" ]; then need_export=1
    elif job_active "est-$b"; then say "running est-$b (estimate trace of batch $b)"
    else KINDS=sweep submit "est-$b" -- slurm/gen_traces.sbatch profiling --batches "$b" --seed-offset 1 --out "$est_dir"; fi
  done
  if [ "$need_export" = 1 ] && [ "$dry" != 1 ]; then
    # shellcheck disable=SC1091
    ( source "$GRASS_ENV/bin/activate" && python export_lengths.py --traces "$est_dir" --split profiling --out results/lengths-est )
    say "exported estimate tables to results/lengths-est"
  fi

  # step 2: the replays, one job per (batch, N); "1,2" is one job for N = 1 and 2
  for ns in ${GRASS_NS:-4 16 1,2 8}; do
    for b in $batches; do
      local key="replay-b$b-n$ns-k6" old="replay-b$b-n$ns" h=0 w=0 n   # old: jobs of the two-arm script
      for n in ${ns//,/ }; do h=$(( h + $(have "$b" "$n") )); w=$(( w + $(want "$n") )); done
      SUMMARY+=" b$b/N$ns=$h/$w"
      [ "$h" -ge "$w" ] && continue
      left=1
      if [ ! -f "results/lengths-est/profiling-batch$(nn "$b").csv" ]; then continue; fi
      if job_active "$key"; then say "running $key ($h of $w runs written)"; continue; fi
      if job_active "$old"; then say "running $old, submitted with both arms ($h of $w draft-length-6 runs written)"; continue; fi
      submit "$key" GRASS_SET=replay GRASS_TAG=mg GRASS_BATCH_ID="$b" GRASS_SHARDS="${ns//,/ }" \
        GRASS_REPLAY_ARMS="$ARMS" GRASS_PLACEMENTS="$(placements "${ns##*,}")" -- slurm/engine_profile.sbatch
    done
  done
  say "finished runs (have/want):$SUMMARY"
  publish
  if [ "$left" = 0 ]; then say "ALL DONE for $who. Tell Sydney."; return 0; fi
  [ "$PROBLEMS" = 1 ] && say "There are problems above that need a person."
  return 1
}

if [ "$dry" != 1 ]; then git -C "$repo" pull -q --rebase origin main || say "git pull failed; continuing with the local copy"; fi
if [ "$loop" = 1 ]; then
  until once; do [ "$PROBLEMS" = 1 ] && exit 1; sleep 900; done
else
  once || { say "Not finished yet. Run the same command again later (or add --loop)."; }
fi
