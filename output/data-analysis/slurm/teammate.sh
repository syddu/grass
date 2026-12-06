#!/usr/bin/env bash
# One command for Alice and Rebecca. It submits everything in order of priority as GPU slots free up,
# commits and pushes the results, and resumes after timeouts:
#
#   all      (use this) the poster part, then the full part
#   poster   only: batch 0 (Alice) or 1 (Rebecca) on 16, 32, 8, then 4/2/1 GPUs. Per share on one GPU:
#            S3R (the reference), adaptive draft length (proposal section 2.2, with direct decoding) on the
#            group-aware split ("both independently"), and the joint method (GRASS). Sydney's account has
#            S3R, adaptive draft length alone and group-aware scheduling alone for these batches.
#   full     only: the own batches one at a time (Alice 4, 5, 6; Rebecca 7, 8, 9), each with every method:
#            S3R, adaptive draft length alone, both independently and joint (1 to 32 GPUs), and
#            group-aware scheduling at draft length 6 (1 to 16 GPUs); 16 and 32 GPUs first. Before a
#            batch's joint runs, a 1-GPU replay of its independent estimate trace gives the acceptance table.
#
#   cd ~/grass && git fetch origin main && git merge --no-edit FETCH_HEAD && bash output/data-analysis/slurm/teammate.sh alice all --loop
#
# Results: results/adaptive_test/<name>-b<batch>-n<GPUs>/ and results/engine_timing/l40s-mg/.
#
# Timeouts and preemption: every run writes its .json only when it has finished, and a job skips the
# runs whose .json exists. A job that times out or is preempted is therefore resubmitted by the next
# pass of this script (or requeued by Slurm on the preemptable partition) and continues with the runs
# that are missing; finished runs are never repeated. A job that ends three times in a row without a
# single new run is not submitted again (the script prints STOP for it and goes on with the rest).
#
# Run it on an Engaging login node. It is safe to run again at any time: each run looks at what
# exists, submits what is missing and fits the job limits, commits and pushes finished results, and
# prints what is left. Add --loop to let it repeat every 15 minutes until its part is done (keep
# it in tmux or screen: `tmux new -s grass`, start it, detach with Ctrl-b d).
#
# It only submits through slurm/submit.sh, only the profiling split, and only adds result files and
# your status file to git. It never cancels or deletes anything.
#   GRASS_DRY=1   print the submit commands instead of running them, and do not commit
#
# Sydney's account can take over the end of Rebecca's list (batch 9) in reverse order:
#   bash output/data-analysis/slurm/teammate.sh sydney help --loop      (in a separate clone, see docs/instructions.md)
# It claims a job in docs/status/sydney.md and pushes the claim before it submits, only takes jobs that
# Rebecca has not submitted (her docs/status/rebecca.md), and submits with a low priority so it runs
# after the jobs already queued on Sydney's account. Alice's and Rebecca's loops skip every job that
# another account has claimed or submitted, so no job runs twice.
set -euo pipefail

who="${1:-}"; mode="${2:-}"; loop=0; [ "${3:-}" = "--loop" ] && loop=1
usage() { echo "usage: bash slurm/teammate.sh alice|rebecca all|poster|full|rerun [--loop]  or  sydney|alice help [--loop]  or  sydney gs32|rerun [--loop]  or  sydney|alice|rebecca verl [--loop]" >&2; exit 2; }
case "$who" in
  alice)   own="4 5 6"; pbatch="0"; reruns="5:8 5:32" ;;
  rebecca) own="7 8 9"; pbatch="1"; reruns="8:4,2,1" ;;
  sydney)  own="9"; pbatch=""; reruns="9:2"; [ "$mode" = help ] || [ "$mode" = gs32 ] || [ "$mode" = verl ] || [ "$mode" = rerun ] || usage ;;   # the end of Rebecca's list
  *) usage ;;
esac
# placements of the adaptive runs: rr = adaptive draft length alone; group = with group-aware scheduling
# (prompt_est at 8+ GPUs, groups_est at 4 or fewer), "both independently"; joint_adapt = the joint method.
case "$mode" in
  all)    batches="$own" ;;      # the poster part first, then the own batches
  poster) batches="" ;;
  full)   batches="$own" ;;
  help)   [ "$who" != rebecca ] || usage; own="9"; batches="$own" ;;   # Sydney or Alice takes Rebecca's batch 9
  rerun)  batches="" ;;
  verl)   own="0 1 2 3"; [ "$who" = rebecca ] && own="3 2 1 0"; batches="" ;;   # plain verl: no speculation, verl's split
  gs32)   [ "$who" = sydney ] || usage; own="4 5 6 7 8 9"; batches="" ;;   # S3R + group-aware at 32 GPUs, batches 4-9          # fresh jobs for runs disturbed by a slow node (list below)
  *) usage ;;
esac
APLACEMENTS="group joint_adapt"
[ -n "${GRASS_BATCHES_OVERRIDE:-}" ] && batches="$GRASS_BATCHES_OVERRIDE" && own="$GRASS_BATCHES_OVERRIDE"

here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"       # output/data-analysis
repo="$(cd "$here/../.." && pwd)"
# shellcheck disable=SC1091
source "$repo/scripts/engaging/env.sh"
cd "$here"
state="$GRASS_SCRATCH/teammate-$who.jobs"; touch "$state"      # lines: <key> <job id> [<runs finished at submit>]
est_dir="$GRASS_SCRATCH/traces-est"
res="results/engine_timing/l40s-mg"
ares="results/adaptive_test"                       # adaptive draft length: one directory per job
ADAPT_SHA=3a145d11ae85c2099f7806933756ff57acd6843f  # engine fork commit of Sydney's experiment (batches 0-3)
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
fruitless() {   # <key> <runs finished now>: submissions of this key after which no run was added
  awk -v k="$1" -v h="$2" '$1==k && NF>=3 && $3==h{n++} END{print n+0}' "$state"
}

room() {   # is a slot free on either partition (the limits of slurm/submit.sh)?
  local u="${USER:-$(id -un)}"
  [ "$(squeue -u "$u" -p mit_normal_gpu -h -t pending,running 2>/dev/null | wc -l)" -lt 2 ] \
    || [ "$(squeue -u "$u" -p mit_preemptable -h -t pending,running 2>/dev/null | wc -l)" -lt 4 ]
}
taken() {   # <key>: prints the name of another account that has claimed or submitted this job
  local f re; re=" ${1//./\\.}([= ]|\$)"
  for f in "$repo"/docs/status/*.md; do
    [ -f "$f" ] && [ "$f" != "$repo/docs/status/$who.md" ] || continue
    if grep -E '^- (submitted|claimed):' "$f" | grep -qE "$re"; then basename "$f" .md; return 0; fi
  done
  return 1
}
other_has() {   # <key>: skip a job another account has (unless this account already runs it)
  local t; job_active "$1" && return 1
  t=$(taken "$1") || return 1
  say "skipping $1: $t's account has it"; return 0
}
claim() {   # <key>: help mode: record the job in docs/status/<who>.md and push that before submitting
  local status="$repo/docs/status/$who.md" t
  [ "$dry" = 1 ] && { say "would claim $1"; return 0; }
  (cd "$repo" && sync_main) || return 1
  if t=$(taken "$1"); then say "skipping $1: $t's account took it just now"; return 1; fi
  mkdir -p "$(dirname "$status")"
  echo "- claimed: $1 ($(date '+%Y-%m-%d %H:%M %Z'))" >> "$status"
  git -C "$repo" add "$status" && git -C "$repo" commit -q -m "Claim $1 for $who's account" \
    && (cd "$repo" && sync_main) && git -C "$repo" push -q origin HEAD:main && return 0
  say "could not push the claim of $1; it is tried again on the next pass"; return 1
}

submit() {   # <key> <runs finished now> <env assignments...> -- <sbatch file> [args...]; timing, then sweep
  local key="$1" h="$2"; shift 2
  local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  if [ "$(fruitless "$key" "$h")" -ge "$MAX_TRIES" ]; then
    say "STOP $key: $MAX_TRIES jobs ended without finishing a single new run. Send Sydney the tail of the newest logs/ file for it."
    STOPPED=1; return 0
  fi
  # Jobs outside an account's own batch list (help, verl, rerun, gs32) are claimed in git before they
  # are submitted, so two accounts never run the same job: the claim is pushed to main first, a push
  # refused because main moved is retried on the next pass, and taken() then sees the other account.
  # Claim only when a slot is free, so a claimed job is a submitted job.
  if [ "$mode" = help ] || [ "$mode" = verl ] || [ "$mode" = rerun ] || [ "$mode" = gs32 ]; then
    if ! room; then say "waiting $key: this account's job limit is reached (2 timing, 4 sweep)."; FULL=1; return 0; fi
    claim "$key" || return 0; [ "$mode" = help ] && [ "$who" = sydney ] && envs+=(GRASS_NICE=10000)   # low priority only on Sydney's own account
  fi
  if [ "$dry" = 1 ]; then say "would submit $key: ${envs[*]} slurm/submit.sh <timing|sweep> $*"; return 0; fi
  local out kind
  for kind in ${KINDS:-timing sweep}; do
    if out=$(env "${envs[@]}" slurm/submit.sh "$kind" "$@" 2>&1); then
      local id; id=$(grep -o '[0-9]\+' <<< "$out" | tail -1)
      echo "$key $id $h" >> "$state"; ACTIVE+=$'\n'"$id"
      say "submitted $key as job $id ($kind)"; SUBMITTED+=" $key=$id"; MOVING=1; return 0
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
want() { if [ "$1" = 1 ]; then echo 1; else echo $(( $(placements "$1" | wc -w) * $1 )); fi; }   # placements x N shares, draft length 6
placements() {   # at 32 GPUs only S3R and group-aware scheduling (as Sydney's 32-GPU runs of batches 0-3, minus whole prompts)
  if [ "$1" -ge 32 ]; then echo "rr prompt_est"; elif [ "$1" -ge 8 ]; then echo "rr contig prompt_est groups_est"; else echo "rr contig groups_est groups_bal"; fi; }

# --- adaptive draft length: finished runs in one job directory ------------------------------------
adir() { echo "$here/$ares/$who-b$(nn "$1")-n${2//,/-}${RTAG:-}"; }   # RTAG: -r2 for a rerun   # <batch> <ns>
akinds() {   # <N>: placement kinds of the adaptive runs at N GPUs (as adaptive_test.sbatch resolves them)
  local p k out=""
  for p in $APLACEMENTS; do
    if [ "$1" = 1 ]; then k=rr; elif [ "$p" = group ]; then if [ "$1" -ge 8 ]; then k=prompt_est; else k=groups_est; fi; else k="$p"; fi
    [[ " $out " == *" $k "* ]] || out+=" $k"
  done
  echo "$out"
}
ahave() {   # <batch> <ns>: finished runs, S3R (rr) plus adaptive per placement, per share
  local d b c=0 n k; d=$(adir "$1" "$2"); b=$(nn "$1")
  for n in ${2//,/ }; do
    if [ "$n" = 1 ]; then
      c=$(( c + $(ls "$d"/replay-b"$b"-forced-k06.json "$d"/replay-b"$b"-forced-k08-a2-8p-x.json 2>/dev/null | wc -l) ))
    else
      c=$(( c + $(ls "$d"/replay-b"$b"-forced-k06-n"$n"rr-g*.json 2>/dev/null | wc -l) ))
      for k in $(akinds "$n"); do
        c=$(( c + $(ls "$d"/replay-b"$b"-forced-k08-n"$n$k"-g*-a2-8p-x.json 2>/dev/null | wc -l) ))
      done
    fi
  done
  echo "$c"
}
awant() { local w=0 n k; for n in ${1//,/ }; do k=$(akinds "$n" | wc -w); w=$(( w + n * (1 + k) )); done; echo "$w"; }
atime() {   # time limit per job, from Sydney's runs (about 10 min per run at 1 GPU, 4 at 4, 3 at 8 to 32)
  # two runs per share; with three (full: S3R, alone, with group-aware) the limits are longer, and a
  # 32-GPU job that still runs out of time is resubmitted and continues
  if [ "$(akinds 2 | wc -w)" -le 1 ]; then
    case "$1" in 4,2,1) echo 02:30:00 ;; 8) echo 01:45:00 ;; 16) echo 02:30:00 ;; 32) echo 04:30:00 ;; esac
  else
    case "$1" in 4,2,1) echo 03:30:00 ;; 8) echo 02:30:00 ;; 16) echo 03:30:00 ;; 32) echo 06:00:00 ;; esac
  fi
}
engine_checkout() {   # the engine fork at ADAPT_SHA, apart from the shared build (which is only read)
  local eng="$GRASS_SCRATCH/adaptive-engine/$ADAPT_SHA"
  if [ ! -d "$eng/serve" ]; then
    if [ "$dry" = 1 ]; then say "would clone the engine fork at $ADAPT_SHA into $eng" >&2
    else
      local url; url=$(git -C "$repo" config -f .gitmodules submodule.output/code/SparseSpec.url)
      rm -rf "$eng.tmp"; mkdir -p "$(dirname "$eng")"
      if git clone -q "$url" "$eng.tmp" && git -C "$eng.tmp" checkout -q --detach "$ADAPT_SHA"; then mv "$eng.tmp" "$eng"
      else say "could not get engine commit $ADAPT_SHA from $url" >&2; return 1; fi
    fi
  fi
  echo "$eng"
}

sync_main() {  # bring in main by a merge, which leaves the files alone that running jobs are writing
  # ("git pull --rebase" refuses as soon as a committed file has changed, and the GPU monitor file
  # gpu-<job id>.csv of a running job changes every 5 seconds: results were not pushed and the loop stopped)
  git pull -q --no-rebase --no-edit origin main 2>/dev/null && return 0
  git merge --abort 2>/dev/null || true
  git pull -q --no-rebase --no-edit --autostash origin main
}

publish() {  # commit and push result files and the status file
  [ "$dry" = 1 ] && return 0
  local p b paths=(results/lengths-est results/acceptance-est results/engine_timing/l40s-est "$res" "$ares/$who"-b*)
  if [ "$mode" = help ]; then   # only this batch's files: other jobs of this account write to the same folders
    paths=("$ares/$who"-b*); for b in $own; do
      paths+=(results/acceptance-est/profiling-batch"$(nn "$b")".csv results/engine_timing/l40s-est/replay-b"$(nn "$b")"-* "$res"/replay-b"$(nn "$b")"-*)
    done
  fi
  for p in "${paths[@]}"; do [ -e "$p" ] && git add "$p"; done
  local status="$repo/docs/status/$who.md"; mkdir -p "$(dirname "$status")"
  if ! git diff --cached --quiet || [ -n "${SUBMITTED:-}" ]; then
    { echo; echo "### $(date '+%Y-%m-%d %H:%M %Z') (teammate.sh)"; echo
      [ -n "${SUBMITTED:-}" ] && echo "- submitted:$SUBMITTED"
      echo "- finished runs (have/want): $SUMMARY"; } >> "$status"
    git add "$status"
    git commit -q -m "Teammate $mode run results ($who)" || true
    # A failed push is tried again on the next pass (every 15 minutes with --loop); the jobs go on meanwhile.
    # Several accounts push to main; when another push lands between our merge and our push, the push is
    # refused. Merge again and retry a few times before leaving it to the next pass.
    local try
    for try in 1 2 3 4; do
      if sync_main && git push -q origin HEAD:main 2>"$GRASS_SCRATCH/teammate-$who.push.err"; then say "pushed results to main"; return 0; fi
      sleep $(( 10 + RANDOM % 30 ))
    done
    say "could not push this time (the commit is local and nothing is lost; the next pass tries again). Git said:"
    tail -5 "$GRASS_SCRATCH/teammate-$who.push.err" 2>/dev/null || true
    git status -sb 2>/dev/null | head -5 || true
  fi
}

# --- the experiments --------------------------------------------------------------------------------
accest_prep() {   # <batches>: the acceptance table the joint method plans with (results/acceptance-est).
  # Same source as the length estimates: a 1-GPU draft-6 replay of the batch's independent estimate trace
  # (results/lengths-est), tag "est", about 10 minutes of GPU, never one of the timed runs.
  local b at src
  for b in $1; do
    at="results/acceptance-est/profiling-batch$(nn "$b").csv"
    src="results/engine_timing/l40s-est/replay-b$(nn "$b")-forced-k06.json"
    [ -f "$at" ] && continue
    other_has "accest-$b" && continue
    LEFT=1
    [ -f "results/lengths-est/profiling-batch$(nn "$b").csv" ] || continue
    if [ -f "$src" ]; then
      [ "$dry" = 1 ] && continue
      mkdir -p results/acceptance-est
      # the venv's Python (the login node's python3 can be 3.6); a failure only holds back this batch's joint runs
      if ( source "$GRASS_ENV/bin/activate" 2>/dev/null; python acceptance_table.py "$src" "$at" ); then say "made $at from $src"
      else say "could not make $at from $src (this batch's joint runs wait; tell Sydney)"; rm -f "$at"; fi
    elif job_active "accest-$b"; then say "running accest-$b (replay of the estimate trace of batch $b)"; MOVING=1
    else KINDS="timing sweep" submit "accest-$b" 0 GRASS_SET=replay GRASS_TAG=est GRASS_LENGTH_DIR=results/lengths-est \
           GRASS_BATCH_ID="$b" GRASS_SHARDS=1 GRASS_COMBOS="forced:6/rr" -- slurm/engine_profile.sbatch; fi
  done
}

adaptive_jobs() {   # <batches> <GPU counts, e.g. 16 or 4,2,1> <placements>: S3R plus adaptive draft length
  # on each placement, per share on one GPU (stage exp of adaptive_test.sbatch), one job per batch
  APLACEMENTS="$3"
  local b ns="$2" key h w
  for b in $1; do
    key="adaptive-b$b-n$ns${RTAG:-}"
    h=$(ahave "$b" "$ns"); w=$(awant "$ns")
    SUMMARY+=" adaptive:b$b/N$ns=$h/$w"
    [ "$h" -ge "$w" ] && continue
    other_has "$key" && continue
    LEFT=1
    if [ "$APLACEMENTS" != rr ] && [ ! -f "results/lengths-est/profiling-batch$(nn "$b").csv" ]; then continue; fi
    if [[ " $APLACEMENTS " == *" joint_adapt "* ]] && [ ! -f "results/acceptance-est/profiling-batch$(nn "$b").csv" ]; then
      say "waiting $key: no acceptance table for batch $b yet (made from a replay of its estimate trace)"; continue
    fi
    if job_active "$key"; then say "running $key ($h of $w runs written)"; MOVING=1; continue; fi
    [ -n "$ENG" ] || ENG=$(engine_checkout) || { PROBLEMS=1; return 0; }
    mkdir -p "$(adir "$b" "$ns")"
    submit "$key" "$h" ADAPT_STAGES=exp ADAPT_WARMUP=1 ADAPT_BATCHES="$b" ADAPT_NS="${ns//,/ }" ADAPT_PLACEMENTS="$APLACEMENTS" ADAPT_ENGINE_SRC="$ENG" \
      ADAPT_OUT="$(adir "$b" "$ns")" ADAPT_REQ="$who-b$b-n${ns//,/-}${RTAG:-}" GRASS_TIME="$(atime "$ns")" \
      GRASS_JOBNAME="grass-adapt-b$b-n${ns//,/-}${RTAG:-}" -- slurm/adaptive_test.sbatch
  done
}

replay_jobs() {   # <batches> <N list, e.g. "4 1,2">: group-aware scheduling at draft length 6, one job per
  # (batch, N); "1,2" is one job for N = 1 and 2
  local ns b key old h w n
  for ns in $2; do
    for b in $1; do
      key="replay-b$b-n$ns-k6"; old="replay-b$b-n$ns"; h=0; w=0     # old: jobs of the two-arm script
      for n in ${ns//,/ }; do h=$(( h + $(have "$b" "$n") )); w=$(( w + $(want "$n") )); done
      SUMMARY+=" b$b/N$ns=$h/$w"
      [ "$h" -ge "$w" ] && continue
      { other_has "$key" || other_has "$old"; } && continue
      LEFT=1
      if [ ! -f "results/lengths-est/profiling-batch$(nn "$b").csv" ]; then continue; fi
      if job_active "$key"; then say "running $key ($h of $w runs written)"; MOVING=1; continue; fi
      if job_active "$old"; then say "running $old, submitted with both arms ($h of $w draft-length-6 runs written)"; MOVING=1; continue; fi
      submit "$key" "$h" GRASS_SET=replay GRASS_TAG=mg GRASS_BATCH_ID="$b" GRASS_SHARDS="${ns//,/ }" \
        GRASS_REPLAY_ARMS="$ARMS" GRASS_PLACEMENTS="$(placements "${ns##*,}")" -- slurm/engine_profile.sbatch
    done
  done
}

verl_jobs() {   # <batch> <N>: plain verl = plain decoding (no speculation) with verl's contiguous split, one job
  local b="$1" n="$2" key h
  key="verl-b$b-n$n"
  h=$(ls "$res"/replay-b"$(nn "$b")"-forced-full-n"$n"contig-g[0-9].json "$res"/replay-b"$(nn "$b")"-forced-full-n"$n"contig-g[0-9][0-9].json 2>/dev/null | wc -l)
  SUMMARY+=" verl-b$b/N$n=$h/$n"
  [ "$h" -ge "$n" ] && return 0
  other_has "$key" && return 0
  LEFT=1
  if job_active "$key"; then say "running $key ($h of $n shares written)"; MOVING=1; return 0; fi
  submit "$key" "$h" GRASS_SET=replay GRASS_TAG=mg GRASS_BATCH_ID="$b" GRASS_SHARDS="$n" \
    GRASS_REPLAY_ARMS="forced:0" GRASS_PLACEMENTS="contig" -- slurm/engine_profile.sbatch
}

once() {
  # the newest claims of the other accounts (docs/status/*.md) before anything is submitted
  if [ "$dry" != 1 ]; then (cd "$repo" && sync_main) || say "git pull failed; continuing with the local copy"; fi
  ACTIVE="$(active_jobs)"; SUBMITTED=""; SUMMARY=""; FULL=0; PROBLEMS=0; STOPPED=0; MOVING=0; LEFT=0
  if [ ! -d "$GRASS_SCRATCH/engine/l40s/SparseSpec/.git" ]; then
    say "No L40S engine build on this account yet."
    if job_active build; then say "The build job is still queued or running. Run this script again when it is done."
    else KINDS=timing submit build 0 -- slurm/engine_build.sbatch; fi
    return 1
  fi

  # step 1: the independent estimate trace of every batch (about 40 minutes each)
  local need_export=0
  for b in $batches; do
    [ -f "results/lengths-est/profiling-batch$(nn "$b").csv" ] && continue
    other_has "est-$b" && continue
    LEFT=1
    if [ -f "$est_dir/profiling-batch$(nn "$b")-16k.parquet" ]; then need_export=1
    elif job_active "est-$b"; then say "running est-$b (estimate trace of batch $b)"; MOVING=1
    else KINDS=sweep submit "est-$b" 0 -- slurm/gen_traces.sbatch profiling --batches "$b" --seed-offset 1 --out "$est_dir"; fi
  done
  if [ "$need_export" = 1 ] && [ "$dry" != 1 ]; then
    # shellcheck disable=SC1091
    ( source "$GRASS_ENV/bin/activate" && python export_lengths.py --traces "$est_dir" --split profiling --out results/lengths-est )
    say "exported estimate tables to results/lengths-est"
  fi

  # step 2 on: the experiments, submitted in order of priority as GPU slots free up
  ENG=""; local ob
  if [ "$mode" = all ] || [ "$mode" = poster ]; then   # poster: batch 0 or 1, both independently and joint, 16 and 32 first
    for ns in 16 32 8 4,2,1; do adaptive_jobs "$pbatch" "$ns" "group joint_adapt"; done
  fi
  if [ "$mode" = gs32 ]; then           # Sydney's account: group-aware scheduling at 32 GPUs for batches 4-9
    for ob in $own; do replay_jobs "$ob" "32"; done
  fi
  if [ "$mode" = verl ]; then           # plain verl for batches 0-3, the largest GPU counts first
    local vn; for vn in 32 16 8 4 2; do for ob in $own; do verl_jobs "$ob" "$vn"; done; done
  fi
  if [ "$mode" = rerun ]; then          # each listed (batch, GPU count) once more, in a new folder ...-r2
    local r; RTAG=-r2                   # (the first result stays; the analysis compares within a job)
    for r in $reruns; do adaptive_jobs "${r%%:*}" "${r#*:}" "rr group joint_adapt"; done
    RTAG=""
  fi
  if [ "$mode" = help ]; then           # Sydney's or Alice's account: Rebecca's batch 9 from the end of her list
    for ob in $own; do
      accest_prep "$ob"
      replay_jobs "$ob" "1,2"; replay_jobs "$ob" "4"; adaptive_jobs "$ob" "4,2,1" "rr group joint_adapt"
      replay_jobs "$ob" "8"; adaptive_jobs "$ob" "8" "rr group joint_adapt"
      adaptive_jobs "$ob" "32" "rr group joint_adapt"
      replay_jobs "$ob" "16"; adaptive_jobs "$ob" "16" "rr group joint_adapt"
    done
  fi
  if [ "$mode" = all ] || [ "$mode" = full ]; then   # then the own batches one at a time, every method, 16 and 32 GPUs first
    for ob in $own; do                  # a later batch only gets the GPU slots the earlier ones leave free
      accest_prep "$ob"
      for tier in 16 32 8 4,2,1; do
        adaptive_jobs "$ob" "$tier" "rr group joint_adapt"
        case "$tier" in 16) replay_jobs "$ob" "16" ;; 8) replay_jobs "$ob" "8" ;; 4,2,1) replay_jobs "$ob" "4 1,2" ;; esac
      done
    done
  fi
  say "finished runs (have/want):$SUMMARY"
  publish
  if [ "$LEFT" = 0 ]; then say "ALL DONE: the $mode run of $who. Tell Sydney."; return 0; fi
  [ "$PROBLEMS" = 1 ] && say "There are problems above that need a person."
  if [ "$STOPPED" = 1 ] && [ "$MOVING" = 0 ] && [ -z "$SUBMITTED" ] && [ "$FULL" = 0 ]; then
    say "Nothing is running and what is left is stopped (STOP above). Tell Sydney."; PROBLEMS=1
  fi
  return 1
}

# One pass at a time per account, across login nodes and clones: two loops of the same account (say
# help and rerun, started in different tmux sessions) would otherwise both see a job missing in squeue
# and both submit it. mkdir is atomic on the shared home file system, where flock is not reliable. A
# lock older than two hours is left over from a pass that was killed and is taken over.
LOCK="$HOME/.grass-teammate-$who.lock"
lock_pass() {
  local i
  for i in $(seq 1 60); do
    if mkdir "$LOCK" 2>/dev/null; then
      echo "$(hostname) $$ $mode $(date '+%Y-%m-%d %H:%M')" > "$LOCK/owner"; return 0
    fi
    if [ -n "$(find "$LOCK" -maxdepth 0 -mmin +120 2>/dev/null)" ]; then
      say "taking over a stale lock: $(cat "$LOCK/owner" 2>/dev/null)"; rm -rf "$LOCK"; continue
    fi
    sleep 10
  done
  say "another pass of $who is still running ($(cat "$LOCK/owner" 2>/dev/null)); skipping this pass"; return 1
}
unlock_pass() { rm -rf "$LOCK"; }
pass() {   # once(), holding this account's lock; returns once()'s status (1 also when the lock was busy)
  [ "$dry" = 1 ] && { once; return; }
  lock_pass || return 1
  trap unlock_pass EXIT; trap 'unlock_pass; exit 130' INT TERM HUP
  local rc=0; once || rc=$?
  unlock_pass; trap - EXIT INT TERM HUP
  return "$rc"
}

PROBLEMS=0
if [ "$dry" != 1 ]; then (cd "$repo" && sync_main) || say "git pull failed; continuing with the local copy"; fi
if [ "$loop" = 1 ]; then
  until pass; do [ "$PROBLEMS" = 1 ] && exit 1; sleep 900; done
else
  pass || { say "Not finished yet. Run the same command again later (or add --loop)."; }
fi
