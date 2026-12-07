#!/usr/bin/env bash
# The shared queue for the final-report runs: one command per account, run inside tmux on an Engaging login node.
#
#   tmux new -s grass        (or: tmux attach -t grass)
#   cd ~/grass && git fetch origin main && git merge --no-edit FETCH_HEAD && bash output/data-analysis/slurm/queue.sh alice --loop
#
# (rebecca / sydney instead of alice; detach with Ctrl-b d, the loop keeps going.)
#
# What it runs (about 285 GPU-hours over the three accounts):
#   1. the 10 new evaluation batches (prompts/evaluation.jsonl, batches 0-9), with every method:
#        prep    the timed trace, an independent estimate trace and its acceptance table, per batch
#        ad-     S3R, adaptive draft length alone, both independently and the joint method (GRASS),
#                per share on one GPU (stage exp of adaptive_test.sbatch, with the unscored warm-up)
#        rp-     draft-length-6 replays: S3R's split, verl's split (SparseSpec as verl runs it) and
#                group-aware scheduling
#        vl-     plain verl: no speculation, verl's split
#      8, 16 and 32 GPUs for all 10 batches first, then 1, 2 and 4.
#   2. extras on the profiling batches: plain verl for batches 0-9 at 2-32 GPUs, SparseSpec with verl's
#      split at 32 GPUs for batches 0-9, the missing batch 9 replays, and the batch 9 rerun at 2 and
#      4 GPUs (S3R hit a slow node there; the rerun stays off that node).
#
# Who runs what: every job is one key (e.g. ad-e3-n16). Each account starts with its own block (Alice
# evaluation batches 0-3, Rebecca 4-7, Sydney 8-9 plus the extras) and then takes the jobs of the
# other blocks that nobody has claimed yet, prep first, then 8-32 GPUs, then 1-4 GPUs.
#
# No job runs twice: before an account submits a job it records "claim <key>" in docs/queue/<name>.claims
# and pushes that to main WITHOUT merging first. Git accepts the push only if nobody pushed since this
# script looked at the claims, so two accounts can never both claim the same key: the one that pushes
# second is refused, takes its claim back, merges, sees the other claim and picks another job. Only a
# job whose claim reached main is submitted. One copy of this script per account (a lock in the home
# directory refuses a second copy).
#
# Robustness:
#   - the loop never stops on an error (git, Slurm, Python); it says what failed and tries again on the
#     next pass, every 15 minutes, until every job is finished on main
#   - a job that times out or is preempted is resubmitted and continues with the runs that are missing
#     (every run writes its .json only when it is finished); after 3 jobs in a row without a new run
#     it stops that key and says so
#   - 32-GPU jobs come in two halves (shares 0-15 and 16-31), each under about 4 hours
#   - GPU monitor files (gpu-<job>.csv) are never committed, so merges cannot clash on them
#   - docs/queue/<name>.heartbeat says when the loop last ran and how many slots it had left idle
#   - a job of this account that has waited in the queue for more than 3 hours, has no results yet, while
#     another account's loop reports idle slots, is cancelled (scancel of that job only) and released
#     ("release <key>"), so the idle account takes it
#   - a finished job whose slowest GPU ran at least 10% slower per step than the others of its arm (30%
#     for whole-prompt splits), or whose adaptive runs were still learning step costs, is run once more
#     as <key>-r2 on another node (sbatch --exclude); the analysis then uses the clean run
#
# It only submits through slurm/submit.sh, and only commits result files and docs/queue/.
#   GRASS_DRY=1   print what it would claim and submit, without git pushes or Slurm submissions
# The evaluation traces are exported with --after-freeze (Sydney's decision of Dec 6; the formal freeze
# of Dec 1 was never done).
set -uo pipefail          # no "set -e": nothing may stop the loop

who="${1:-}"; loop=0; [ "${2:-}" = "--loop" ] && loop=1
case "$who" in alice|rebecca|sydney) ;; *) echo "usage: bash slurm/queue.sh alice|rebecca|sydney [--loop]" >&2; exit 2 ;; esac
block() { case "$1" in alice) echo "0 1 2 3" ;; rebecca) echo "4 5 6 7" ;; sydney) echo "8 9" ;; esac; }
others() { case "$1" in alice) echo "rebecca sydney" ;; rebecca) echo "sydney alice" ;; sydney) echo "alice rebecca" ;; esac; }

here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"       # output/data-analysis
repo="$(cd "$here/../.." && pwd)"
# shellcheck disable=SC1091
source "$repo/scripts/engaging/env.sh"
cd "$here" || exit 2
dry="${GRASS_DRY:-0}"
SLEEP="${GRASS_QUEUE_SLEEP:-900}"
RELEASE_AFTER="${GRASS_RELEASE_AFTER:-10800}"    # 3 hours pending
BEAT_FRESH=5400                                   # a heartbeat younger than 90 minutes counts
MAX_TRIES=3
ADAPT_SHA=3a145d11ae85c2099f7806933756ff57acd6843f   # engine fork of the adaptive draft length runs
qdir="$repo/docs/queue"; claims="$qdir/$who.claims"; beat="$qdir/$who.heartbeat"
state="$GRASS_SCRATCH/queue-$who.jobs"            # <key> <job id> <runs finished at submit>
checked="$GRASS_SCRATCH/queue-$who.checked"       # <key> <verdict of suspect.py>
released="$GRASS_SCRATCH/queue-$who.released"     # <key> <epoch>: not claimed again for 6 hours
mkdir -p "$qdir" "$GRASS_SCRATCH"; touch "$state" "$checked" "$released"

say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
nn() { printf %02d "$1"; }
py() { ( source "$GRASS_ENV/bin/activate" 2>/dev/null; python "$@" ); }

# --- one copy per account ------------------------------------------------------------------------
lock="$HOME/.grass-queue-$who.lock"
lock_take() {
  if mkdir "$lock" 2>/dev/null; then echo "$(hostname) $$ $(date +%s)" > "$lock/owner"; return 0; fi
  local h p t; read -r h p t < "$lock/owner" 2>/dev/null || true
  if [ "$h" = "$(hostname)" ] && [ "$p" = "$$" ]; then return 0; fi
  if [ -n "${t:-}" ] && [ $(( $(date +%s) - t )) -lt 7200 ]; then
    echo "queue.sh for $who is already running (host $h, process $p, last pass $(( ($(date +%s) - t) / 60 )) min ago)."
    echo "Attach to it with tmux attach -t grass (on that login node), or stop it, and start this again."
    return 1
  fi
  say "taking over a stale lock (host ${h:-?}, process ${p:-?})"
  echo "$(hostname) $$ $(date +%s)" > "$lock/owner"
}
lock_refresh() { echo "$(hostname) $$ $(date +%s)" > "$lock/owner" 2>/dev/null || true; }

# --- git: merge main in, push with retries -------------------------------------------------------
sync_main() {   # merge (not rebase): files that running jobs write are left alone
  git -C "$repo" fetch -q origin main 2>/dev/null || { say "git fetch failed (network?); continuing with the local copy"; return 1; }
  git -C "$repo" merge -q --no-edit FETCH_HEAD 2>/dev/null && return 0
  git -C "$repo" merge --abort 2>/dev/null
  git -C "$repo" -c merge.autostash=true merge -q --no-edit FETCH_HEAD 2>/dev/null && return 0
  git -C "$repo" merge --abort 2>/dev/null
  # Two accounts wrote the same file (should not happen): keep main's version; ours stays in our commit.
  if git -C "$repo" -c merge.autostash=true merge -q --no-edit -X theirs FETCH_HEAD 2>/dev/null; then
    say "WARNING: merge conflict with main; kept main's version of the clashing files (our version is in commit $(git -C "$repo" rev-parse --short HEAD^1)). Tell Sydney."
    return 0
  fi
  git -C "$repo" merge --abort 2>/dev/null
  say "could not merge main; trying again on the next pass. git status:"; git -C "$repo" status -sb | head -5
  return 1
}
push_main() {   # push after merging, a few tries (other accounts push too)
  local t
  for t in 1 2 3 4; do
    sync_main && git -C "$repo" push -q origin HEAD:main 2>/dev/null && return 0
    sleep $(( 5 + RANDOM % 20 ))
  done
  say "could not push (the commit stays local, nothing is lost; the next pass tries again)"; return 1
}

# --- keys ------------------------------------------------------------------------------------------
# <family>-<split letter><batch>[-n<GPU counts>][-h1|-h2][-r2], split letter e = evaluation, p = profiling
parse() {
  local k="$1" r; F="${k%%-*}"; r="${k#*-}"; S="${r:0:1}"; r="${r:1}"; B="${r%%-*}"
  NS=""; [[ "$k" == *-n* ]] && { NS="${k#*-n}"; NS="${NS%%-*}"; }
  H=""; [[ "$k" == *-h1* ]] && H=1; [[ "$k" == *-h2* ]] && H=2
  R=""; [[ "$k" == *-r2 ]] && R=-r2
  SPLIT=profiling; [ "$S" = e ] && SPLIT=evaluation
  BB=$(nn "$B")
}
grange() { if [ -n "$H" ]; then G0=$(( (H - 1) * $1 / 2 )); G1=$(( H * $1 / 2 )); else G0=0; G1=$1; fi; }
nmax() { local m=0 n; for n in ${1//,/ }; do [ "$n" -gt "$m" ] && m=$n; done; echo "$m"; }
adir() { echo "results/adaptive_test/$S$BB-n${NS//,/-}${H:+-h$H}$R"; }
rtag() { if [ "$S" = e ]; then echo "mg-eval$R"; else echo "mg$R"; fi; }
rp_pl() {   # placements of the draft-length-6 replays at N GPUs
  if [ "$S" = p ]; then   # as the profiling batches 0-8 had them
    if [ "$1" -ge 8 ]; then echo "rr contig prompt_est groups_est"; else echo "rr contig groups_est groups_bal"; fi
  elif [ "$1" -ge 8 ]; then echo "rr contig prompt_est"; else echo "rr contig groups_est"; fi
}
grp() { if [ "$1" -ge 8 ]; then echo prompt_est; else echo groups_est; fi; }   # group-aware split at N GPUs

expected() {   # <key>: the result files that make the job finished
  parse "$1"; local n g pl d arm
  case "$F" in
    tr)  echo "results/lengths/evaluation-batch$BB.csv" ;;
    est) echo "results/lengths-est/evaluation-batch$BB.csv" ;;
    acc) echo "results/acceptance-est/evaluation-batch$BB.csv" ;;
    ad)  d=$(adir)
         for n in ${NS//,/ }; do
           if [ "$n" = 1 ]; then echo "$d/replay-b$BB-forced-k06.json"; echo "$d/replay-b$BB-forced-k08-a2-8p-x.json"; continue; fi
           grange "$n"
           for ((g = G0; g < G1; g++)); do
             echo "$d/replay-b$BB-forced-k06-n${n}rr-g$g.json"
             for pl in rr "$(grp "$n")" joint_adapt; do echo "$d/replay-b$BB-forced-k08-n$n$pl-g$g-a2-8p-x.json"; done
           done
         done ;;
    rp|vl|ss)
         d="results/engine_timing/l40s-$(rtag)"; arm=k06; [ "$F" = vl ] && arm=full
         for n in ${NS//,/ }; do
           if [ "$n" = 1 ]; then echo "$d/replay-b$BB-forced-$arm.json"; continue; fi
           if [ "$F" = rp ]; then pl=$(rp_pl "$(nmax "$NS")"); else pl=contig; fi
           grange "$n"
           for p in $pl; do for ((g = G0; g < G1; g++)); do echo "$d/replay-b$BB-forced-$arm-n$n$p-g$g.json"; done; done
         done ;;
  esac
}
count() { local f h=0 w=0; while read -r f; do w=$((w + 1)); [ -f "$f" ] && h=$((h + 1)); done < <(expected "$1"); echo "$h $w"; }

ready() {   # <key>: are the inputs of the job on main?
  parse "$1"
  local L="results/lengths/$SPLIT-batch$BB.csv" E="results/lengths-est/$SPLIT-batch$BB.csv" A="results/acceptance-est/$SPLIT-batch$BB.csv"
  case "$F" in
    tr|est) return 0 ;;
    acc)    [ -f "$E" ] ;;
    ad)     [ -f "$L" ] && [ -f "$E" ] && [ -f "$A" ] ;;
    rp)     [ -f "$L" ] && [ -f "$E" ] ;;
    vl|ss)  [ -f "$L" ] ;;
  esac
}

ktime() {   # <key>: time limit of the job
  parse "$1"
  case "$F-$NS" in
    acc-*) echo 01:30:00 ;;
    ad-32) echo 04:30:00 ;;   ad-16) echo 05:00:00 ;;   ad-8) echo 03:30:00 ;;   ad-*) echo 04:00:00 ;;
    rp-32) echo 03:30:00 ;;   rp-16) echo 04:30:00 ;;   rp-8) echo 03:00:00 ;;   rp-*) echo 02:30:00 ;;
    vl-32|ss-32) echo 03:00:00 ;;   vl-16) echo 02:30:00 ;;   vl-8) echo 02:00:00 ;;   vl-*) echo 03:00:00 ;;
    *) echo "" ;;
  esac
}

# --- the list, in this account's order ------------------------------------------------------------
prep_keys()  { local b; for b in $(block "$1"); do echo "tr-e$b est-e$b acc-e$b"; done; }
big_keys()   { local b; for b in $(block "$1"); do
                 echo "ad-e$b-n32-h1 ad-e$b-n32-h2 rp-e$b-n32-h1 rp-e$b-n32-h2 vl-e$b-n32"
                 echo "ad-e$b-n16 rp-e$b-n16 vl-e$b-n16 ad-e$b-n8 rp-e$b-n8 vl-e$b-n8"; done; }
small_keys() { local b; for b in $(block "$1"); do echo "ad-e$b-n4,2,1 rp-e$b-n4 rp-e$b-n1,2 vl-e$b-n4,2,1"; done; }
extra_big()  { local b
               echo "ad-p9-n4,2-r2 rp-p9-n16 rp-p9-n8"         # the batch 9 rerun (Sydney, Dec 6) and batch 9's replays
               for b in 0 1 2 3 4 5 6 7 8 9; do echo "ss-p$b-n32 vl-p$b-n32"; done
               for b in 0 1 2 3 4 5 6 7 8 9; do echo "vl-p$b-n16 vl-p$b-n8"; done; }
extra_small() { local b; echo "rp-p9-n1,2"; for b in 0 1 2 3 4 5 6 7 8 9; do echo "vl-p$b-n4,2"; done; }
order() {
  local a
  for a in "$who" $(others "$who"); do prep_keys "$a"; done
  big_keys "$who"; [ "$who" = sydney ] && extra_big
  for a in $(others "$who"); do big_keys "$a"; done
  [ "$who" = sydney ] || extra_big
  small_keys "$who"; [ "$who" = sydney ] && extra_small
  for a in $(others "$who"); do small_keys "$a"; done
  [ "$who" = sydney ] || extra_small
}
# the batch 9 rerun avoids the node of the slow runs (suspect.py on alice-b09-n4-2-1, n = 2 and 4)
EXCLUDE_FIXED="ad-p9-n4,2-r2=node2903"

# --- claims of all accounts (docs/queue/*.claims, last line per key wins) ---------------------------
load_claims() {
  declare -gA OWNER=(); local a k f
  for f in "$qdir"/*.claims; do
    [ -f "$f" ] || continue
    while read -r k; do
      a=$(basename "$f" .claims)
      if [ -n "${OWNER[$k]:-}" ]; then say "WARNING: $k is claimed by both $a and ${OWNER[$k]}. Tell Sydney."; else OWNER[$k]=$a; fi
    done < <(awk '$1=="claim"{s[$2]=1} $1=="release"{s[$2]=0} END{for (k in s) if (s[k]) print k}' "$f")
  done
}
recently_released() { awk -v k="$1" -v now="$(date +%s)" '$1==k && now-$2 < 21600 {f=1} END{exit !f}' "$released"; }

# --- Slurm ------------------------------------------------------------------------------------------
load_slurm() {   # ACTIVE: "<id> <state> <submit epoch>" of this account's jobs
  local u="${USER:-$(id -un)}" id st sub
  ACTIVE=""; NNORM=0; NPRE=0
  while read -r id st sub part; do
    [ -n "$id" ] || continue
    ACTIVE+="$id $st $(date -d "$sub" +%s 2>/dev/null || date +%s)"$'\n'
    case "$part" in mit_normal_gpu) NNORM=$((NNORM + 1)) ;; mit_preemptable) NPRE=$((NPRE + 1)) ;; esac
  done < <(squeue -u "$u" -h -t pending,running -o '%i %T %V %P' 2>/dev/null)
  FREE=$(( (NNORM < 2 ? 2 - NNORM : 0) + (NPRE < 4 ? 4 - NPRE : 0) ))
}
last_id() { awk -v k="$1" '$1==k{j=$2} END{print j}' "$state"; }
job_line() { local id; id=$(last_id "$1"); [ -n "$id" ] && grep -E "^$id " <<< "$ACTIVE"; }
job_active() { job_line "$1" >/dev/null; }
fruitless() { awk -v k="$1" -v h="$2" '$1==k && NF>=3 && $3==h{n++} END{print n+0}' "$state"; }

# --- suspect runs: one rerun -r2 -----------------------------------------------------------------------
verdict() {   # <key> (finished): OK or RERUN ... | exclude=<nodes>, cached
  local v; v=$(awk -v k="$1" '$1==k{$1=""; v=substr($0,2)} END{print v}' "$checked")
  if [ -n "$v" ]; then echo "$v"; return; fi
  parse "$1"; local d only n out all="" ex=""
  case "$F" in
    ad) d=$(adir); only="" ;;
    rp) d="results/engine_timing/l40s-$(rtag)"; only="-k06-n[0-9]+(rr|contig|prompt_est|groups_est|groups_bal)$" ;;
    vl) d="results/engine_timing/l40s-$(rtag)"; only="-full-n[0-9]+contig$" ;;
    ss) d="results/engine_timing/l40s-$(rtag)"; only="-k06-n[0-9]+contig$" ;;
    *) echo OK; return ;;
  esac
  for n in ${NS//,/ }; do
    [ "$n" -ge 2 ] || continue
    grange "$n"
    out=$(py suspect.py --dir "$d" --batch "$B" --n "$n" --g0 "$G0" --g1 "$G1" ${only:+"--only=$only"} 2>&1) \
      || { say "suspect.py failed for $1 (checked again next pass): $out" >&2; echo OK; return; }
    if [[ "$out" == RERUN* ]]; then all+="n$n: ${out%%|*}; "; ex+=",${out##*exclude=}"; fi
  done
  if [ -n "$all" ]; then v="RERUN $all| exclude=$(tr ',' '\n' <<< "$ex" | grep -v '^$' | sort -u | paste -sd,)"; else v=OK; fi
  echo "$1 $v" >> "$checked"; echo "$v"
}

# --- jobs ---------------------------------------------------------------------------------------------
ENG=""
engine_checkout() {   # the adaptive engine fork at ADAPT_SHA (the shared build is only read)
  local eng="$GRASS_SCRATCH/adaptive-engine/$ADAPT_SHA"
  if [ ! -d "$eng/serve" ] && [ "$dry" != 1 ]; then
    local url; url=$(git -C "$repo" config -f .gitmodules submodule.output/code/SparseSpec.url)
    rm -rf "$eng.tmp"; mkdir -p "$(dirname "$eng")"
    { git clone -q "$url" "$eng.tmp" && git -C "$eng.tmp" checkout -q --detach "$ADAPT_SHA" && mv "$eng.tmp" "$eng"; } \
      || { say "could not get engine commit $ADAPT_SHA from $url" >&2; return 1; }
  fi
  echo "$eng"
}
job_cmd() {   # <key> <exclude>: sets ENVS and CMD
  parse "$1"; local n; ENVS=(GRASS_TIME="$(ktime "$1")" GRASS_JOBNAME="q-$1"); CMD=()
  [ -n "$2" ] && ENVS+=(GRASS_EXCLUDE="$2")
  case "$F" in
    tr)  CMD=(slurm/gen_traces.sbatch evaluation --batches "$B") ;;
    est) CMD=(slurm/gen_traces.sbatch evaluation --batches "$B" --seed-offset 1 --out "$GRASS_SCRATCH/traces-est") ;;
    acc) ENVS+=(GRASS_SET=replay GRASS_TAG=est-eval GRASS_SPLIT=evaluation GRASS_LENGTH_DIR=results/lengths-est
                GRASS_BATCH_ID="$B" GRASS_SHARDS=1 GRASS_COMBOS="forced:6/rr"); CMD=(slurm/engine_profile.sbatch) ;;
    ad)  [ -n "$ENG" ] || ENG=$(engine_checkout) || return 1
         n=$(nmax "$NS"); grange "$n"; mkdir -p "$(adir)"
         ENVS+=(ADAPT_STAGES=exp ADAPT_WARMUP=1 ADAPT_BATCHES="$B" ADAPT_NS="${NS//,/ }" ADAPT_PLACEMENTS="rr group joint_adapt"
                ADAPT_SPLIT="$SPLIT" ADAPT_ENGINE_SRC="$ENG" ADAPT_OUT="$here/$(adir)" ADAPT_REQ="q-${1//,/-}")
         [ -n "$H" ] && ENVS+=(ADAPT_G0="$G0" ADAPT_G1="$G1")
         CMD=(slurm/adaptive_test.sbatch) ;;
    rp|vl|ss)
         local arm=forced:6 pl; [ "$F" = vl ] && arm=forced:0
         if [ "$F" = rp ]; then pl=$(rp_pl "$(nmax "$NS")"); else pl=contig; fi
         ENVS+=(GRASS_SET=replay GRASS_TAG="$(rtag)" GRASS_SPLIT="$SPLIT" GRASS_BATCH_ID="$B" GRASS_SHARDS="${NS//,/ }"
                GRASS_REPLAY_ARMS="$arm" GRASS_PLACEMENTS="$pl")
         [ -n "$H" ] && { grange "$NS"; ENVS+=(GRASS_G0="$G0" GRASS_G1="$G1"); }
         CMD=(slurm/engine_profile.sbatch) ;;
  esac
}
submit() {   # <key> <runs finished now> <exclude>
  job_cmd "$1" "$3" || { PROBLEMS+=" $1"; return 1; }
  local kinds="timing sweep" kind out id; case "$F" in tr|est|acc) kinds="sweep timing" ;; esac
  if [ "$dry" = 1 ]; then say "would submit $1: ${ENVS[*]} slurm/submit.sh <$kinds> ${CMD[*]}"; return 0; fi
  for kind in $kinds; do
    if out=$(env "${ENVS[@]}" slurm/submit.sh "$kind" "${CMD[@]}" 2>&1); then
      id=$(grep -o '[0-9]\+' <<< "$out" | tail -1)
      echo "$1 $id $2" >> "$state"; ACTIVE+="$id PENDING $(date +%s)"$'\n'
      say "submitted $1 as job $id ($kind)"; return 0
    fi
    grep -q refusing <<< "$out" || { say "submit failed for $1: $out"; PROBLEMS+=" $1"; return 1; }
  done
  say "no free slot for $1 after all; it is submitted on a later pass"; return 1
}

finish_prep() {   # login-node steps of this account's prep jobs once their GPU part is done
  local k
  for k in $(order); do
    [ "${OWNER[$k]:-}" = "$who" ] || continue
    parse "$k"; case "$F" in tr|est|acc) ;; *) continue ;; esac
    [ "$(count "$k")" = "1 1" ] && continue
    job_active "$k" && continue
    case "$F" in
      tr|est)
        local src="$GRASS_SCRATCH/traces" out=results/lengths; [ "$F" = est ] && { src="$GRASS_SCRATCH/traces-est"; out=results/lengths-est; }
        [ -f "$src/evaluation-batch$BB-16k.parquet" ] || continue
        [ "$dry" = 1 ] && { say "would export $out/evaluation-batch$BB.csv"; continue; }
        if py export_lengths.py --traces "$src" --split evaluation --after-freeze --out "$out" >/dev/null; then say "exported $out (batch $B)"
        else say "export_lengths.py failed for $k"; PROBLEMS+=" $k"; fi ;;
      acc)
        local js="results/engine_timing/l40s-est-eval/replay-b$BB-forced-k06.json" at="results/acceptance-est/evaluation-batch$BB.csv"
        [ -f "$js" ] || continue
        [ "$dry" = 1 ] && { say "would make $at"; continue; }
        mkdir -p results/acceptance-est
        if py acceptance_table.py "$js" "$at" >/dev/null; then say "made $at"; else rm -f "$at"; say "acceptance_table.py failed for $k"; PROBLEMS+=" $k"; fi ;;
    esac
  done
}

heartbeat_age() {   # <account>: "<seconds since its last pass> <idle slots>"
  local f="$qdir/$1.heartbeat" e i
  [ -f "$f" ] || { echo "999999 0"; return; }
  e=$(sed -n 's/^epoch=//p' "$f"); i=$(sed -n 's/^idle=//p' "$f")
  echo "$(( $(date +%s) - ${e:-0} )) ${i:-0}"
}
release_stale() {   # cancel and release one long-pending job without results, if another account idles
  local a age idle k line id st sub helper=""
  for a in $(others "$who"); do read -r age idle < <(heartbeat_age "$a"); [ "$age" -lt "$BEAT_FRESH" ] && [ "$idle" -gt 0 ] && helper=$a; done
  [ -n "$helper" ] || return 0
  for k in "${MINE[@]}"; do
    line=$(job_line "$k") || continue
    read -r id st sub <<< "$line"
    [ "$st" = PENDING ] && [ $(( $(date +%s) - sub )) -gt "$RELEASE_AFTER" ] || continue
    [ "$(count "$k" | cut -d' ' -f1)" = 0 ] || continue
    parse "$k"; [ "$F" = ad ] && ls "$(adir)"/*.json >/dev/null 2>&1 && continue   # a started job keeps its node's step costs
    if [ "$dry" = 1 ]; then say "would cancel job $id ($k, pending since $(date -d "@$sub" '+%H:%M')) and release it: $helper has idle slots"; return 0; fi
    scancel "$id" 2>/dev/null; sleep 5
    if squeue -h -j "$id" -t pending,running 2>/dev/null | grep -q .; then say "could not cancel job $id ($k); keeping it"; return 0; fi
    echo "release $k $(date '+%Y-%m-%d %H:%M')" >> "$claims"; echo "$k $(date +%s)" >> "$released"
    git -C "$repo" add "$claims" && git -C "$repo" commit -q -m "queue: $who releases $k (pending over 3 h, $helper idle)" && push_main
    say "released $k: job $id waited over 3 hours and $helper's account has idle slots"
    return 0
  done
}

claim_and_submit() {   # fill this account's free slots
  local attempt k h w ex picks claimsnew
  for attempt in 1 2 3; do
    picks=(); claimsnew=()
    local slots=$FREE
    # 1) own claims that are not finished and not in Slurm (timed out, preempted, not yet submitted)
    # 2) unclaimed jobs, in this account's order
    for pass in own new; do
      for k in "${ORDER[@]}"; do
        [ "$slots" -gt 0 ] || break 2
        [[ " ${picks[*]-} " == *" $k "* ]] && continue
        read -r h w < <(count "$k"); [ "$h" -ge "$w" ] && continue
        if [ "$pass" = own ]; then [ "${OWNER[$k]:-}" = "$who" ] || continue
        else [ -z "${OWNER[$k]:-}" ] || continue; recently_released "$k" && continue; fi
        job_active "$k" && continue
        ready "$k" || continue
        parse "$k"
        if [ "$pass" = own ] && [ "$F" = tr ] && [ -f "$GRASS_SCRATCH/traces/evaluation-batch$BB-16k.parquet" ]; then continue; fi
        if [ "$pass" = own ] && [ "$F" = est ] && [ -f "$GRASS_SCRATCH/traces-est/evaluation-batch$BB-16k.parquet" ]; then continue; fi
        if [ "$pass" = own ] && [ "$F" = acc ] && [ -f "results/engine_timing/l40s-est-eval/replay-b$BB-forced-k06.json" ]; then continue; fi
        if [ "$(fruitless "$k" "$h")" -ge "$MAX_TRIES" ]; then STOPPED+=" $k"; continue; fi
        picks+=("$k"); slots=$((slots - 1)); [ "$pass" = new ] && claimsnew+=("$k")
      done
    done
    [ "${#picks[@]}" -gt 0 ] || return 0
    if [ "${#claimsnew[@]}" -gt 0 ]; then
      if [ "$dry" = 1 ]; then say "would claim ${claimsnew[*]}"
      else
        local before; before=$(git -C "$repo" rev-parse HEAD); cp "$claims" "$claims.bak" 2>/dev/null || : > "$claims.bak"
        for k in "${claimsnew[@]}"; do echo "claim $k $(date '+%Y-%m-%d %H:%M')" >> "$claims"; done
        git -C "$repo" add "$claims" && git -C "$repo" commit -q -m "queue: $who claims ${claimsnew[*]}"
        # the push that makes the claim: no merge before it, so it only lands if nobody pushed meanwhile
        if ! git -C "$repo" push -q origin HEAD:main 2>/dev/null; then
          # take the claim back: the commit, and the lines in the file (which may be new and untracked)
          git -C "$repo" reset -q --soft "$before"; git -C "$repo" reset -q -- "$claims" 2>/dev/null; mv "$claims.bak" "$claims"
          [ -s "$claims" ] || { rm -f "$claims"; git -C "$repo" cat-file -e "HEAD:docs/queue/$who.claims" 2>/dev/null && git -C "$repo" checkout -q -- "$claims"; }
          say "another account pushed first; looking at the claims again"
          sleep $(( 3 + RANDOM % 15 )); sync_main; load_claims; continue
        fi
        rm -f "$claims.bak"; say "claimed ${claimsnew[*]}"
        for k in "${claimsnew[@]}"; do OWNER[$k]=$who; done
      fi
    fi
    for k in "${picks[@]}"; do
      read -r h w < <(count "$k")
      ex=""; [[ "$k" == *-r2 ]] && ex=$(rerun_exclude "$k")
      submit "$k" "$h" "$ex" && SUBMITTED+=" $k" && FREE=$((FREE - 1))
    done
    return 0
  done
  say "could not claim this pass (main kept moving); trying again on the next pass"
}
rerun_exclude() {   # <key>-r2: the nodes the original's verdict names
  local base="${1%-r2}" fixed v
  for fixed in $EXCLUDE_FIXED; do [ "${fixed%%=*}" = "$1" ] && { echo "${fixed#*=}"; return; }; done
  v=$(verdict "$base"); [[ "$v" == *exclude=* ]] && echo "${v##*exclude=}"
}

# --- one pass ---------------------------------------------------------------------------------------
publish() {
  [ "$dry" = 1 ] && return 0
  local p
  for p in results/lengths results/lengths-est results/acceptance-est results/engine_timing/l40s-mg-eval* \
           results/engine_timing/l40s-est-eval results/engine_timing/l40s-mg results/engine_timing/l40s-mg-r2 \
           results/adaptive_test/[ep][0-9][0-9]-*; do
    [ -e "$p" ] && git -C "$here" add "$p" 2>/dev/null
  done
  git -C "$repo" diff --cached --name-only | grep -E '/gpu-[0-9]+\.csv$' | xargs -r git -C "$repo" reset -q --   # never the GPU monitor files
  git -C "$repo" add "$beat" "$claims" 2>/dev/null
  git -C "$repo" diff --cached --quiet && return 0
  git -C "$repo" commit -q -m "queue: results ($who)" && push_main && say "pushed results to main"
}
drop_unpushed_claims() {   # claims of this account that never reached main (a push that hung or was cut off) do not count
  local main_v; main_v=$(git -C "$repo" show "origin/main:docs/queue/$who.claims" 2>/dev/null)
  [ -f "$claims" ] || return 0
  [ "$(cat "$claims")" = "$main_v" ] && return 0
  say "dropping $(grep -cvxF -f <(printf '%s\n' "$main_v") "$claims") claim line(s) of $who that never reached main"
  if [ -n "$main_v" ]; then printf '%s\n' "$main_v" > "$claims"; else rm -f "$claims"; fi
  git -C "$repo" add -A "$claims" 2>/dev/null; git -C "$repo" commit -q -m "queue: drop $who's claims that never reached main" 2>/dev/null || true
}
once() {
  lock_refresh
  [ "$dry" = 1 ] || { sync_main && drop_unpushed_claims; }
  load_claims; load_slurm
  SUBMITTED=""; PROBLEMS=""; STOPPED=""
  if [ ! -d "$GRASS_SCRATCH/engine/l40s/SparseSpec/.git" ]; then say "No L40S engine build on this account (slurm/engine_build.sbatch). Tell Sydney."; return 1; fi
  # the list, with each suspect finished job's rerun right after it
  ORDER=(); MINE=(); local k h w left=0 done_n=0 total=0 v
  for k in $(order); do
    ORDER+=("$k"); read -r h w < <(count "$k"); total=$((total + 1))
    [ "${OWNER[$k]:-}" = "$who" ] && MINE+=("$k")
    if [ "$h" -ge "$w" ]; then
      done_n=$((done_n + 1))
      if [[ "$k" != *-r2 ]] && [[ "$k" == ad-* || "$k" == rp-* || "$k" == vl-* || "$k" == ss-* ]]; then
        v=$(verdict "$k")
        if [[ "$v" == RERUN* ]]; then
          ORDER+=("$k-r2"); total=$((total + 1)); [ "${OWNER[$k-r2]:-}" = "$who" ] && MINE+=("$k-r2")
          read -r h w < <(count "$k-r2"); if [ "$h" -ge "$w" ]; then done_n=$((done_n + 1)); else left=1; fi
          grep -q "^$k-r2 " "$state" || [ "${OWNER[$k-r2]:-}" ] || say "suspect: $k ($v); queued $k-r2"
        fi
      fi
    else left=1; fi
  done
  finish_prep
  release_stale
  [ "$FREE" -gt 0 ] && claim_and_submit
  local running=0 pending=0
  running=$(grep -c ' RUNNING ' <<< "$ACTIVE"); pending=$(grep -c ' PENDING ' <<< "$ACTIVE")
  # the heartbeat: written when something changed, and at least every 40 minutes (other accounts read idle=)
  local body age idle0; body=$(printf 'idle=%s\nrunning=%s\npending=%s\nfinished_keys=%s\nstopped=%s\nproblems=%s' \
    "$FREE" "$running" "$pending" "$done_n/$total" "${STOPPED# }" "${PROBLEMS# }")
  read -r age idle0 < <(heartbeat_age "$who")
  if [ "$body" != "$(grep -vE '^(epoch|time)=' "$beat" 2>/dev/null)" ] || [ "$age" -gt 2400 ]; then
    { echo "epoch=$(date +%s)"; echo "time=$(date '+%Y-%m-%d %H:%M %Z')"; echo "$body"; } > "$beat"
  fi
  publish
  say "finished $done_n of $total jobs on main; this account: $running running, $pending pending, $FREE slots idle${SUBMITTED:+; submitted$SUBMITTED}"
  [ -n "$STOPPED" ] && say "STOPPED (3 jobs in a row without a new run; send Sydney the newest logs/q-<key>-*.out):$STOPPED"
  [ -n "$PROBLEMS" ] && say "problems (retried next pass):$PROBLEMS"
  if [ "$left" = 0 ]; then say "ALL DONE: every job of the shared queue is finished on main. Tell Sydney."; return 0; fi
  return 1
}

[ "${QUEUE_SOURCE_ONLY:-0}" = 1 ] && return 0   # tests: the functions only
lock_take || exit 1
# git must never wait for a passphrase or password: a loop that hangs at a prompt never pushes its claims
export GIT_TERMINAL_PROMPT=0 GIT_SSH_COMMAND="${GIT_SSH_COMMAND:-ssh -o BatchMode=yes}"
if [ "$dry" != 1 ] && ! git -C "$repo" ls-remote -q origin HEAD >/dev/null 2>&1; then
  echo "git cannot reach GitHub without asking for a passphrase or password. Load your key once in this tmux window,"
  echo "  eval \"\$(ssh-agent -s)\" && ssh-add ~/.ssh/<your GitHub key>"
  echo "then start this command again."
  rmdir "$lock" 2>/dev/null; rm -f "$lock/owner"; rmdir "$lock" 2>/dev/null; exit 1
fi
trap 'rmdir "$lock" 2>/dev/null; rm -f "$lock/owner"; rmdir "$lock" 2>/dev/null' EXIT
if [ "$loop" = 1 ]; then
  until once; do sleep "$SLEEP"; done
else
  once || say "Not finished yet. Run the same command again (best with --loop inside tmux)."
fi
