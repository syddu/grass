#!/usr/bin/env bash
# Run every GPU experiment of the paper on a Slurm cluster, one account, and leave the results in
# output/data-analysis/results/. Usually started through ../../../reproduce.sh --gpu.
#
#   bash slurm/run_all.sh            one pass: submit what is ready and missing, then exit
#   bash slurm/run_all.sh --loop     repeat every 15 minutes until everything is finished (run it in tmux)
#
# What it runs: the 10 held-out evaluation batches (prompts/evaluation.jsonl, batches 0-9; "batches
# 10-19" in the paper), each at 1, 2, 4, 8, 16 and 32 GPUs, with every method:
#   tr-/est-/acc-  prep: the timed trace, an independent length-estimate trace and its acceptance table
#   ad-   S3R (draft 6, answers dealt to GPUs in turn), adaptive draft length, both optimizations
#         independently, and GRASS (joint), per GPU share on one GPU each, in the same job
#   rp-   draft-length-6 replays: S3R's split, verl's split, and group-aware scheduling
#   vl-   plain verl: no speculation, verl's split
# A run on N GPUs is replayed as N single-GPU jobs (one per GPU share); the rollout time is the slowest
# share. That is why one L40S per job is enough. About 250 GPU-hours on L40S in total.
#
# Every job is one key (e.g. ad-e3-n16). A key is finished when all its result files exist, so the
# script can be stopped and started again at any time; a job that times out or is preempted is
# resubmitted and continues with the runs that are missing. After 3 jobs in a row without a new run a
# key is stopped and reported. A finished job whose slowest GPU ran at least 10% slower per step than
# the others (a slow node), or whose adaptive runs were still learning step costs, is run once more as
# <key>-r2 on other nodes; the analysis then uses the clean run.
#
# Needs: scripts/cluster/env.sh settings (GRASS_SCRATCH), the stock vLLM environment
# (scripts/cluster/setup_vllm_env.sh) and the engine built for the GPU (slurm/engine_build.sbatch);
# reproduce.sh --gpu does all of that. Slurm settings (partitions, limits, account) are the
# GRASS_* variables described in slurm/submit.sh.
#   GRASS_DRY=1   print what it would submit, without submitting anything
set -uo pipefail          # no "set -e": nothing may stop the loop

loop=0; [ "${1:-}" = "--loop" ] && loop=1
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"       # output/data-analysis
repo="$(cd "$here/../.." && pwd)"
# shellcheck disable=SC1091
source "$repo/scripts/cluster/env.sh"
cd "$here" || exit 2
dry="${GRASS_DRY:-0}"
SLEEP="${GRASS_QUEUE_SLEEP:-900}"
MAX_TRIES=3
ADAPT_SHA=3a145d11ae85c2099f7806933756ff57acd6843f   # engine fork commit of the adaptive draft length runs
state="$GRASS_SCRATCH/run_all.jobs"            # <key> <job id> <runs finished at submit>
checked="$GRASS_SCRATCH/run_all.checked"       # <key> <verdict of suspect.py>
mkdir -p "$GRASS_SCRATCH"; touch "$state" "$checked"

say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
nn() { printf %02d "$1"; }
py() { ( source "$GRASS_ENV/bin/activate" 2>/dev/null; python "$@" ); }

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


# --- the list ---------------------------------------------------------------------------------------
BATCHES="${GRASS_BATCHES:-0 1 2 3 4 5 6 7 8 9}"
order() {
  local b
  for b in $BATCHES; do echo "tr-e$b est-e$b acc-e$b"; done
  for b in $BATCHES; do
    echo "ad-e$b-n32-h1 ad-e$b-n32-h2 rp-e$b-n32-h1 rp-e$b-n32-h2 vl-e$b-n32"
    echo "ad-e$b-n16 rp-e$b-n16 vl-e$b-n16 ad-e$b-n8 rp-e$b-n8 vl-e$b-n8"
  done
  for b in $BATCHES; do echo "ad-e$b-n4,2,1 rp-e$b-n4 rp-e$b-n1,2 vl-e$b-n4,2,1"; done
}

# --- Slurm ------------------------------------------------------------------------------------------
load_slurm() {   # ACTIVE: "<id> <state> <submit epoch>" of this account's jobs; FREE: open job slots
  local u="${USER:-$(id -un)}" id st sub name nt=0 ns=0
  ACTIVE=""
  while read -r id st sub name; do
    [ -n "$id" ] || continue
    ACTIVE+="$id $st $(date -d "$sub" +%s 2>/dev/null || date +%s)"$'\n'
    case "$name" in *@timing) nt=$((nt + 1)) ;; *@sweep) ns=$((ns + 1)) ;; esac
  done < <(squeue -u "$u" -h -t pending,running -o '%i %T %V %j' 2>/dev/null)
  local mt="${GRASS_MAX_TIMING:-2}" ms="${GRASS_MAX_SWEEP:-4}"
  FREE=$(( (nt < mt ? mt - nt : 0) + (ns < ms ? ms - ns : 0) ))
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
    :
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

rerun_exclude() {   # <key>-r2: the nodes the original's verdict names
  local v; v=$(verdict "${1%-r2}"); [[ "$v" == *exclude=* ]] && echo "${v##*exclude=}"
}

pick_and_submit() {   # fill the free slots with keys that are ready, not finished and not in Slurm
  local k h w ex slots=$FREE
  for k in "${ORDER[@]}"; do
    [ "$slots" -gt 0 ] || return 0
    read -r h w < <(count "$k"); [ "$h" -ge "$w" ] && continue
    job_active "$k" && continue
    ready "$k" || continue
    parse "$k"
    case "$F" in
      tr)  [ -f "$GRASS_SCRATCH/traces/evaluation-batch$BB-16k.parquet" ] && continue ;;
      est) [ -f "$GRASS_SCRATCH/traces-est/evaluation-batch$BB-16k.parquet" ] && continue ;;
      acc) [ -f "results/engine_timing/l40s-est-eval/replay-b$BB-forced-k06.json" ] && continue ;;
    esac
    if [ "$(fruitless "$k" "$h")" -ge "$MAX_TRIES" ]; then STOPPED+=" $k"; continue; fi
    ex=""; [[ "$k" == *-r2 ]] && ex=$(rerun_exclude "$k")
    submit "$k" "$h" "$ex" && SUBMITTED+=" $k" && slots=$((slots - 1))
  done
}

# --- one pass ---------------------------------------------------------------------------------------
once() {
  load_slurm
  SUBMITTED=""; PROBLEMS=""; STOPPED=""
  if [ ! -d "$GRASS_SCRATCH/engine/l40s/SparseSpec/.git" ]; then
    say "No L40S engine build in \$GRASS_SCRATCH/engine/l40s (submit slurm/engine_build.sbatch first)."; return 1
  fi
  ORDER=(); local k h w left=0 done_n=0 total=0 v
  for k in $(order); do
    ORDER+=("$k"); read -r h w < <(count "$k"); total=$((total + 1))
    if [ "$h" -ge "$w" ]; then
      done_n=$((done_n + 1))
      if [[ "$k" == ad-* || "$k" == rp-* || "$k" == vl-* ]]; then
        v=$(verdict "$k")
        if [[ "$v" == RERUN* ]]; then
          ORDER+=("$k-r2"); total=$((total + 1))
          read -r h w < <(count "$k-r2"); if [ "$h" -ge "$w" ]; then done_n=$((done_n + 1)); else left=1; fi
        fi
      fi
    else left=1; fi
  done
  finish_prep
  [ "$FREE" -gt 0 ] && pick_and_submit
  local running pending
  running=$(grep -c ' RUNNING ' <<< "$ACTIVE"); pending=$(grep -c ' PENDING ' <<< "$ACTIVE")
  say "finished $done_n of $total jobs; $running running, $pending pending${SUBMITTED:+; submitted$SUBMITTED}"
  [ -n "$STOPPED" ] && say "STOPPED (3 jobs in a row without a new run; see the newest logs/q-<key>-*.out):$STOPPED"
  [ -n "$PROBLEMS" ] && say "problems (retried next pass):$PROBLEMS"
  if [ "$left" = 0 ]; then say "ALL DONE: every experiment is finished."; return 0; fi
  return 1
}

[ "${QUEUE_SOURCE_ONLY:-0}" = 1 ] && return 0   # tests: the functions only
if [ "$loop" = 1 ]; then
  until once; do sleep "$SLEEP"; done
else
  once || { say "Not finished yet. Run the same command again (best with --loop inside tmux)."; exit 1; }
fi
