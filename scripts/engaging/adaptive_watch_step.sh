#!/usr/bin/env bash
# One round of the adaptive-draft-length test watcher (scripts/engaging/adaptive_watch.sh runs it once
# a minute from its own copy of the repository, after pulling the branch).
#
# Request file: output/data-analysis/slurm/adaptive_request.env, shell variables:
#   REQ_ID        a new number for every test to submit (a number seen before is not submitted again)
#   ENGINE_SHA    commit of the engine fork to run (fetched into scratch, apart from the shared build)
#   SBATCH_ARGS   partition and time, e.g. "-p mit_normal_gpu -t 02:00:00"
#   JOB_ENV       settings for slurm/adaptive_test.sbatch, e.g. "ADAPT_SHARDS=32 ADAPT_SHARES='0 1'". The job
#                 writes its small result files to $WATCH_ROOT/results/req-<REQ_ID>/ (ADAPT_OUT).
#   REQ_LIST      optional: several request ids at once, "6 7 8"; request <id> uses SBATCH_ARGS_<id> and
#                 JOB_ENV_<id> where set, otherwise SBATCH_ARGS and JOB_ENV
#   RELEASE_JOBS  optional: job ids of the other experiments that were held for the test. `scontrol release`
#                 is run on them once: with RELEASE_NOW=1 as soon as no test job is left, otherwise
#                 RELEASE_IDLE_MIN minutes after the last test job ended
# At most MAX_SUBMITS test jobs are ever submitted by one watcher. Nothing is cancelled or deleted.
set -u
MAX_SUBMITS=40
root="$WATCH_ROOT"; state="$root/state"; clone="$WATCH_CLONE"
da="$clone/output/data-analysis"
out="$da/results/adaptive_test"
mkdir -p "$out" "$state" "$root/logs"
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

REQ_ID=""; REQ_LIST=""; ENGINE_SHA=""; SBATCH_ARGS=""; JOB_ENV=""; RELEASE_JOBS=""; RELEASE_NOW=0; RELEASE_IDLE_MIN=""
req="$da/slurm/adaptive_request.env"
# shellcheck disable=SC1090
[ -f "$req" ] && source "$req"

# --- submit new requests ------------------------------------------------------------------------------
# REQ_LIST="6 7 8" submits several jobs from one request file; request <id> takes SBATCH_ARGS_<id> and
# JOB_ENV_<id> where they are set, otherwise SBATCH_ARGS and JOB_ENV. Without REQ_LIST: the one REQ_ID.
for rid in ${REQ_LIST:-$REQ_ID}; do
  [ -e "$state/req-$rid.job" ] || [ -e "$state/req-$rid.failed" ] && continue
  v="SBATCH_ARGS_$rid"; sargs="${!v:-$SBATCH_ARGS}"
  v="JOB_ENV_$rid"; jenv="${!v:-$JOB_ENV}"
  n=$(ls "$state" | grep -c '^req-.*\.job$')
  if [ "$n" -ge "$MAX_SUBMITS" ]; then
    say "request $rid not submitted: $n jobs already submitted (limit $MAX_SUBMITS)"
    touch "$state/req-$rid.failed"
    continue
  fi
  eng="$root/engine/$ENGINE_SHA"
  if [ ! -d "$eng/.git" ]; then
    url="$(git -C "$clone" config -f .gitmodules submodule.output/code/SparseSpec.url)"
    mkdir -p "$root/engine"
    rm -rf "$eng.tmp"
    git clone -q "$url" "$eng.tmp" && git -C "$eng.tmp" checkout -q --detach "$ENGINE_SHA" && mv "$eng.tmp" "$eng"
  fi
  if [ "$(git -C "$eng" rev-parse HEAD 2>/dev/null)" != "$ENGINE_SHA" ]; then
    say "request $rid: could not get engine commit $ENGINE_SHA"
    mv "$eng.tmp" "$eng.broken-$(date +%s)" 2>/dev/null
    echo "engine commit $ENGINE_SHA not found" > "$state/req-$rid.failed"
    continue
  fi
  # shellcheck disable=SC2086
  jid=$(cd "$da" && eval "env ADAPT_ENGINE_SRC='$eng' ADAPT_REQ='$rid' ADAPT_OUT='$root/results/req-$rid' $jenv \
        sbatch --parsable $sargs -o '$root/logs/adaptive-test-%j.out' slurm/adaptive_test.sbatch" 2>"$state/sbatch.err")
  jid="${jid%%;*}"
  if [[ "$jid" =~ ^[0-9]+$ ]]; then
    echo "$jid" > "$state/req-$rid.job"
    say "request $rid submitted as job $jid (engine $ENGINE_SHA): $jenv"
  else
    say "request $rid: sbatch failed: $(cat "$state/sbatch.err")"
    cp "$state/sbatch.err" "$state/req-$rid.failed"
  fi
done

# --- follow the test jobs ----------------------------------------------------------------------------
# "body" holds job states without running times, so that it changes only when something happened.
active=0
body="$state/status.body.new"
{
  echo "watcher on $(cat "$root/host" 2>/dev/null), account $USER"
  echo "request file: requests ${REQ_LIST:-${REQ_ID:-none}} ENGINE_SHA=${ENGINE_SHA:-none}"
  for f in "$state"/req-*.failed; do
    [ -e "$f" ] || continue
    echo "$(basename "$f" .failed): NOT SUBMITTED: $(head -c 400 "$f")"
  done
  for f in "$state"/req-*.job; do
    [ -e "$f" ] || continue
    id="$(basename "$f" .job)"; jid="$(cat "$f")"
    if [ ! -e "$state/$id.done" ]; then
      line="$(squeue -h -j "$jid" -o '%T %R' 2>/dev/null)"
      if [ -n "$line" ]; then
        active=$((active + 1))
        echo "$id: job $jid $line"
      else
        fin="$(sacct -X -n -j "$jid" -o State,Elapsed,ExitCode 2>/dev/null | head -1 | xargs)"
        case "$fin" in
          ""|PENDING*|RUNNING*|REQUEUED*) active=$((active + 1)); echo "$id: job $jid between states" ;;
          *) echo "$fin" > "$state/$id.done"; date +%s > "$state/last_active" ;;
        esac
      fi
    fi
    [ -e "$state/$id.done" ] && echo "$id: job $jid finished: $(cat "$state/$id.done")"
    # the end of the job's log and its result files (the job writes them to scratch), copied every
    # 5 minutes while it runs and once more at the end
    log="$root/logs/adaptive-test-$jid.out"
    if [ ! -e "$state/$id.copied" ] && { [ -e "$state/$id.done" ] || [ $((WATCH_LOOP % 5)) -eq 0 ]; }; then
      if [ -f "$log" ]; then
        grep -a -E "^==|Traceback|Error|FAILED|Killed|CANCELLED" "$log" | tail -n 200 > "$out/$id-job$jid.marks.txt"
        tail -c 60000 "$log" > "$out/$id-job$jid.log"
      fi
      [ -d "$root/results/$id" ] && mkdir -p "$out/$id" && cp -r "$root/results/$id/." "$out/$id/"
      [ -e "$state/$id.done" ] && touch "$state/$id.copied"
    fi
  done
  # --- release the jobs that were held for the test, once the test is over --------------------------
  # RELEASE_NOW=1: as soon as no test job is left. Otherwise RELEASE_IDLE_MIN minutes after the last test
  # job ended without a new request, so that the held jobs are not forgotten if nobody says so.
  [ "$active" -gt 0 ] && date +%s > "$state/last_active"
  if [ -n "$RELEASE_JOBS" ] && [ "$active" -eq 0 ] && [ ! -e "$state/release-done" ] && ls "$state"/req-*.done >/dev/null 2>&1; then
    idle=$(( ( $(date +%s) - $(cat "$state/last_active" 2>/dev/null || date +%s) ) / 60 ))
    if [ "${RELEASE_NOW:-0}" = 1 ] || [ "$idle" -ge "${RELEASE_IDLE_MIN:-100000}" ]; then
      # shellcheck disable=SC2086
      scontrol release $RELEASE_JOBS > "$state/release-done" 2>&1
      echo "exit $? (jobs $RELEASE_JOBS, $idle minutes after the last test job)" >> "$state/release-done"
    else
      echo "held jobs ($RELEASE_JOBS) will be released on RELEASE_NOW=1 or after ${RELEASE_IDLE_MIN:-no limit} idle minutes (now $((idle / 10 * 10))+)"
    fi
  fi
  for f in "$state"/release-*; do
    [ -e "$f" ] || continue
    echo "$(basename "$f"): scontrol release ran: $(tr '\n' ' ' < "$f" | head -c 300)"
  done
  echo "--- all jobs of this account (id partition name state reason) ---"
  squeue -u "$USER" -h -o '%i %P %j %T %R' 2>/dev/null | sort
} > "$body"
if ! cmp -s "$body" "$state/status.body" || { [ "$active" -gt 0 ] && [ $((WATCH_LOOP % 10)) -eq 0 ]; }; then
  cp "$body" "$state/status.body"
  { echo "written $(date '+%Y-%m-%d %H:%M:%S %Z')"; cat "$body"
    echo "--- running times (id elapsed limit) ---"; squeue -u "$USER" -h -o '%i %M %l' 2>/dev/null | sort; } > "$out/status.txt"
fi

# --- commit and push what changed -------------------------------------------------------------------
cd "$clone" || exit 1
git add -A output/data-analysis/results/adaptive_test >/dev/null 2>&1
if ! git diff --cached --quiet; then
  git commit -q -m "Adaptive draft length test: status and results from Engaging (watcher)" || exit 1
fi
if [ -n "$(git log --oneline "origin/$(git rev-parse --abbrev-ref HEAD)..HEAD" 2>/dev/null)" ]; then
  git push -q origin HEAD || { git pull -q --rebase --autostash origin "$(git rev-parse --abbrev-ref HEAD)" && git push -q origin HEAD; } \
    || say "push failed; will try again"
fi
exit 0
