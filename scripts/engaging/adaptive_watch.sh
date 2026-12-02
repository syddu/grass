#!/usr/bin/env bash
# Watcher for the quick GPU test of adaptive draft length. Started once by hand, inside tmux, on an
# Engaging login node; it keeps running after the laptop is closed.
#
# What it does, once a minute, for at most 36 hours:
#   1. updates its own copy of this repository (branch claude/project-thread-knic26) in scratch,
#      never ~/grass, so the jobs and checkouts of other work are not touched;
#   2. runs scripts/engaging/adaptive_watch_step.sh from that copy. The step submits the test job
#      named in output/data-analysis/slurm/adaptive_request.env (slurm/adaptive_test.sbatch only),
#      follows it, and commits status, the job's log and its small result files back to the branch.
# It never cancels a job and never deletes files. Stop it with:  tmux kill-session -t grasswatch
set -u
BRANCH="claude/project-thread-knic26"
export GRASS_SCRATCH="${GRASS_SCRATCH:-$HOME/orcd/scratch/grass}"
export WATCH_ROOT="$GRASS_SCRATCH/adaptive-watch"
export WATCH_CLONE="$WATCH_ROOT/grass"
mkdir -p "$WATCH_ROOT/state" "$WATCH_ROOT/logs"
exec > >(tee -a "$WATCH_ROOT/watch.log") 2>&1
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

# Only one watcher per account.
exec 9>"$WATCH_ROOT/lock"
flock -n 9 || { say "another watcher is already running on $(cat "$WATCH_ROOT/host" 2>/dev/null); nothing to do"; exit 0; }
hostname > "$WATCH_ROOT/host"

# --- can this account reach the repository without the laptop? --------------------------------------
# If git only works through the laptop's forwarded SSH agent, pushes stop when the laptop is closed.
# So every git call below runs without the agent whenever that works.
url="$(git -C "$HOME/grass" remote get-url origin)"
export GIT_TERMINAL_PROMPT=0
export GIT_SSH_COMMAND="ssh -o BatchMode=yes -o ConnectTimeout=20"
if env -u SSH_AUTH_SOCK git ls-remote "$url" "$BRANCH" >/dev/null 2>&1; then
  unset SSH_AUTH_SOCK
  say "git access works without the laptop"
elif git ls-remote "$url" "$BRANCH" >/dev/null 2>&1; then
  say "WARNING: git access needs the laptop's SSH agent. KEEP THE LAPTOP ON, or the test cannot be started."
else
  say "ERROR: cannot reach $url from this account. Nothing started."; exit 1
fi

if [ ! -d "$WATCH_CLONE/.git" ]; then
  git clone -q --branch "$BRANCH" "$url" "$WATCH_CLONE" || { say "ERROR: clone failed"; exit 1; }
fi
cd "$WATCH_CLONE" || exit 1
git config user.name  "$(git -C "$HOME/grass" config user.name  || echo "$USER")"
git config user.email "$(git -C "$HOME/grass" config user.email || echo "$USER@mit.edu")"

say "WATCHER IS RUNNING on $(hostname) as $USER. You can close the laptop now."
end=$(( $(date +%s) + 36 * 3600 ))
export WATCH_LOOP=0
fails=0
while [ "$(date +%s)" -lt "$end" ]; do
  WATCH_LOOP=$((WATCH_LOOP + 1))
  if git pull -q --rebase --autostash origin "$BRANCH"; then
    fails=0
    bash scripts/engaging/adaptive_watch_step.sh || say "step failed (exit $?)"
  else
    git rebase --abort 2>/dev/null
    fails=$((fails + 1))
    say "pull failed ($fails in a row); trying again in a minute"
    # This copy holds nothing of its own (results live in scratch and are copied in again), so after
    # five failures in a row it is set back to the branch as it is on GitHub.
    if [ "$fails" -ge 5 ] && git fetch -q origin "$BRANCH"; then
      git reset -q --hard FETCH_HEAD && rm -f "$WATCH_ROOT"/state/*.copied "$WATCH_ROOT/state/status.body" && fails=0
      say "copy set back to the branch"
    fi
  fi
  [ -f "$WATCH_ROOT/state/stop" ] && { say "stop requested"; break; }
  sleep 60
done
say "watcher ended"
