#!/usr/bin/env bash
#SBATCH -J grass-adaptive-test
#SBATCH -G l40s:1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 03:00:00
# Quick GPU test of adaptive draft length with the fallback to direct decoding (engine fork,
# serve/scheduler/adaptive_draft.py). Submitted by the watcher (scripts/engaging/adaptive_watch.sh), which sets
#   ADAPT_ENGINE_SRC  a checkout of the engine fork at the commit under test. It is put first on the Python
#                     path; the shared build in $GRASS_ENGINE_SRC (conda environment, FlashInfer, kernels) is
#                     used as it is and is not touched, so jobs that run at the same time are not affected.
#   ADAPT_OUT         directory for the small result files (the watcher commits them)
# and optionally
#   ADAPT_BATCH=0  ADAPT_SHARDS=32  ADAPT_SHARES="0 1 2 3"   which shares of which split are replayed
#   ADAPT_STAGES="check speed"                               what to run (check, speed, speed2, exp)
#   ADAPT_BATCHES="0 1 2 3"  ADAPT_NS="4"                    stage exp: batches and GPU counts (all shares)
#
# check  16 requests x 512 tokens at temperature 0 (greedy), where speculation must give the same text as
#        direct decoding up to rounding: direct decoding, S3R (draft 6), adaptive with a forced pattern that
#        goes through every switch (direct step, short and long drafts, back and forth), and the engine
#        built for drafts up to 8 but drafting 6. adaptive_test_report.py compares the token ids, and uses
#        the logit lead of every token of direct decoding to tell a rounding tie from a wrong token.
#        A failed check is reported (exit 5 at the end) but does not stop the speed runs unless
#        ADAPT_STOP_ON_CHECK=1.
# speed  the shares ADAPT_SHARES of profiling batch ADAPT_BATCH split over ADAPT_SHARDS GPUs (S3R's split),
#        forced lengths, temperature 1, one run per share and arm on this GPU:
#          s3r        draft 6, the baseline                                (engine built for draft 6)
#          fb1        adaptive 2 to 8 or a direct step; step costs fitted from the s3r runs of this job;
#                     a direct step is costed as a verification (upper bound), nothing else is known yet
#          fb2        the same with step costs fitted from the s3r and fb1 runs (fb1 contains direct steps)
#          adapt      adaptive 2 to 8 without direct decoding, costs from the s3r runs
#          plain      direct decoding only (reference)
#          s3r-r2     the baseline a second time: how much two identical runs differ
#          s3r8       draft 6 on the engine built for drafts up to 8: what the larger build alone costs
#        s3r and fb1 come first because the later arms need their timings; the rest is shuffled per share.
# A run whose .json exists is skipped, so a requeued job continues where it stopped.
set -euo pipefail
repo="$(cd "$SLURM_SUBMIT_DIR/../.." && pwd)"
source "$repo/scripts/engaging/engine_env.sh"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
eng="${ADAPT_ENGINE_SRC:?engine checkout}"; out="${ADAPT_OUT:?result directory}"
[ -d "$GRASS_ENGINE_SRC/.git" ] || { echo "== no engine build for $GRASS_GPU_TAG on this account"; exit 2; }
[ -d "$eng/serve" ] || { echo "== no engine source at $eng"; exit 2; }
echo "== shared engine build at $(git -C "$GRASS_ENGINE_SRC" rev-parse HEAD) (not touched); engine under test $(git -C "$eng" rev-parse HEAD)"
export GRASS_ENGINE_SRC="$eng"     # profile_engine.py records its commit with every run
export PYTHONPATH="$eng${PYTHONPATH:+:$PYTHONPATH}"

module load miniforge
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
set +u; conda activate "$GRASS_ENGINE_ENV"; set -u
module load cuda/12.9.1 gcc/12.2.0 2>&1 || true

da="$SLURM_SUBMIT_DIR"
scratch="$GRASS_SCRATCH/runs/adaptive_test/req-${ADAPT_REQ:-0}"
mkdir -p "$out" "$scratch"
cd "$eng/serve"
python - "$eng" <<'PY' || { echo "== the engine under test is not the one Python imports"; exit 2; }
import importlib.util, os, sys
for m in ("serve.scheduler.spec_scheduler", "serve.scheduler.adaptive_draft", "serve.run", "serve.request.request"):
    origin = os.path.realpath(importlib.util.find_spec(m).origin)
    print("== import", m, "from", origin)
    assert origin.startswith(os.path.realpath(sys.argv[1]) + os.sep), origin
PY
run() { torchrun --standalone --nproc_per_node=1 "$da/profile_engine.py" "$@" --scratch "$scratch" --results "$out"; }
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw --format=csv -l 5 \
  > "$out/gpu-$SLURM_JOB_ID.csv" 2>/dev/null &
smi_pid=$!
trap 'kill $smi_pid 2>/dev/null || true' EXIT
stages=" ${ADAPT_STAGES:-check speed} "
status=0

# --- check: same text as direct decoding at temperature 0 ---------------------------------------------
if [[ "$stages" == *" check "* ]]; then
  small=(grid --batch 16 --tokens 512 --temperature 0 --save-tokens)
  # direct decoding also records how far each token led the second choice (rounding tie or wrong token?)
  run "${small[@]}" --mode full --token-margin                    || { echo "== CHECK RUN FAILED: direct decoding"; exit 4; }
  run "${small[@]}" --mode pillar --stride 6                      || { echo "== CHECK RUN FAILED: S3R"; exit 4; }
  run "${small[@]}" --mode pillar --stride 8 --adaptive "2-8+plain" --run-tag nocost \
                                                                  || { echo "== CHECK RUN FAILED: engine for drafts up to 8, drafting 6"; exit 4; }
  run "${small[@]}" --mode pillar --stride 8 --adaptive "2-8+plain,force=0/0/6/0/3/8/8/0/2/5/0/0/0/7/4" --run-tag forced \
                                                                  || { echo "== CHECK RUN FAILED: adaptive, forced pattern"; exit 4; }
  # more of the same for the comparison, not needed for a verdict: S3R at other draft lengths (how often
  # does unchanged S3R drift from direct decoding?), the forced pattern again with a record of every round
  # (drafted and verified tokens), and a second forced pattern
  run "${small[@]}" --mode pillar --stride 3                      || echo "== extra check run failed: S3R, draft 3"
  run "${small[@]}" --mode pillar --stride 8                      || echo "== extra check run failed: S3R, draft 8"
  run "${small[@]}" --mode pillar --stride 8 --adaptive "2-8+plain,force=0/0/6/0/3/8/8/0/2/5/0/0/0/7/4" --run-tag forcedm --token-margin \
                                                                  || echo "== extra check run failed: adaptive, forced pattern with the per-round record"
  run "${small[@]}" --mode pillar --stride 8 --adaptive "2-8+plain,force=6/0/0/4/0/8/2/0/0/0/5/7/0/3/8" --run-tag forced2 --token-margin \
                                                                  || echo "== extra check run failed: adaptive, second forced pattern"
  python "$da/adaptive_test_report.py" check "$out" | tee "$out/check.txt" || echo "== the check report stopped with an error"
  if grep -q "^CHECK PASSED" "$out/check.txt"; then
    echo "== CHECK OK"
  else
    echo "== CHECK FAILED: outputs differ from direct decoding by more than rounding ties (see check.txt)"
    status=5
    [ "${ADAPT_STOP_ON_CHECK:-0}" = 1 ] && { echo "== no speed runs"; exit 5; }
    echo "== speed runs go ahead (speed does not depend on the check); the result must be read with check.txt"
  fi
fi

# --- pcheck: the same check while answers are paused ---------------------------------------------------
# On 1 and 2 GPUs a share does not fit into GPU memory, and the engine pauses answers (moves their KV to
# host memory and back). The check above never pauses. Here the KV pool is limited to 4,000 tokens, so the
# 16 answers (2,300 prompt tokens, 8,200 generated) are paused again and again from about token 100 on:
#   direct decoding with the full pool (the reference, with the logit lead of every token)
#   S3R with the small pool           (what pausing does in the unchanged engine)
#   adaptive with the small pool      (a forced pattern that is mostly direct steps, and a second one)
#   adaptive, same patterns, full pool
# adaptive_test_report.py check then tells rounding ties from wrong tokens as above.
if [[ "$stages" == *" pcheck "* ]]; then
  small=(grid --batch 16 --tokens 512 --temperature 0 --save-tokens)
  pool=(--kv-pool-tokens "${ADAPT_POOL:-4000}")
  # The host store is sized from the GPU pool, and the small pool needs more of it (factor 4). Only the
  # small-pool runs get that factor: with the full pool it asks for 1.2M pinned pages, more than the job's
  # memory, and the first run never got past setting up the KV pool (job 31244601, Dec 1).
  poolrun() { local rc=0; export GRASS_HOST_KV_FACTOR=4; run "$@" || rc=$?; unset GRASS_HOST_KV_FACTOR; return $rc; }
  unset GRASS_HOST_KV_FACTOR
  f1="2-8+plain,force=0/0/0/6/0/0/0/0/3/0/0/0/8/0/0/5/0/0/0/2"
  f2="2-8+plain,force=0/0/6/0/3/8/8/0/2/5/0/0/0/7/4"
  run "${small[@]}" --mode full --token-margin                                    || { echo "== PCHECK RUN FAILED: direct decoding"; exit 4; }
  run "${small[@]}" --mode pillar --stride 6                                      || { echo "== PCHECK RUN FAILED: S3R"; exit 4; }
  poolrun "${small[@]}" --mode pillar --stride 6 "${pool[@]}" --run-tag pool          || echo "== PCHECK RUN FAILED: S3R, small pool"
  poolrun "${small[@]}" --mode pillar --stride 8 --adaptive "$f1" "${pool[@]}" --run-tag f1pool --token-margin \
                                                                                  || { echo "== PCHECK RUN FAILED: adaptive, mostly direct steps, small pool"; status=7; }
  poolrun "${small[@]}" --mode pillar --stride 8 --adaptive "$f2" "${pool[@]}" --run-tag f2pool --token-margin \
                                                                                  || { echo "== PCHECK RUN FAILED: adaptive, second pattern, small pool"; status=7; }
  run "${small[@]}" --mode pillar --stride 8 --adaptive "$f1" --run-tag f1 --token-margin || echo "== pcheck run failed: adaptive, mostly direct steps, full pool"
  run "${small[@]}" --mode pillar --stride 8 --adaptive "$f2" --run-tag f2 --token-margin || echo "== pcheck run failed: adaptive, second pattern, full pool"
  python "$da/adaptive_test_report.py" check "$out" | tee "$out/check.txt" || echo "== the check report stopped with an error"
  if grep -q "^CHECK PASSED" "$out/check.txt" && [ "$status" = 0 ]; then echo "== PCHECK OK"; else echo "== PCHECK FAILED (see check.txt)"; status=7; fi
  unset GRASS_HOST_KV_FACTOR
fi

# --- speed ---------------------------------------------------------------------------------------------
if [[ "$stages" == *" speed "* || "$stages" == *" speed2 "* ]]; then
  export GRASS_HOST_KV_FACTOR="$GRASS_HOST_KV_FACTOR_REPLAY"
  bid="${ADAPT_BATCH:-0}"; n="${ADAPT_SHARDS:-32}"; shares="${ADAPT_SHARES:-0 1 2 3}"
  b2="$(printf %02d "$bid")"
  table="$da/results/lengths/profiling-batch$b2.csv"
  [ -f "$table" ] || { echo "== no length table $table"; exit 2; }
  replay() {   # replay <share> <arguments of the arm>
    local g="$1"; shift
    run replay --batch 128 --lengths forced --batch-id "$bid" --length-table "$table" --shards "$n" --shard "$g" --placement rr \
      --kv-token-budget "$GRASS_KV_TOKEN_BUDGET" "$@"
  }
  arm() {      # arm <name> <share>
    case "$1" in
      s3r)    replay "$2" --mode pillar --stride 6 ;;
      s3r-r2) replay "$2" --mode pillar --stride 6 --run-tag r2 ;;
      plain)  replay "$2" --mode full ;;
      s3r8)   replay "$2" --mode pillar --stride 8 --adaptive "2-8" --run-tag nocost ;;
      adapt)  replay "$2" --mode pillar --stride 8 --adaptive "2-8"       --adaptive-cost "$out/cost1.json" --run-tag c1 ;;
      fb1)    replay "$2" --mode pillar --stride 8 --adaptive "2-8+plain" --adaptive-cost "$out/cost1.json" --run-tag c1 ;;
      fb2)    replay "$2" --mode pillar --stride 8 --adaptive "2-8+plain" --adaptive-cost "$out/cost2.json" --run-tag c2 ;;
      adapt3) replay "$2" --mode pillar --stride 8 --adaptive "2-8"       --adaptive-cost "$out/cost3.json" --run-tag c3 ;;
      fb3)    replay "$2" --mode pillar --stride 8 --adaptive "2-8+plain" --adaptive-cost "$out/cost3.json" --run-tag c3 ;;
      *) echo "unknown arm $1" >&2; return 2 ;;
    esac || { echo "== RUN FAILED: $1 share $2"; status=4; }
  }
  base="replay-b$b2-forced"
fi
if [[ "$stages" == *" speed "* ]]; then
  for g in $shares; do arm s3r "$g"; done
  [ -f "$out/cost1.json" ] || python "$da/fit_live_cost.py" --out "$out/cost1.json" $(for g in $shares; do echo "$out/$base-k06-n${n}rr-g$g.csv"; done) \
    || { echo "== NO STEP COSTS from the S3R runs; nothing more to run"; exit 6; }
  for g in $shares; do arm fb1 "$g"; done
  [ -f "$out/cost2.json" ] || python "$da/fit_live_cost.py" --out "$out/cost2.json" \
      $(for g in $shares; do echo "$out/$base-k06-n${n}rr-g$g.csv" "$out/$base-k08-n${n}rr-g$g-a2-8p-c1.csv"; done) \
    || { echo "== no second fit; fb2 uses the first"; cp "$out/cost1.json" "$out/cost2.json"; }
  for g in $shares; do
    order=$(python3 -c 'import sys, random; l = "fb2 adapt plain s3r-r2 s3r8".split(); random.Random(int(sys.argv[1])).shuffle(l); print(" ".join(l))' "$((1000 * bid + 37 * n + g))")
    echo "== share $g, order: $order"
    for a in $order; do arm "$a" "$g"; done
  done
  python "$da/adaptive_test_report.py" speed "$out" | tee "$out/speed.txt" || true
fi

# --- speed2: the fallback with a measured cost of the direct step ---------------------------------------
# A run of S3R contains no direct decoding, so from S3R alone the cost of a direct step is not known and
# the engine keeps drafting. Here the step costs are fitted from S3R and direct-decoding-only runs of the
# same shares on this GPU (both are ordinary runs; nothing is taken from a stored file):
#   s3r, plain   the two references, first (plain only for the shares ADAPT_PLAIN_SHARES, default all)
#   fb3          adaptive 2 to 8 or a direct step, with those costs
#   adapt3       adaptive 2 to 8 without direct decoding, with those costs
#   s3r-r2       S3R a second time (run-to-run difference)
if [[ "$stages" == *" speed2 "* ]]; then
  plain_shares="${ADAPT_PLAIN_SHARES:-$shares}"
  for g in $shares; do
    arm s3r "$g"
    [[ " $plain_shares " == *" $g "* ]] && arm plain "$g"
  done
  [ -f "$out/cost3.json" ] || python "$da/fit_live_cost.py" --out "$out/cost3.json" \
      $(for g in $shares; do for f in "$out/$base-k06-n${n}rr-g$g.csv" "$out/$base-full-n${n}rr-g$g.csv"; do [ -f "$f" ] && echo "$f"; done; done) \
    || { echo "== NO STEP COSTS from the S3R and direct-decoding runs; nothing more to run"; exit 6; }
  grep -q '"plain_measured": true' "$out/cost3.json" || echo "== WARNING: the direct step was not measured; fb3 will hardly fall back"
  for g in $shares; do
    order=$(python3 -c 'import sys, random; l = "fb3 adapt3 s3r-r2".split(); random.Random(int(sys.argv[1])).shuffle(l); print(" ".join(l))' "$((2000 * bid + 37 * n + g))")
    echo "== share $g, order: $order"
    for a in $order; do arm "$a" "$g"; done
  done
  python "$da/adaptive_test_report.py" speed "$out" | tee "$out/speed.txt" || true
fi
# --- exp: the experiment. S3R against adaptive draft length with direct decoding, share by share --------
# For every batch in ADAPT_BATCHES and every GPU count in ADAPT_NS, every share of the batch (S3R's split,
# forced lengths, temperature 1, at most 128 running) is replayed twice on this GPU:
#   s3r     draft 6, the baseline (engine built for draft 6)
#   grass   adaptive draft length 2 to 8 or a direct step (run tag "x")
# in an order shuffled per share. Nothing about the GPU is supplied: before each grass run the step costs
# are fitted from the engine's own timings of the grass runs this job has finished so far, and before the
# first grass run from its S3R runs (fit_live_cost.py picks them), which stands for "the earlier rollouts
# on this GPU" in training. So
#   - the first run of the job is S3R (nothing is known yet);
#   - the first grass run knows the costs of drafting only and takes about 4,000 direct steps to measure
#     what a direct step costs (adaptive_draft.py); from the second grass run on that cost is measured.
# The cost file of each grass run is kept (cost-b<batch>-n<N>-g<share>.json) and recorded in the run's .json,
# so the report can tell the first rollouts from the later ones. A requeued job continues where it stopped.
# ADAPT_PLACEMENTS (default "rr") lists how the adaptive runs split the batch over the GPUs. Per share
# index the job runs S3R once (rr, draft 6: the reference) and adaptive draft length once per placement:
#   rr                    S3R's split: adaptive draft length alone
#   group                 group-aware scheduling: prompt_est at 8 or more GPUs, groups_est at 4 or fewer
#                         (as in the draft-length-6 replays), on the estimate trace in results/lengths-est:
#                         "both independently"
#   prompt_est, groups_est, or any other --placement kind of profile_engine.py (e.g. the joint method)
# On 1 GPU there is no split, so all placements are the same run and it is run once. The arm order is
# shuffled per share; the first run of the job is S3R. The step costs are one chain per job: before each
# adaptive run they are fitted on all adaptive runs of the job so far, whatever their placement (the costs
# belong to the GPU); the job's first adaptive run is the learning run. With ADAPT_WARMUP=1 that learning
# run is an extra, unscored run (adaptive draft length on rr, run tag "warm", right after the job's first S3R
# run), so every scored adaptive run, and the plan of the joint method, uses measured step costs.
if [[ "$stages" == *" exp "* ]]; then
  export GRASS_HOST_KV_FACTOR="$GRASS_HOST_KV_FACTOR_REPLAY"
  resolve() {   # <placement> <N> -> placement kind used at N GPUs
    if [ "$2" = 1 ]; then echo rr
    elif [ "$1" = group ]; then if [ "$2" -ge 8 ]; then echo prompt_est; else echo groups_est; fi
    else echo "$1"; fi
  }
  for bid in ${ADAPT_BATCHES:-0}; do
    b2="$(printf %02d "$bid")"
    sp="${ADAPT_SPLIT:-profiling}"      # ADAPT_SPLIT=evaluation for the evaluation batches
    table="$da/results/lengths/$sp-batch$b2.csv"
    est="$da/results/lengths-est/$sp-batch$b2.csv"
    acc="$da/results/acceptance-est/$sp-batch$b2.csv"
    [ -f "$table" ] || { echo "== no length table $table"; exit 2; }
    for n in ${ADAPT_NS:-4}; do
      kinds=""
      for p in ${ADAPT_PLACEMENTS:-rr}; do k=$(resolve "$p" "$n"); [[ " $kinds " == *" $k "* ]] || kinds+=" $k"; done
      # ADAPT_G0 / ADAPT_G1: only shares G0 .. G1-1 (a 32-GPU set split over two jobs, each with its own
      # S3R reference per share and its own step-cost chain and warm-up)
      for ((g = ${ADAPT_G0:-0}; g < ${ADAPT_G1:-$n}; g++)); do
        arms="s3r"; for k in $kinds; do arms+=" x:$k"; done
        order=$(python3 -c 'import sys, random; l = sys.argv[2].split(); random.Random(int(sys.argv[1])).shuffle(l); print(" ".join(l))' "$((3000 * bid + 37 * n + g))" "$arms")
        ls "$out"/replay-*.csv >/dev/null 2>&1 || order="s3r ${order/s3r/}"
        echo "== batch $bid, $n GPU(s), share $g, order: $order"
        for a in $order; do
          common=(replay --batch 128 --lengths forced --batch-id "$bid" --length-table "$table" --shards "$n" --shard "$g"
                  --kv-token-budget "$GRASS_KV_TOKEN_BUDGET")
          if [ "$a" = s3r ]; then
            run "${common[@]}" --placement rr --mode pillar --stride 6 || { echo "== RUN FAILED: s3r batch $bid N $n share $g"; status=4; }
            continue
          fi
          pl="${a#x:}"; plarg=(--placement "$pl")
          if [ "$pl" != rr ]; then
            [ -f "$est" ] || { echo "== no estimate table $est for placement $pl"; status=4; continue; }
            plarg+=(--estimate-table "$est")
            if [ "$pl" != groups_est ] && [ "$pl" != prompt_est ] && [ -f "$acc" ]; then plarg+=(--acceptance-table "$acc"); fi
          fi
          if [ "${ADAPT_WARMUP:-0}" = 1 ] && ! ls "$out"/*-a2-8p-*.csv >/dev/null 2>&1; then
            wcost="$out/cost-warm.json"
            [ -f "$wcost" ] || python "$da/fit_live_cost.py" --out "$wcost" "$out"/replay-*.csv \
              || echo "== NO STEP COSTS for the warm-up: it drafts 6 tokens per round, as S3R"
            wextra=(); [ -f "$wcost" ] && wextra=(--adaptive-cost "$wcost")
            echo "== warm-up (unscored learning run): adaptive on rr, batch $bid N $n share $g"
            run "${common[@]}" --placement rr --mode pillar --stride 8 --adaptive "2-8+plain" ${wextra[@]+"${wextra[@]}"} --run-tag warm \
              || { echo "== RUN FAILED: warm-up"; status=4; }
          fi
          if [ "$pl" = rr ]; then cost="$out/cost-b$b2-n$n-g$g.json"; else cost="$out/cost-b$b2-n$n-g$g-$pl.json"; fi
          if [ "$n" -gt 1 ]; then done_json="$out/replay-b$b2-forced-k08-n${n}$pl-g$g-a2-8p-x.json"
          else done_json="$out/replay-b$b2-forced-k08-a2-8p-x.json"; fi
          if [ ! -f "$done_json" ] && [ ! -f "$cost" ]; then
            python "$da/fit_live_cost.py" --out "$cost" "$out"/replay-*.csv \
              || echo "== NO STEP COSTS for batch $bid N $n share $g ($pl): this run drafts 6 tokens per round, as S3R"
          fi
          extra=(); [ -f "$cost" ] && extra=(--adaptive-cost "$cost")
          run "${common[@]}" "${plarg[@]}" --mode pillar --stride 8 --adaptive "2-8+plain" ${extra[@]+"${extra[@]}"} --run-tag x \
            || { echo "== RUN FAILED: adaptive ($pl) batch $bid N $n share $g"; status=4; }
        done
      done
      python "$da/adaptive_test_report.py" exp "$out" > "$out/exp.txt" 2>&1 || true
      tail -n 12 "$out/exp.txt"
    done
  done
fi
ls "$out" | head -400 || true   # head closes the pipe early (exit 141); not a failure
exit $status
