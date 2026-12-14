#!/usr/bin/env bash
# Push-the-button reproduction of the GRASS results.
#
#   ./reproduce.sh              (default, any laptop, ~1 min) install the Python package, run the unit
#                               tests, and rebuild the paper's figures and results table from the
#                               summary tables in output/data-analysis/results/poster/
#   ./reproduce.sh --from-raw   (any laptop, ~3 min) also download the raw per-run results (~350 MB,
#                               GitHub Release) and recompute the summary tables from every single run
#                               before making the figures
#   ./reproduce.sh --gpu        (Slurm cluster with NVIDIA L40S GPUs, ~250 GPU-hours) rerun every
#                               experiment from scratch: set up vLLM, build the SparseSpec engine, run
#                               all methods on the 10 test batches at 1-32 GPUs, then recompute
#                               the tables and figures from the new runs
#
# Outputs: output/data-analysis/figures/ (speedup_vs_gpus.pdf, baselines_vs_gpus.pdf,
# results_table.tex/.md) and, for --from-raw/--gpu, output/data-analysis/results/poster/*.csv.
set -euo pipefail
mode="${1:-}"
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo"
da="$repo/output/data-analysis"
PY="${PYTHON:-python3}"

step() { echo; echo "=== $*"; }

setup_python() {
  step "Python package and analysis dependencies"
  if [ -z "${VIRTUAL_ENV:-}" ] && [ ! -d .venv ]; then "$PY" -m venv .venv; fi
  # shellcheck disable=SC1091
  [ -z "${VIRTUAL_ENV:-}" ] && source .venv/bin/activate
  pip install -q --upgrade pip
  pip install -q -e ".[dev]" matplotlib
}

tests() { step "Unit tests"; python -m pytest -q; }

tables_from_raw() {
  step "Summary tables from every raw run (poster_table.py)"
  (cd "$da" && PYTHONPATH=../code python poster_table.py > /dev/null)
  echo "wrote $da/results/poster/summary.csv and speedups.csv"
}

figures() {
  step "Figures and table (make_figures.py)"
  (cd "$da" && python make_figures.py --split evaluation)
}

case "$mode" in
  "")
    setup_python; tests; figures ;;
  --from-raw)
    setup_python; tests
    step "Download raw results"; bash scripts/download_results.sh
    tables_from_raw; figures ;;
  --gpu)
    command -v sbatch >/dev/null || { echo "--gpu needs a Slurm cluster (sbatch not found)" >&2; exit 2; }
    setup_python
    git submodule update --init output/code/SparseSpec
    # shellcheck disable=SC1091
    source scripts/cluster/env.sh
    step "Inputs of the analysis that come from earlier profiling runs (cost model, plain-verl timings)"
    bash scripts/download_results.sh
    # the test-batch results in the download are moved aside, so every test-batch experiment runs again
    keep="$da/results-published"; mkdir -p "$keep"
    for p in "$da"/results/adaptive_test/e[0-9][0-9]-* "$da"/results/engine_timing/l40s-mg-eval* \
             "$da"/results/engine_timing/l40s-est-eval "$da"/results/lengths/evaluation-* \
             "$da"/results/lengths-est "$da"/results/acceptance-est; do
      [ -e "$p" ] || continue
      dest="$keep/${p#"$da"/results/}"; mkdir -p "$(dirname "$dest")"; rm -rf "$dest"; mv "$p" "$dest"
    done
    echo "published test-batch results moved to $keep (for comparison)"
    step "Stock vLLM environment (login node)"; bash scripts/cluster/setup_vllm_env.sh
    if [ ! -d "$GRASS_SCRATCH/engine/l40s/SparseSpec/.git" ]; then
      step "Build the SparseSpec engine on an L40S (one GPU job, ~1 h; waits for it)"
      (cd "$da" && GRASS_SBATCH_EXTRA="${GRASS_SBATCH_EXTRA:-} --wait" slurm/submit.sh timing slurm/engine_build.sbatch)
    fi
    step "All experiments (checks every 15 min until finished; safe to stop and restart)"
    (cd "$da" && bash slurm/run_all.sh --loop)
    tables_from_raw; figures ;;
  -h|--help) sed -n 2,17p "$0" ;;
  *) echo "unknown option $mode (use --from-raw, --gpu or --help)" >&2; exit 2 ;;
esac
step "Done"
