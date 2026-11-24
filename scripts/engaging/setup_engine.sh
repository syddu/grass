#!/usr/bin/env bash
# Build the public SparseSpec engine (Task 3), following its README as read on 2026-11-24.
# Run inside an interactive GPU job, not on a login node:
#   salloc -p mit_normal_gpu -G l40s:1 -c 8 --mem=64G -t 02:00:00
#   bash scripts/engaging/setup_engine.sh
# NOT YET RUN on Engaging. The README's authors tested on H100 with CUDA 12.9 and PyTorch 2.8.0;
# an L40S build is this project's first hard check.
set -euo pipefail
source "$(dirname "$0")/env.sh"
ENGINE="$GRASS_REPO/output/code/SparseSpec"
if [ ! -d "$ENGINE/.git" ] && [ ! -f "$ENGINE/.git" ]; then
  git -C "$GRASS_REPO" submodule add https://github.com/sspec-project/SparseSpec output/code/SparseSpec
fi
cd "$ENGINE"
git submodule update --init --recursive

# conda environment as in the README (module name may differ: `module avail miniforge`)
conda create -p "$GRASS_SCRATCH/envs/SparseSpec" python=3.12 -y
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$GRASS_SCRATCH/envs/SparseSpec"
conda install cmake==3.30.4 -y

dir=$(pwd)
cd "$dir/eval/benchmarks/latex2sympy" && pip install -e .
cd .. && pip install -r requirements.txt
cd "$dir/3rdparty/vllm" && export VLLM_USE_PRECOMPILED=1 && pip install -e .
cd "$dir" && pip install -e .
cd "$dir/3rdparty/flashinfer" && pip install --no-build-isolation --verbose --editable .
cd "$dir/3rdparty/raft" && ./build.sh libraft
pip install -e "$GRASS_REPO"

echo "Build finished. Next: read scripts/example_single.sh, set the model to Qwen/Qwen3-1.7B, and run it."
