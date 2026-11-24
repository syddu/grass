# Source inside a GPU job to get the engine environment for the card the job runs on:
#   source scripts/engaging/engine_env.sh
# One source checkout, one conda environment and one kernel cache per GPU type, because the engine
# JIT-compiles CUDA kernels for the card it runs on (the authors build for 9.0a, i.e. H100/H200).
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
case "$gpu_name" in
  *L40S*) export GRASS_GPU_TAG=l40s; export TORCH_CUDA_ARCH_LIST="8.9" ;;
  *H100*) export GRASS_GPU_TAG=h100; export TORCH_CUDA_ARCH_LIST="9.0a" ;;
  *H200*) export GRASS_GPU_TAG=h200; export TORCH_CUDA_ARCH_LIST="9.0a" ;;
  *) echo "engine_env.sh: no settings for GPU '$gpu_name'" >&2; return 1 ;;
esac
export GRASS_ENGINE_ROOT="$GRASS_SCRATCH/engine/$GRASS_GPU_TAG"
export GRASS_ENGINE_SRC="$GRASS_ENGINE_ROOT/SparseSpec"
export GRASS_ENGINE_ENV="$GRASS_ENGINE_ROOT/conda"
# FlashInfer writes generated sources and compiled kernels under $FLASHINFER_WORKSPACE_BASE/.cache/flashinfer
# (default: the home directory). Keep them in scratch and apart per GPU type.
export FLASHINFER_WORKSPACE_BASE="$GRASS_ENGINE_ROOT"
# Share of the card's memory the engine may use for weights plus the KV pool (run.py --mem_fraction).
# On the 44 GB L40S the engine's default 0.9 leaves too little for the CUDA graphs of the speculative
# path: the first speculative smoke test there ran out of memory during graph capture with 135 MB
# free (job 30372994, 2026-11-24). 0.8 leaves about 9 GB outside the pool and still holds roughly
# 290K KV tokens for Qwen3-1.7B. Every arm on a card must use the same value.
case "$GRASS_GPU_TAG" in
  l40s) export GRASS_MEM_FRACTION="${GRASS_MEM_FRACTION:-0.80}" ;;
  *)    export GRASS_MEM_FRACTION="${GRASS_MEM_FRACTION:-0.90}" ;;
esac
# Host memory for offloaded KV. The engine pins a host store of GRASS_HOST_KV_FACTOR times the GPU KV
# pool when it starts (its own value is 1.5). One KV token of Qwen3-1.7B is 112 KiB, so on an H200
# (pool about 1.15M tokens) 1.5 pools are about 180 GiB of pinned memory, more than these jobs
# request; there the factor is 0.5 (about 60 GiB), which is enough because 128 requests of 8,192
# tokens fit in the GPU pool. On an L40S (pool about 302K tokens) 1.5 pools are about 47 GiB.
# Replays there keep 1.5: 128 requests in flight could in the worst case hold 3.5 pools, but the
# engine stops admitting while anything is paused, and the simulator's peak for profiling batch 0 is
# 0.5 pools (results/replay_prediction_l40s.json). Each replay's .json records the smallest number
# of free host pages it saw. If a replay dies with an IndexError in alloc_page_cpu, the store was
# too small: raise GRASS_HOST_KV_FACTOR_REPLAY and the job's --mem with it.
# GRASS_KV_TOKEN_BUDGET is the context kept on the GPU in synchronized timing runs, below the pool.
case "$GRASS_GPU_TAG" in
  l40s) export GRASS_HOST_KV_FACTOR="${GRASS_HOST_KV_FACTOR:-1.5}"
        export GRASS_HOST_KV_FACTOR_REPLAY="${GRASS_HOST_KV_FACTOR_REPLAY:-1.5}"
        export GRASS_KV_TOKEN_BUDGET="${GRASS_KV_TOKEN_BUDGET:-250000}" ;;
  h100) export GRASS_HOST_KV_FACTOR="${GRASS_HOST_KV_FACTOR:-0.5}"
        export GRASS_HOST_KV_FACTOR_REPLAY="${GRASS_HOST_KV_FACTOR_REPLAY:-1.0}"
        export GRASS_KV_TOKEN_BUDGET="${GRASS_KV_TOKEN_BUDGET:-500000}" ;;
  *)    export GRASS_HOST_KV_FACTOR="${GRASS_HOST_KV_FACTOR:-0.5}"
        export GRASS_HOST_KV_FACTOR_REPLAY="${GRASS_HOST_KV_FACTOR_REPLAY:-0.5}"
        export GRASS_KV_TOKEN_BUDGET="${GRASS_KV_TOKEN_BUDGET:-950000}" ;;
esac
export PYTHONOPTIMIZE=1   # as in the engine's scripts/example-single.sh
mkdir -p "$GRASS_ENGINE_ROOT"
