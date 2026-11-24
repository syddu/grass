#!/usr/bin/env bash
# Build the SparseSpec engine for the GPU of the current job (Task 3). Run inside a GPU job only
# (slurm/engine_build.sbatch does that); never on a login node.
#
# Follows the engine README as read at commit 5c9616c, with four deliberate differences:
#   1. The vLLM fork is not installed. Its only use is one import for multi-GPU all-reduce, and the
#      `grass` branch of the fork imports that lazily, so single-GPU runs do not need it.
#   2. PyTorch is installed explicitly (the README gets it through the vLLM fork): 2.8.0, the version
#      the authors report.
#   3. The accuracy suite's requirements (flash_attn and others) are not installed; timing runs do
#      not use them.
#   4. One patch to the FlashInfer fork (scripts/engaging/patches), needed to run on an L40S.
# FIRST RUN ON ENGAGING IS THE TEST. Every step logs what it did; send the log back on failure.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/engine_env.sh"
echo "== GPU: $gpu_name  tag: $GRASS_GPU_TAG  arch: $TORCH_CUDA_ARCH_LIST"

module load miniforge cuda/12.9.1 gcc/12.2.0 2>&1 || true
module list 2>&1 || true
which nvcc gcc && nvcc --version | tail -1 && gcc --version | head -1

# --- source: the fork at the commit this repository pins -------------------------------------------
url="$(git -C "$GRASS_REPO" config -f .gitmodules submodule.output/code/SparseSpec.url)"
sha="$(git -C "$GRASS_REPO" rev-parse HEAD:output/code/SparseSpec)"
if [ ! -d "$GRASS_ENGINE_SRC/.git" ]; then git clone "$url" "$GRASS_ENGINE_SRC"; fi
git -C "$GRASS_ENGINE_SRC" fetch origin
git -C "$GRASS_ENGINE_SRC" checkout --detach "$sha"
git -C "$GRASS_ENGINE_SRC" submodule update --init --recursive 3rdparty/flashinfer 3rdparty/raft
echo "== engine source at $(git -C "$GRASS_ENGINE_SRC" rev-parse HEAD)"

# --- patches to third-party code that we cannot push to ----------------------------------------------
# flashinfer-ctas-per-sm: one CTA per SM for the cooperative attention kernel on cards whose SMs
# cannot hold two (L40S). It changes nothing on H100/H200. Applied on every card so that all cards
# run the same source. When it is applied for the first time, kernels compiled from the unpatched
# headers are moved aside (not deleted) so that they are rebuilt.
fi_dir="$GRASS_ENGINE_SRC/3rdparty/flashinfer"
patch="$here/patches/flashinfer-ctas-per-sm.patch"
if git -C "$fi_dir" apply --reverse --check "$patch" 2>/dev/null; then
  echo "== flashinfer patch already applied"
else
  git -C "$fi_dir" apply --check "$patch"
  git -C "$fi_dir" apply "$patch"
  echo "== flashinfer patch applied"
  cache="$FLASHINFER_WORKSPACE_BASE/.cache/flashinfer"
  if [ -d "$cache" ]; then mv "$cache" "$cache.prepatch-$(date +%Y%m%d-%H%M%S)"; fi
fi
git -C "$fi_dir" diff --stat

# --- conda environment ------------------------------------------------------------------------------
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
[ -d "$GRASS_ENGINE_ENV" ] || conda create -p "$GRASS_ENGINE_ENV" python=3.12 cmake ninja -y
set +u; conda activate "$GRASS_ENGINE_ENV"; set -u   # conda's activation scripts read unset variables
python -m pip install --upgrade pip
python -m pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu129 \
  || python -m pip install "torch==2.8.0"
# transformers 5 moves rope_theta out of the config dict that the engine reads (first smoke test, 2026-11-24)
python -m pip install "transformers>=4.56,<5" accelerate numpy setuptools wheel

cd "$GRASS_ENGINE_SRC/eval/benchmarks/latex2sympy" && python -m pip install -e .
cd "$GRASS_ENGINE_SRC" && python -m pip install -e .
cd "$GRASS_ENGINE_SRC/3rdparty/flashinfer" && python -m pip install --no-build-isolation --verbose --editable .

# --- raft headers and librmm (the engine's top-k kernel includes raft and links librmm) ---------------
cd "$GRASS_ENGINE_SRC/3rdparty/raft"
if ! ./build.sh libraft; then
  echo "== raft build.sh failed; see the log above"
fi
if [ ! -f "$CONDA_PREFIX/lib/librmm.so" ] || [ ! -d "$CONDA_PREFIX/include/raft" ]; then
  # Fallback: the same raft release as packaged headers plus librmm from the RAPIDS conda channel.
  ver="$(cut -d. -f1,2 VERSION 2>/dev/null || true)"
  echo "== raft source build did not install headers and librmm; trying conda packages for '$ver'"
  [ -n "$ver" ] && { conda install -y -c rapidsai -c conda-forge "libraft-headers=$ver" "librmm=$ver" || true; }
fi
if [ ! -f "$CONDA_PREFIX/lib/librmm.so" ] || [ ! -d "$CONDA_PREFIX/include/raft" ]; then
  echo "== BUILD INCOMPLETE: need $CONDA_PREFIX/lib/librmm.so and $CONDA_PREFIX/include/raft"
  ls "$CONDA_PREFIX/lib" | grep -i -E "rmm|raft" || true
  exit 3
fi

python -m pip install -e "$GRASS_REPO"
python - <<'PY'
import torch, flashinfer, transformers
print("torch", torch.__version__, "cuda", torch.version.cuda, "flashinfer", flashinfer.__version__,
      "transformers", transformers.__version__)
print("gpu", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
import serve.run  # imports the scheduler, the model and the attention backend
print("engine import ok")
PY
python -m pip freeze > "$GRASS_ENGINE_ROOT/pip-freeze.txt"
echo "== BUILD OK for $GRASS_GPU_TAG"
