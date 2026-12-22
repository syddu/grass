# GRASS: Group-Aware Scheduling and Adaptive Draft Length for Sparse Speculative Decoding

Code, data and experiment scripts for **GRASS**, a final project for MIT 6.5940 (TinyML and Efficient
Deep Learning, Fall 2026), by Sydney Du, Alice Cheng and Rebecca Wang.

In reinforcement learning for reasoning models (GRPO), most of each training step is spent on
*rollouts*: generating several long answers to every prompt. When the rollout is split over many GPUs,
the step waits for the slowest GPU. [S3R](https://arxiv.org/abs/2610.13202) speeds rollouts up with
sparse self-speculative decoding (on the [SparseSpec](https://github.com/sspec-project/SparseSpec)
engine), using a fixed draft length and dealing answers to GPUs in turn. GRASS adds two things on top
of S3R and measures them on real GPUs:

1. **Group-aware scheduling**: place answers on GPUs using lengths estimated from the prompt's earlier
   answers, so that every GPU finishes at about the same time.
2. **Adaptive draft length**: before each speculation round, choose the draft length (2-8, or one plain
   decoding step) per answer from its acceptance rate learned during the run.
3. **GRASS (joint)**: place answers using finishing times predicted *with* adaptive draft length running.

Nothing is profiled ahead of time or hard-coded: every estimate is learned during the run, and each
method falls back to S3R's behaviour while nothing is known yet.

## Main result

Speed-up of the whole rollout over S3R on the 10 test batches (batches 10-19; Qwen3-1.7B, DAPO-Math prompts,
32 prompts x 8 answers per batch, NVIDIA L40S). Mean over batches, ± standard error.

| Method | 1 GPU | 2 GPUs | 4 GPUs | 8 GPUs | 16 GPUs | 32 GPUs |
|---|---|---|---|---|---|---|
| GRASS (joint) | – | +0.4 ± 0.3 | +1.3 ± 0.6 | +4.1 ± 0.7 | +9.3 ± 1.7 | +11.3 ± 0.6 |
| Scheduling + adaptive (independent) | – | -0.6 ± 0.4 | -0.3 ± 0.7 | +4.5 ± 0.8 | +8.1 ± 1.6 | +10.7 ± 0.9 |
| Adaptive draft length only | -2.8 ± 0.5 | +0.4 ± 0.3 | +0.7 ± 0.5 | +4.2 ± 0.7 | +8.4 ± 1.6 | +10.6 ± 0.6 |
| Group-aware scheduling only | – | -1.4 ± 0.4 | -1.8 ± 1.0 | +0.1 ± 0.9 | -0.9 ± 0.7 | +0.3 ± 1.1 |

Adaptive draft length gives most of the gain, and the gain grows with the GPU count (fewer answers per
GPU, so speculation's choice of draft length matters more). Group-aware scheduling alone does not beat
S3R's simple dealing on these batches. `./reproduce.sh` rebuilds this table and its figure. See the
[paper](docs/paper.pdf) for the full analysis.

## Quick start (any laptop, about 1 minute)

```bash
git clone https://github.com/syddu/grass.git
cd grass
./reproduce.sh
```

This creates a virtual environment (`.venv`), installs the `grass` package, runs the unit tests and
writes the paper's figure and table to `output/data-analysis/figures/`:

- `speedup_vs_gpus.pdf`: speed-up over S3R by GPU count for the four methods
- `baselines_vs_gpus.pdf`: the same for plain verl (no speculation) and speculation with verl's split
- `results_table.tex` / `results_table.md`: the numbers behind both

Requirements: Python 3.10 or newer and `git`. No GPU is needed.

## Three levels of reproduction

| Command | Needs | Time | What it does |
|---|---|---|---|
| `./reproduce.sh` | laptop | ~1 min | Figures and table from the summary tables in `output/data-analysis/results/poster/` |
| `./reproduce.sh --from-raw` | laptop, internet | ~3 min | Downloads every raw run (~350 MB, [GitHub Release](https://github.com/syddu/grass/releases/tag/results-2026-12-13)), recomputes the summary tables from them (`poster_table.py`), then the figures |
| `./reproduce.sh --gpu` | Slurm cluster with NVIDIA L40S | ~250 GPU-hours | Reruns every experiment from scratch, then recomputes the tables and figures |

### Running the experiments yourself (`--gpu`)

`--gpu` does everything in order: it installs a stock vLLM 0.11.2 environment, builds the SparseSpec
engine fork (the submodule `output/code/SparseSpec`) in a GPU job, then submits every experiment with
`output/data-analysis/slurm/run_all.sh` and checks on them every 15 minutes until all are finished.
Run it inside `tmux` or `screen`. It is safe to stop and start again: finished runs are kept, and a
job that times out or is preempted continues where it stopped.

Set these first if your cluster needs them (all optional):

```bash
export GRASS_SCRATCH=/path/to/large/scratch     # traces, engine builds, model weights (~100 GB); default ~/grass-scratch
export GRASS_PARTITION_TIMING=gpu               # Slurm partition for timing runs (default: cluster default)
export GRASS_PARTITION_SWEEP=gpu-preemptable    # partition for trace generation (may be preempted)
export GRASS_MAX_TIMING=2 GRASS_MAX_SWEEP=4     # jobs at once per kind
export GRASS_SBATCH_EXTRA="--account=myproject" # anything else sbatch needs
export GRASS_GRES=l40s:1                        # GPU request, if your cluster names GPUs differently
```

A run on N GPUs is replayed as N independent single-GPU jobs, one per GPU's share of the batch, and
the rollout time is that of the slowest share. So one GPU per job is enough at every GPU count. The
analysis expects NVIDIA L40S timings (the cost-model fits are for that card). Other GPUs (H100, H200)
build and run, but their numbers are not comparable to the paper's.

## Repository layout

| Path | What |
|---|---|
| `reproduce.sh` | The push-the-button script (above) |
| `output/code/grass/` | The `grass` Python package: placement policies (`placement.py`), GRASS joint placement (`joint_adaptive.py`), length predictors, cost models, draft-length control, and an iteration-level rollout simulator (`sim/`) |
| `output/code/SparseSpec/` | Engine: our fork [syddu/SparseSpec](https://github.com/syddu/SparseSpec) of [SparseSpec](https://github.com/sspec-project/SparseSpec) (git submodule, pinned to the commit the draft-length-6 replays used). Adaptive draft length is `serve/scheduler/adaptive_draft.py` at fork commit [`3a145d1`](https://github.com/syddu/SparseSpec/tree/3a145d11ae85c2099f7806933756ff57acd6843f), which `run_all.sh` checks out for those runs |
| `output/data-analysis/` | Experiment and analysis scripts, indexed by purpose in [its README](output/data-analysis/README.md): trace generation (`gen_traces.py`), engine replays (`profile_engine.py`), summary tables (`poster_table.py`), figures (`make_figures.py`), simulations |
| `output/data-analysis/slurm/` | Slurm job files and the experiment runner `run_all.sh` |
| `output/data-analysis/prompts/` | The fixed prompt sets (validation and test batches), with checksums |
| `output/data-analysis/results/` | Small tables (~2 MB): per-answer lengths (`lengths/`, `lengths-est/`), acceptance tables, fitted cost models, simulation outputs. The raw per-run timings (`adaptive_test/`, `engine_timing/`, ~900 MB) are in the [Release](https://github.com/syddu/grass/releases/tag/results-2026-12-13) |
| `output/data-analysis/results/poster/` | Summary tables: `speedups.csv` (one row per batch, GPU count and method) and `summary.csv` (means, standard errors). Column definitions in its `README.md` |
| `scripts/cluster/` | Environment setup and engine build for a Slurm cluster |
| `scripts/download_results.sh` | Downloads and unpacks the raw per-run results |
| `tests/` | Unit tests (`pytest`) |
| [`docs/paper.pdf`](docs/paper.pdf) | Project paper |
| [`docs/poster.pdf`](docs/poster.pdf) | Project poster |

## How the experiment works

- **Workload**: Qwen3-1.7B answering math prompts from
  [DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k), 32 prompts x 8
  answers per batch, up to 16k tokens. 10 *validation* batches (0-9) were used to design and tune the
  methods; 10 *test* batches (10-19) were run only after the design was fixed, and are the
  headline numbers. In file names and CSV columns the two sets are called `profiling` (validation)
  and `evaluation` (test), with test batches numbered 0-9 there.
- **Fair comparison**: every answer's length is fixed from a first, normal generation (forced lengths),
  so all methods do exactly the same work and differ only in speed. S3R is run in the same job as the
  method it is compared with.
- **Speed-up** = S3R rollout time / method rollout time - 1, where the rollout time is that of the
  slowest GPU.
- Runs on a slow node (a GPU at least 10% slower per step than the rest) are automatically run again
  on other nodes, and the clean run is used. `speedups.csv` lists every run, including excluded ones
  and the reason.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## Credits and license

- The engine is a fork of [SparseSpec](https://github.com/sspec-project/SparseSpec) ([paper](https://arxiv.org/abs/2512.01278), Apache-2.0).
- The S3R baseline is our reimplementation from the [S3R paper](https://arxiv.org/abs/2610.13202) on top of the public SparseSpec engine.
- Prompts come from [DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k);
  see its dataset card for its license.
- Code in this repository is released under the Apache License 2.0 (`LICENSE`).

Authors: Sydney Du, Alice Cheng, Rebecca Wang (MIT).
