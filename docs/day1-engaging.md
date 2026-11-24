# Running on Engaging

Code is written and tested off-cluster and arrives by `git pull`. Cluster facts below were measured on
2026-11-24 from `login010`. What each person runs is in [`instructions.md`](instructions.md).

## Cluster facts

- Rocky Linux 8.10, glibc 2.28. This is why stock vLLM is pinned to 0.11.2: wheels of 0.12.0 and later
  need glibc 2.31.
- `mit_normal_gpu`: 6 hours per job, 2 GPUs and 32 CPUs per user. GPU types: `l40s`, `h100`, `h200`, `b200`.
  An H200 request there had a start estimate four days out on 2026-11-24; short H200 jobs go to `mit_preemptable`.
- `mit_preemptable`: 2 days per job, 4 GPUs per user, jobs can be preempted (one engine build was, after 5 minutes).
- The limits are per account, so three people running jobs have three times the GPUs.
- Scratch: `~/orcd/scratch` (environments, model cache, traces and run outputs live in `~/orcd/scratch/grass`).
- Modules used: `miniforge`, `cuda/12.9.1`, `gcc/12.2.0`. `/usr/bin/python3.12` exists but has no development headers, so the vLLM environment is a venv on a conda Python 3.12 (`envs/py312`, `envs/vllm-py312`).
- The engine builds and runs on an L40S (about 6 minutes to build, torch 2.8.0+cu129, FlashInfer 0.2.14.post1), plain decoding and sparse self-speculation, in 16-request smoke tests. Two things were needed. The FlashInfer fork launches two thread blocks per SM cooperatively, which fits on H100/H200 but not on an L40S ("too many blocks in cooperative launch"); `scripts/engaging/patches/flashinfer-ctas-per-sm.patch` uses one per SM on such cards. And at the engine's default `--mem_fraction 0.9` the speculative path ran out of GPU memory during CUDA graph capture, so `engine_env.sh` sets `GRASS_MEM_FRACTION` to 0.80 on an L40S, which leaves a KV pool of 295K tokens for Qwen3-1.7B.

## Once

```bash
ssh <kerberos>@orcd-login.mit.edu   # MIT password and Duo
git clone https://github.com/syddu/grass.git && cd grass
source scripts/engaging/env.sh
bash scripts/engaging/setup_vllm_env.sh        # stock vLLM 0.11.2 + this package, runs the tests
```

## Data track (worktree B)

```bash
source scripts/engaging/env.sh && source $GRASS_ENV/bin/activate
cd output/data-analysis
slurm/submit.sh sweep slurm/gen_traces.sbatch profiling --batches 0 1 2    # one job per three batches
slurm/submit.sh sweep slurm/gen_traces.sbatch profiling --batches 3 4 5
python export_lengths.py --traces $GRASS_SCRATCH/traces --split profiling   # login node, seconds
```

The frozen prompt files in `output/data-analysis/prompts/` are part of the repository (10 profiling and 20
evaluation batches of 32 prompts, made by `prepare_prompts.py`, which refuses to overwrite them without
`--force`). Evaluation traces are not generated before the hypothesis freeze on Tue Dec 1, 12:00 Eastern.

`gen_traces.py` writes one parquet file per batch to `$GRASS_SCRATCH/traces` and a `timing.jsonl`; a preempted
job resumes at the first missing batch. One batch of 256 responses took 37 minutes on an L40S (2.0M tokens,
30 responses at the 16,384 cap), so a 6-hour job holds a handful of batches and a sweep is split with
`--batches`. `export_lengths.py` writes the small per-response length tables to `results/lengths/`, which
are committed; the trace files themselves stay in scratch.

## Engine track (worktree A)

The engine is the submodule `output/code/SparseSpec`, which points at the `grass` branch of the fork
`syddu/SparseSpec` (upstream: `sspec-project/SparseSpec`). It compiles CUDA kernels for the card it runs on,
so there is one build per GPU type, each in its own job:

```bash
cd output/data-analysis
slurm/submit.sh timing slurm/engine_build.sbatch                    # L40S
GRASS_GRES=h200:1 slurm/submit.sh sweep slurm/engine_build.sbatch   # H200, on mit_preemptable
```

Each job builds into `$GRASS_SCRATCH/engine/<gpu>/` and then runs a 16-request smoke test with and without
speculation. Look for `BUILD OK` and `SMOKE OK` in `logs/grass-engine-<jobid>.out`. `GRASS_SMOKE_MODES=pillar` reruns the
speculative test only. The authors tested on H100; on an L40S the build and both tests pass (see "Cluster facts"). The H200 build
had not finished when this was written.

## Job rules

All jobs go through `output/data-analysis/slurm/submit.sh`, run from `output/data-analysis`:
`timing` jobs run on `mit_normal_gpu` (at most 2), `sweep` jobs on `mit_preemptable` with `--requeue` (at most 4).
Nothing heavy runs on a login node.
