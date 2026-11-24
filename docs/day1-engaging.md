# Day 1 on Engaging

Everything here is run by Sydney on Engaging. Code is written and tested off-cluster and arrives by `git pull`.
None of these scripts has run on Engaging yet; the first run is the test. Paste any error back and it gets fixed in the repo.

## Once

```bash
ssh <kerberos>@orcd-login.mit.edu   # MIT password and Duo
git clone https://github.com/syddu/grass.git && cd grass
# set GRASS_SCRATCH in scripts/engaging/env.sh to your scratch directory, then:
source scripts/engaging/env.sh
bash scripts/engaging/setup_vllm_env.sh        # stock vLLM 0.12.0 + this package, runs the tests
```

## Data track (worktree B)

```bash
source scripts/engaging/env.sh && source $GRASS_ENV/bin/activate
cd output/data-analysis
python prepare_prompts.py                      # de-duplicate, sample 30 x 32 prompts, write MANIFEST.sha256
git add prompts && git commit -m "Freeze prompt sets" && git push
slurm/submit.sh sweep slurm/gen_traces.sbatch profiling
```

`gen_traces.py` writes one parquet file per batch to `$GRASS_SCRATCH/traces` and a `timing.jsonl`;
a preempted job resumes at the first missing batch when it is requeued.
Send back `timing.jsonl` after the first batch: it replaces the GPU-hour estimates in the plan.

## Engine track (worktree A)

```bash
salloc -p mit_normal_gpu -G l40s:1 -c 8 --mem=64G -t 02:00:00
bash scripts/engaging/setup_engine.sh
```

Engine changes will need a fork of `sspec-project/SparseSpec` that the submodule points to. Create it on GitHub
before the first engine change (Task 9); reading and building work from the upstream repository.

## Job rules

All jobs go through `output/data-analysis/slurm/submit.sh`:
`timing` jobs run on `mit_normal_gpu` (at most 2), `sweep` jobs on `mit_preemptable` with `--requeue` (at most 4).
