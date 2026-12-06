# Poster results table

Made by `output/data-analysis/poster_table.py` from everything on `main` (re-run it to refresh:
`cd output/data-analysis && PYTHONPATH=../code python poster_table.py`).

## Files

- `speedups.csv`: one row per batch × GPU count × method.
- `summary.csv`: mean over batches per split × method × GPU count (used rows only), with standard error
  (`se`), min, max and the batches covered (p3 = profiling batch 3, e3 = evaluation batch 3). Split
  `profiling+evaluation` pools both.

## Columns of speedups.csv

| column | meaning |
|---|---|
| split | `profiling` (batches 0-9 of the profiling prompts) or `evaluation` (batches 0-9 of the evaluation prompts, the final-report runs of `slurm/queue.sh`) |
| batch | batch 0-9 of that split (32 prompts × 8 answers, Qwen3-1.7B, DAPO-Math, forced lengths) |
| gpus | GPUs the batch is split over (each GPU replayed on one L40S; rollout time = slowest GPU) |
| method | see below |
| s3r_seconds | S3R rollout time (draft length 6, answers dealt to GPUs in turn) |
| method_seconds | the method's rollout time |
| speedup_pct | S3R time / method time − 1, in %. Positive = faster than S3R |
| kind | `measured` (GPU) or `simulated` (cost model) |
| used | 1 = in the poster numbers; 0 = excluded (reason in `excluded`) |
| excluded | why a row is left out: slowest GPU still learning its step costs, slow node (>10% slower per step than the median of the other GPUs, from 2 GPUs up), or superseded by a rerun |
| source | result directory (`results/adaptive_test/<dir>`, the halves `-h1`/`-h2` of a 32-GPU job counted as one, or `results/engine_timing/l40s-mg[-eval][-r2]`) |

## Methods (proposal names)

- **group-aware**: group-aware scheduling with draft length 6 (balance each GPU's estimated work; `prompt_est` at ≥8 GPUs, `groups_est` at ≤4). Measured against S3R in the same k6 replay set.
- **adaptive draft length**: adaptive draft length (2-8, with direct decoding) on S3R's split. S3R from the same job.
- **both independently**: group-aware scheduling + adaptive draft length. S3R from the same job.
- **joint (GRASS)**: joint optimization. S3R from the same job.
- **verl split + speculation (draft 6)**: S3R's speculation but verl's default split (all of a prompt's answers on one GPU). Shows the cost of co-locating a prompt's answers. At 32 GPUs (profiling batches) it comes from its own job, compared with S3R from the group-aware job.
- **plain verl (no speculation, verl split)**: what verl runs by default, measured (1 GPU: batches 0, 7, 8; 2-32 GPUs: the shared-queue runs as they finish).
- **plain verl, simulated (no speculation, verl split)**: the same, simulated at 2-32 GPUs (cost model fitted on separate timing runs, calibrated ×0.975, within ~2.5% of measured plain-decoding shares at 4 and 32 GPUs); the poster used these. Here `speedup_pct` is negative because S3R is faster: S3R's speed-up over plain verl = method_seconds / s3r_seconds − 1.

At 1 GPU placement does not matter, so both independently and joint equal adaptive draft length (not listed).

## Caveats

- Single runs per batch; S3R itself varies ~1-3% between jobs, so compare within a row (same job).
- Batches 0-9 are profiling batches: exploratory, not the pre-registered confirmatory test.
- Still running when this was made: batch 9 for adaptive / both / joint, group-aware at 32 GPUs for batches 4, 7, 8, 9, Rebecca's batch 8 rerun at 1, 2, 4 GPUs. Re-run the script when they land.
