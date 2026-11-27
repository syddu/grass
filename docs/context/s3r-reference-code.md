---
title: "S3R reference implementation: what it contains and what it settles for GRASS"
type: synthesis
created: 2026-11-26
updated: 2026-11-26
tags: [s3r, baseline, scheduler, aimd, verl, engine]
sources:
  - "[[he-2026-s3r]]"
  - "[[zhao-2025-sparsespec]]"
status: draft
author: llm
bibliography: ../../output/bibtex/references.bib
---

# S3R reference implementation

The S3R author sent Sydney a link to a reference implementation on 2026-11-26, with the remark "It will be a little different from how my experiments were done." The link is an anonymized review repository, `https://anonymous.4open.science/r/S3R-7666/`, 945 files, 19 MB zipped. It was read on 2026-11-26 through the browser on Sydney's Mac (the repository archive held in the page's memory; nothing was saved to disk and nothing was run). The cloud sessions' network proxy refuses the host, and the site rate-limits single-file requests after a handful, so the archive endpoint `/api/repo/S3R-7666/zip` is the way to read it.

Everything below is read from source. Nothing was executed, so statements about runtime behaviour are what the code says, not measurements.

## What it is

- A fork of verl (Bytedance copyright notice, Apache-2.0) in which the method is called **SpecTide** ("Efficient Self-Speculative Rollouts for Long-Context Reinforcement Learning"). The top-level README describes the same four parts as the S3R paper: sparse self-drafting, full-attention verification with exact sampling, sparse-context refresh, and KV-state recovery with adaptive admission (the "KV-Aware Scheduler", AIMD).
- `3rdparty/SparseSpec/`: a newer SparseSpec engine than the public one (`sspec-project/SparseSpec` at 5c9616c, which our fork builds on). `serve/scheduler/scheduler.py` is 1,169 lines against 786, `spec_scheduler.py` 951 against 649; new files are `serve/scheduler/dynamic_admission.py` (the AIMD controller, 50 lines), `fully_async_scheduler.py`, `serve/request/logprob_capture.py` and `serve/sampling/fast_fused_op.py`. `kv_cache_ptr/base.py` and `streaming.py` have the same size as the public ones.
- `verl/workers/rollout/sparsespec_rollout/`: the rollout backend that puts the engine behind verl (engine wrapper, HTTP server per replica, weight sync, tensor parallelism over NCCL).
- `recipe/SSRL/`: the paper's main comparison. `hybrid/1B_exp/run_dapo_sparsespec_1.7b.rm_EARLY_D2H_aimd.sh` and `run_dapo_vllm_1.7b.sh` for Qwen3-1.7B, the same pair under `8B_exp/`, and `run_all.sh` (3 steps, no evaluation) and `run_all_official.sh` (200 steps).
- `data/dapo-math-17k.parquet` is included. The evaluation sets AIME26 and ArXiv-Math are not.

## Caveats the repository states about itself

- The install sequence "has not been verified on a fresh GPU environment", and there is no dependency lockfile. It pins vLLM 0.11.0 and transformers 4.56.2 on Python 3.12, PyTorch 2.8.0, CUDA 12.9, and needs a custom FlashInfer fork plus RAFT/RMM. The manuscript reports verl 0.7.0 and vLLM 0.12.0 for the main experiments.
- `recipe/SSRL/README.md` (Chinese) ends with a status section: the recipe was aligned to the paper by source edits only; no tests, benchmarks or training were run on that state of the code.
- The scripts select checkpoints by pass@16; the paper reports pass@1.

## Main recipe settings (Qwen3-1.7B)

| Setting | Value |
|---|---|
| Batch | 256 prompts x 8 responses = 2,048 per step; prompt limit 2,048, response limit 16,384 |
| Sampling in training | temperature 1.0, top-p 1.0, no top-k |
| Hardware in the paper | 8 H100: 4 rollout replicas, tensor parallelism 2 each. The scripts default to 2 GPUs, which is one replica |
| Memory share | `gpu_memory_utilization=0.85` |
| Draft length | `spec_stride=6`, counting proposed tokens; correction or bonus token is extra |
| Sparse budget | 5% of context, at least 192 tokens (`budget_ratio=0.05`, `num_min_budget=192`) |
| Engine | `kv_cache_type=pillar`, `admit_policy=offloading`, `batch_policy=greedy`, `async_cpu=true`, `max_batch_size=256`, `chunk_size=256`, `cuda_graph_mode=lazy`, `SPARSESPEC_EARLY_D2H=0`, `SPARSESPEC_PRE_UPDATE=0`, `CUDA_DEVICE_MAX_CONNECTIONS=8` |
| Admission controller | `dynamic_admission=true`, window 160 to 256, alpha 5, beta 0.7, KV low 0.8, high 0.95, offload threshold 3 |

The code's own defaults for the controller differ from the recipe (beta 0.9, high 0.9, threshold 10, minimum window 128); the recipe overrides them.

## The admission controller, as coded

`serve/scheduler/dynamic_admission.py`, class `DynamicAdmissionController`:

```
if kv_cache_usage < kv_low:           window += alpha
elif kv_cache_usage > kv_high and offloaded_requests > offload_threshold:
                                       window = int(window * beta)
window clamped to [min_window, max_window]
```

How the scheduler uses it (`serve/scheduler/scheduler.py`):

- The window is `max_concurrent_requests`. It is reset at the start of every `run()` (one rollout) to the admission cap the wrapper sets, which is `max_batch_size` (256), then clamped. So each rollout starts at the **upper** end of the range.
- It is updated once per pass of the scheduler loop, after the iteration's bookkeeping.
- `kv_cache_usage` is the sum of `len_kv_cache` over active requests divided by pool capacity in tokens. `offloaded_requests` is the length of the paused list. The comparison is strict, so with threshold 3 the window shrinks only with 4 or more paused.
- The window bounds restores and admissions (`len(active_requests) < max_concurrent_requests`). Lowering it evicts nothing.

## Pause, restore and admit (`admit_policy="offloading"`)

Same code as in the public engine:

- If free KV minus the tokens active requests still need is negative: sort active requests by KV length and pause the **smallest**, skipping requests in the STALL phase; repeat until capacity is non-negative. If every active request is in STALL, wait an iteration.
- Otherwise, if anything is paused and the window allows: restore the **most recently paused** request (`offload_requests[-1]`).
- Only if nothing is paused: admit the first pending request, one per iteration, if the window allows, it fits, and no prefill is in progress.

## How requests reach an engine

- The trainer repeats the prompt batch with `repeat(repeat_times=n, interleave=True)` (`recipe/SSRL/ray_trainer.py`), so the 8 siblings of a prompt are adjacent.
- verl's agent loop splits the batch into contiguous chunks per worker, and each sample is sent to a replica by least-requests load balancing (`verl/experimental/agent_loop/agent_loop.py`, `_choose_server`). With 4 replicas that deals consecutive requests out one per replica, so each engine holds about 2 of a prompt's 8 siblings. With one replica (the scripts' 2-GPU default) one engine holds all 8.
- Each replica's HTTP server collects incoming requests for up to 3 seconds and hands them to the engine in one `generate()` call ("deep pending, no sub-batching"); the scheduler's window decides how many are active.
- The fully asynchronous scheduler exists but is off by default and not used by the main recipe.

The per-replica split was traced in code only. The order inside a replica depends on asynchronous arrival and was not observed.

## Engine differences that matter for our runs

- `MAX_TOTAL_VERIFY_KV_LEN` is 512K (comment: raised from 256K for long sequences). The public engine has 256K, the limit our `step` replay hit.
- CUDA graphs: lazy capture, 14 sizes, upper bound 2.5 times `max_batch_size` (640 at 256).
- Phase assignment for new requests is unchanged (`greedy`, `naive`, `random`); restored requests keep their phase. Draft length is one global `spec_stride`.
- An optional "loose verification" mode can rescue rejected draft tokens by an entropy rule. It is off by default and is not lossless.
- Per-rollout metrics (acceptance rate, KV pages moved, admission window) are logged through `serve/utils.py` and `verl/utils/metric/sparsespec.py`.

## What the README reports

- End-to-end training throughput on DAPO-Math-17K, 8 H100: Qwen3-1.7B 2,308.6 against 3,213.8 tokens/s/GPU (1.39x); Qwen3-8B 964.8 against 1,302.6 (1.35x).
- Runtime ablation, Qwen3-1.7B at 256 requests: the controller moves about 92.8% fewer KV pages per generated token and gives 5.8% more generation throughput than fixed-concurrency offloading.

## Our copy and how it may be used

Sydney decided on 2026-11-26 that the files may be reused and that the report cites the authors (the S3R paper [@he-2026-s3r]; the code is Apache-2.0 and calls the method SpecTide). An unmodified copy is the branch `s3r-reference` of the private repository `syddu/grass`, commit e3c349b, 945 files, pushed from Engaging, where the download also sits in `~/s3r-reference/` on Sydney's account (archive sha256 `898f6210...04e2c`). The branch shares no history with `main` and is never merged into it: `git fetch origin s3r-reference && git checkout s3r-reference`, or read single files with `git show origin/s3r-reference:<path>`.

## What it settles for GRASS

- The plan's reading of S3R's scheduler is right: constants, smallest-KV victim, last-paused-first restore, no admission while anything is paused, siblings submitted adjacent, one global draft length, `greedy` phases.
- One open choice was wrong: the plan started the limit at the lower end; the reference starts each rollout at the upper end. A1 follows the reference.
- The code's backoff condition differs from the paper's. Eq. 18 of the paper backs off when utilization is above the high mark **or** more than `O_th` requests are paused ("high utilization or an excessive backlog"); `DynamicAdmissionController.update` requires **both**. Which one the paper's runs used is not known. Simulated on the 10 profiling batches in R1 with measured costs (scratch run of `headroom.py`'s setup, 2026-11-26; mean completion time of A1, F2, F2c): plan's version 614.8, 602.4, 591.8 s; paper's rule starting high: identical; the code's rule 613.0, 602.5, 591.2 s; no controller 612.4, 604.9, 590.7 s. So A1 moves by at most 0.4%, the gain of F2 over A1 is 2.0% under the paper's rule, 1.7% under the code's and 1.2% with no controller, and the gain with true lengths is 3.75%, 3.55% and 3.55%. In R1 the controller is worth nothing by itself, against the authors' 5.8% at their scale.
- Nothing in the code does what GRASS proposes: no group-aware admission, no length prediction, no priority among pending or paused requests, no draft-length control.
- The authors' own gain from admission control over a fixed limit is 5.8%. Our headroom table puts the fixed-limit baseline 7 to 10% above the lower bound in R1, so the two numbers are of the same order.
- The verl integration exists, so a short training run no longer needs an integration of our own, only an install.

## Open

- Whether a file of theirs goes into the public engine fork `syddu/SparseSpec`. Reuse is allowed (below), but the reference is an unreleased, anonymized review copy and that fork is public, so this waits for Sydney's word; until then code in the fork is written to the reference's behaviour.
- Whether the reference engine builds on Engaging (glibc 2.28, vLLM pin). Time-boxed after Dec 3 (plan, F9).
