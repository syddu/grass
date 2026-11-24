---
title: "SparseSpec engine notes: what the public code does"
type: synthesis
created: 2026-11-24
updated: 2026-11-24
tags: [engine, sparsespec, scheduler, kv-offload, baseline]
sources:
  - "[[zhao-2025-sparsespec]]"
  - "[[he-2026-s3r]]"
status: draft
author: llm
bibliography: ../../output/bibtex/references.bib
---

# SparseSpec engine notes

Read on 2026-11-24 from the fork `syddu/SparseSpec` at commit `5c9616c` (identical to upstream `sspec-project/SparseSpec` `main` at fork time). Most of this was read in the code; what has been run on Engaging since is under "Hardware". Items marked "to check on the cluster" are open. Related pages: [[first-headroom-look]], [[sparsespec]], [[unified-batch-scheduler]], [[kv-cache-offload]], [[kv-aware-aimd-scheduler]].

## Shape of the engine

- It is an offline batch runner, not a server. `serve/run.py` builds a list of `Request` objects and calls `SpecScheduler.run(reqs)`; there is no HTTP API and no streaming, so nothing outside the process can steer admission. The vLLM fork under `3rdparty/vllm` serves the baselines only.
- Entry: `torchrun --standalone --nproc_per_node=<tp> run.py` with flags `--model_name`, `--max_batch_size`, `--admit_policy {naive,oracle,offloading}`, `--batch_policy {naive,random,greedy}`, `--kv_cache {full,streaming,pillar}`, `--spec_stride`, `--budget_ratio`, `--num_min_budget`, `--temperature`, `--clip_length`, `--mem_fraction`, `--chunk_size`, `--cuda_graph`, `--async_cpu`, `--dataset_name {aime,math500,gpqa-diamond}`, `--num_requests`, `--result_dir`.
- `--kv_cache full` is plain decoding in the same engine, so the dense arm A0 and the speculative arms share one code path and one set of kernels apart from sparse attention.
- Prompts come from three hard-coded datasets and are tokenized without a chat template (`get_req_queue`). Our batches need a new loader that reads the frozen prompt sets.
- Seeding is global (`setup_seed(330)`); there is no per-request seed.

## Admission, pausing and restoring (`serve/scheduler/scheduler.py`, `admit_requests`, policy `offloading`)

- New requests: at most one per iteration, always `pending_requests[0]`, and only if no request is offloaded, no request is still prefilling, the batch is below `max_batch_size`, and the prompt fits in free KV. The order of the pending list is therefore the admission order, first come, first served. An admission hook only has to choose which index of `pending_requests` to take.
- Pause victim: when free KV is short, active requests are sorted by KV length and the smallest non-stalled one is offloaded to host memory. The public code already uses the smallest-KV rule that S3R describes; the SparseSpec paper's "FIFO" wording does not match this code.
- Restore: the most recently offloaded request is restored first (last in, first out), one at a time, when its KV fits. New requests are admitted only when nothing is offloaded, which is S3R's "restore before admit".
- Concurrency: a fixed `max_batch_size`. There is no AIMD controller; S3R's controller has to be added (the limit can simply replace `max_batch_size` in these conditions).

## Speculation

- One global draft length, `spec_stride`. A new request gets a starting phase (`cur_spec_idx`) by `batch_policy`: `random`, or `greedy` (least-loaded phase bucket, the paper's unified scheduler). The bucket histogram has `spec_stride + 1` entries. Per-request draft lengths are not supported: the bucket logic, the end-of-sequence scan (`spec_stride + 1` last tokens) and the sampler limit `MAX_SPEC_LEN` all assume one value.
- No path runs one request without speculation inside a speculative batch. A per-batch switch means changing `kv_cache`/`spec_stride` at run time; a per-rollout draft length of 0 is new engine work.
- Sparse budget: `max(num_min_budget, int(len_kv * budget_ratio))`, default minimum 128 in the example script; S3R uses 192.
- Delayed verification (`--async_cpu`): requests in `VERIFY` are finished in a `STALL` state one iteration later.

## Stopping

- A request ends on an end-of-sequence token or when its KV length reaches `len_oracle_ctx`, which is set from the per-request `desired_output_length`. Per-request output caps therefore exist already; ignoring end-of-sequence (needed for length-forced replay) and committing recorded tokens (token-forced replay) are small changes in `is_request_complete` and `verify_outputs`.

## Hardware

- `scripts/example-single.sh` sets `TORCH_CUDA_ARCH_LIST="9.0a"` (H100). An L40S is architecture 8.9; our build sets `8.9` there and compiles in about 6 minutes (torch 2.8.0+cu129, FlashInfer 0.2.14.post1, `transformers` below 5, because the engine reads a top-level `rope_theta` that version 5 removed).
- Run on an L40S on 2026-11-24 (16 requests of the engine's AIME example, 2,048-token cap; a smoke test, not a result). Unpatched, the attention kernel does not start: `TwoStageHolisticPlan` in the FlashInfer fork (`include/flashinfer/attention/scheduler.cuh`) asks for two thread blocks per SM whenever the head dimension is below 256, and the kernel is launched cooperatively, so both must fit at once. Each needs about 70 KB of shared memory at head dimension 128, which fits twice on an H100 or H200 but once on an L40S (about 100 KB per SM); the error is "too many blocks in cooperative launch". `scripts/engaging/patches/flashinfer-ctas-per-sm.patch` in `syddu/grass` asks the device for its shared memory per SM and uses one block where two do not fit. With it, plain decoding (`--kv_cache full`) runs: 1,510 output tokens per second for the 16 requests.
- The speculative path (`--kv_cache pillar`) then ran out of GPU memory during CUDA graph capture. The KV pool is sized as `total memory x mem_fraction - model size` before the graphs are captured, and at the default 0.9 only 135 MB was left on the 44 GB card. Our jobs set `--mem_fraction 0.80` on an L40S, and with it the speculative smoke test passes (job 30374450): the engine reports a 35.5 GB share, a 3.17 GB model and a KV pool of 32.35 GB, 295K tokens. In that run (draft length 6, budget ratio 0.05, minimum budget 192) 84.6% of drafted tokens were accepted and output throughput was 1,277 tokens per second, below plain decoding's 1,510 on the same 16 requests, as expected at so small a KV volume; neither number is a result. The captured CUDA graphs were 52% padding, which is to check before timing runs. Every arm on a card has to use the same memory share.
- `serve/model/model_perf.py` knows only H200, H100 and A100 and asserts on any other GPU name, but nothing calls `ModelPerf.initialize` in a normal run: its only caller was the `--perf_sim` path, which `run.py` now rejects as deprecated. No L40S entry is needed.
- The only vLLM dependency of the engine itself is `serve/distribute/custom_all_reduce.py` (`from vllm import _custom_ops`), imported at module level by `communicator.py`. With `tp_ranks=1` no communicator is created, so the fork's `grass` branch (commit 1e0ad7f) imports it lazily and single-GPU builds skip the vLLM fork.
- The top-k kernel includes raft headers and links `librmm.so`, both looked up under `$CONDA_PREFIX`, so the engine needs a conda environment, not a plain virtualenv.
- `run_inference(reqs=...)` in `serve/run.py` is callable as a library function with our own `Request` list (`token_ids`, `desired_output_length`), which is the entry point for replay.

## What this means for the plan

- The S3R-style baseline needs three additions on top of the public code: the AIMD limit, S3R's minimum budget of 192 and draft length 6, and our batch loader. Its admission order, pause victim and restore-before-admit are already what the code does.
- Admission by engine hook is a small change. The client-side controller cannot drive this engine, only stock vLLM.
- Per-rollout draft length is the expensive part and stays conditional (fallback F4 in the plan).
