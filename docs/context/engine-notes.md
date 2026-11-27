---
title: "SparseSpec engine notes: what the public code does"
type: synthesis
created: 2026-11-24
updated: 2026-11-26
tags: [engine, sparsespec, scheduler, kv-offload, baseline]
sources:
  - "[[zhao-2025-sparsespec]]"
  - "[[he-2026-s3r]]"
status: draft
author: llm
bibliography: ../../output/bibtex/references.bib
---

# SparseSpec engine notes

Read on 2026-11-24 from the fork `syddu/SparseSpec` at commit `5c9616c` (identical to upstream `sspec-project/SparseSpec` `main` at fork time). Most of this was read in the code; what has been run on Engaging since is under "Hardware". Items marked "to check on the cluster" are open. The fork's `grass` branch (commit `c795e99`) adds three things that are off unless asked for: a per-iteration log, an option to ignore end-of-sequence tokens, and a setting for the size of the host KV store. Related pages: [[first-headroom-look]], [[sparsespec]], [[unified-batch-scheduler]], [[kv-cache-offload]], [[kv-aware-aimd-scheduler]].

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
- Concurrency: a fixed `max_batch_size`. There is no AIMD controller; S3R's controller has to be added (the limit can simply replace `max_batch_size` in these conditions). The authors' reference implementation does exactly this, with a `max_concurrent_requests` that their controller updates once per iteration; its rule, constants and start value are in [[s3r-reference-code]].

## Speculation

- One global draft length, `spec_stride`. A new request gets a starting phase (`cur_spec_idx`) by `batch_policy`: `random`, `greedy` (least-loaded phase bucket, the paper's unified scheduler) or `naive` (the most-loaded bucket, so requests draft, verify and wait in the same iterations). Its first cycle is shortened to fit that phase. A restored request keeps the phase it was paused in under every policy (`add_request(..., is_restore=True)`), and one request is admitted per iteration, so with `greedy` a batch whose requests arrive together is still mixed over the phases. `naive` matches the common phase only for admissions during the first k - 1 draft steps of the cycle; at draft length 6 about 3 of 8 new requests end up one to three steps off and stay there. The fork adds `step` (`serve/scheduler/step_policy.py`, commit 547005c): a request at the start of a cycle takes the common phase (shortened cycle) or is set aside for one or two iterations while the others verify or wait, and a restored request with drafts in flight waits at most one cycle with its KV on the GPU. A waiting request stays in `offload_requests`, marked by `restore_wait`. Not yet run on a GPU. The bucket histogram has `spec_stride + 1` entries. Per-request draft lengths are not supported: the bucket logic, the end-of-sequence scan (`spec_stride + 1` last tokens) and the sampler limit `MAX_SPEC_LEN` all assume one value.
- No path runs one request without speculation inside a speculative batch. A per-batch switch means changing `kv_cache`/`spec_stride` at run time; a per-rollout draft length of 0 is new engine work.
- Sparse budget: `max(num_min_budget, int(len_kv * budget_ratio))`, default minimum 128 in the example script; S3R uses 192.
- The authors' evaluation script (`scripts/eval_specgen.sh`) runs `--batch_policy greedy`, `--admit_policy offloading`, draft length 8, minimum budget 192, budget ratio 0.05 and at most 128 active requests, with CUDA graphs and `--async_cpu`. Our engine runs use that configuration with the draft length varied; the 16-request smoke tests ran with the command-line default `random`.
- Delayed verification (`--async_cpu`): requests in `VERIFY` are finished in a `STALL` state one iteration later.

## What one iteration costs (`spec_scheduler.py`, `prepare_forward_inputs`; `graph_model.py`)

- With `--async_cpu` a request's cycle is `k` draft iterations, one verify iteration and one iteration in `STALL` in which it sends nothing through the model: `k + 2` iterations for at most `k + 1` tokens. If every active request is in `STALL` the iteration has no forward pass at all.
- A draft step sends one token and reads the sparse selection, `max(num_min_budget, 5% of the cache)` KV tokens. A verify step sends `k + 1` tokens (the drafts and the bonus token) and reads the whole cache. Whether those `k + 1` tokens cost `k + 1` times a plain decoding step over the same cache, or little more than one, is not visible in the code; it depends on whether attention is limited by reading the cache or by arithmetic per query. The first simulation shows that this decides whether speculation pays ([[first-headroom-look]]), and the timing runs measure it.
- The forward pass replays CUDA graphs captured for 1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512 and 640 query tokens. An iteration's query tokens are padded up to the next captured size when that is less than double; above 640, or when the padding would be larger, the pass runs without a graph. With 128 speculating requests at draft length 6 an iteration has about 96 draft tokens and 112 verify tokens, 208 in all, and runs as 256. The cost per query token is therefore a step function, which explains the 52% padding in the smoke test (16 requests give 12 to 30 query tokens, run as 16 or 32).
- The scheduler loop is Python and walks the list of active requests several times per iteration, so part of the fixed cost per iteration grows with the number of active requests.
- The loop already takes the wall time of each iteration but only sends it to wandb. The fork's log (`GRASS_ITER_LOG=<file>`, `serve/scheduler/iter_log.py`) writes one row per iteration: stage times, and requests, query tokens and KV tokens loaded by request state. `profile_engine.py` in `syddu/grass` runs the engine with it and `grass.engine_cost` fits the cost model on the result. With `--async_cpu` the forward pass of iteration `j` is issued without waiting and waited for in iteration `j + 1`, so its GPU time appears one row later.

## Stopping

- A request ends on an end-of-sequence token or when its KV length reaches `len_oracle_ctx`, which is set from the per-request `desired_output_length`. Per-request output caps therefore exist already. The fork adds `--ignore_eos` (`run_inference(ignore_eos=True)`), which empties the list of stop tokens so that every request runs to its own length: that is length-forced replay. The engine still samples its own tokens, and a response that reaches a stop token keeps generating text the model would not normally produce, so acceptance rates from a length-forced run are not clean. Committing recorded tokens (token-forced replay) would be a change in `verify_outputs` and is not done.
- A speculating request can overshoot its length by up to `k` tokens, because completion is checked after a verify step.

## Hardware

- `scripts/example-single.sh` sets `TORCH_CUDA_ARCH_LIST="9.0a"` (H100). An L40S is architecture 8.9; our build sets `8.9` there and compiles in about 6 minutes (torch 2.8.0+cu129, FlashInfer 0.2.14.post1, `transformers` below 5, because the engine reads a top-level `rope_theta` that version 5 removed).
- Run on an L40S on 2026-11-24 (16 requests of the engine's AIME example, 2,048-token cap; a smoke test, not a result). Unpatched, the attention kernel does not start: `TwoStageHolisticPlan` in the FlashInfer fork (`include/flashinfer/attention/scheduler.cuh`) asks for two thread blocks per SM whenever the head dimension is below 256, and the kernel is launched cooperatively, so both must fit at once. Each needs about 70 KB of shared memory at head dimension 128, which fits twice on an H100 or H200 but once on an L40S (about 100 KB per SM); the error is "too many blocks in cooperative launch". `scripts/engaging/patches/flashinfer-ctas-per-sm.patch` in `syddu/grass` asks the device for its shared memory per SM and uses one block where two do not fit. With it, plain decoding (`--kv_cache full`) runs: 1,510 output tokens per second for the 16 requests.
- The speculative path (`--kv_cache pillar`) then ran out of GPU memory during CUDA graph capture. The KV pool is sized as `total memory x mem_fraction - model size` before the graphs are captured, and at the default 0.9 only 135 MB was left on the 44 GB card. Our jobs set `--mem_fraction 0.80` on an L40S, and with it the speculative smoke test passes (job 30374450): the engine reports a 35.5 GB share, a 3.17 GB model and a KV pool of 32.35 GB, 295K tokens. In that run (draft length 6, budget ratio 0.05, minimum budget 192) 84.6% of drafted tokens were accepted and output throughput was 1,277 tokens per second, below plain decoding's 1,510 on the same 16 requests, as expected at so small a KV volume; neither number is a result. The captured CUDA graphs were 52% padding, which is to check before timing runs. Every arm on a card has to use the same memory share.
- Host memory for offloaded KV (`KVPool.__init__` in `serve/model/model.py`, read in the code, not yet run at this size). The engine allocates a pinned host store of 1.5 GPU pools when it starts. One KV token of Qwen3-1.7B is 112 KiB (28 layers, 8 KV heads, head dimension 128, keys and values, 2 bytes each), so the store is about 47 GiB on an L40S (pool 302,000 tokens, which the engine prints as "295K" in units of 1,024) and about 180 GiB on an H200 (pool about 1.15M tokens), more than our engine jobs request. Two consequences. First, KV in flight is bounded by 2.5 pools. With 128 requests in flight at up to 8,192 tokens, R1 on an L40S could in the worst case hold 1.07M tokens, 3.5 pools; but the engine admits nothing new while a request is paused, and in the simulator the host store peaks at about 0.5 pools for profiling batch 0 at every draft length ([[first-headroom-look]]). Second, the checks for "out of memory" are `assert` statements and the authors' scripts, like ours, run with `PYTHONOPTIMIZE=1`, which removes them, so running out shows up as an `IndexError` from an empty free list. The fork reads `GRASS_HOST_KV_FACTOR` (default 1.5); `engine_env.sh` sets 0.5 on an H200, where 128 requests fit in the GPU pool, and keeps 1.5 on an L40S. Every replay records the smallest number of free host pages it saw, which is the measurement of this margin. The simulator has a host limit (`SimConfig.host_budget`); a policy that keeps more requests in flight has to stay inside it.
- `serve/model/model_perf.py` knows only H200, H100 and A100 and asserts on any other GPU name, but nothing calls `ModelPerf.initialize` in a normal run: its only caller was the `--perf_sim` path, which `run.py` now rejects as deprecated. No L40S entry is needed.
- The only vLLM dependency of the engine itself is `serve/distribute/custom_all_reduce.py` (`from vllm import _custom_ops`), imported at module level by `communicator.py`. With `tp_ranks=1` no communicator is created, so the fork's `grass` branch (commit 1e0ad7f) imports it lazily and single-GPU builds skip the vLLM fork.
- The top-k kernel includes raft headers and links `librmm.so`, both looked up under `$CONDA_PREFIX`, so the engine needs a conda environment, not a plain virtualenv.
- `run_inference(reqs=...)` in `serve/run.py` is callable as a library function with our own `Request` list (`token_ids`, `desired_output_length`), which is the entry point for replay.

## What this means for the plan

- The S3R-style baseline needs three additions on top of the public code: the AIMD limit, S3R's minimum budget of 192 and draft length 6, and our batch loader (`profile_engine.py` now builds requests from the frozen prompt sets with the chat template of the traces). Its admission order, pause victim and restore-before-admit are already what the code does.
- Admission by engine hook is a small change. The client-side controller cannot drive this engine, only stock vLLM.
- Per-rollout draft length is the expensive part and stays conditional (fallback F4 in the plan).
