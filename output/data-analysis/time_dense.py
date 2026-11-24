#!/usr/bin/env python
"""Task 7, provisional cost model: time plain decoding in stock vLLM (run on a GPU node).

For each batch size B, B identical requests are started together and decode a fixed number of tokens
(``min_tokens = max_tokens``, ``ignore_eos``), streamed. Because all B requests advance one token per
engine iteration, the arrival times of their tokens give the time per iteration as a function of the
context length, for the whole range from the prompt length to the token cap, in one run per batch
size. ``grass.cost_model.iteration_times`` does that reduction and is tested off-cluster.

What this measures and what it does not:
  * Plain decoding in stock vLLM, not the SparseSpec engine. The result is the *provisional* cost
    model; the measured one comes from the engine (profile_engine.py, Task 7).
  * Client-side arrival times in the same process as the engine front end, so each value includes
    vLLM's output handling. Detokenisation is switched off to keep that part small.
  * The number of tokens decoded per batch size is limited so that B contexts fit in KV memory
    (``--kv-token-budget``); otherwise vLLM would preempt requests and the batch would no longer be
    synchronized.

Written against the vLLM 0.11.2 source (AsyncLLM.generate, SamplingParams with output_kind=DELTA).
First run on Engaging on 2026-11-24 (L40S, job 30370036): 396 timing rows, linear fit with 0.7%
held-out error (results/cost_model_provisional_l40s.json).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from grass.cost_model import iteration_times

HERE = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3-1.7B"
SEED = 20261124
TOKEN_CAP = 8192


async def run_batch(engine, prompt_ids: list[int], batch: int, n_tokens: int, tag: str):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    async def one(r: int):
        params = SamplingParams(
            temperature=1.0, top_p=1.0, top_k=-1, max_tokens=n_tokens, min_tokens=n_tokens,
            ignore_eos=True, seed=SEED + r, detokenize=False, output_kind=RequestOutputKind.DELTA)
        events, total = [], 0
        async for out in engine.generate({"prompt_token_ids": prompt_ids}, params, request_id=f"{tag}-{r}"):
            n = len(out.outputs[0].token_ids)
            if n:
                total += n
                events.append((time.perf_counter(), total))
        assert total == n_tokens, f"request {r} produced {total} tokens, expected {n_tokens}"
        return events

    t0 = time.perf_counter()
    events = await asyncio.gather(*(one(r) for r in range(batch)))
    return events, time.perf_counter() - t0


async def main_async(args) -> None:
    import torch
    import vllm
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    prompts = [json.loads(line) for line in (args.prompts / "profiling.jsonl").read_text().splitlines() if line.strip()]
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=MODEL, dtype="bfloat16", seed=SEED, max_model_len=TOKEN_CAP + 2048,
        gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=max(args.batches),
        enable_prefix_caching=False))
    tokenizer = await engine.get_tokenizer()
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompts[0]["prompt_text"]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True)
    prompt_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    env = {"vllm": vllm.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
           "model": MODEL, "prompt_tokens": len(prompt_ids), "kv_token_budget": args.kv_token_budget}
    print(env, flush=True)

    await run_batch(engine, prompt_ids, 8, 256, "warmup")  # discarded: CUDA graphs, allocator, caches

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a") as f:
        for repeat in range(args.repeats):
            for batch in args.batches:
                n_tokens = min(TOKEN_CAP - len(prompt_ids), args.kv_token_budget // batch - len(prompt_ids))
                if n_tokens < 2 * args.bin_tokens:
                    print(f"skip batch {batch}: only {n_tokens} tokens fit", flush=True)
                    continue
                events, wall = await run_batch(engine, prompt_ids, batch, n_tokens, f"b{batch}-r{repeat}")
                rows = iteration_times(events, prompt_tokens=len(prompt_ids), bin_tokens=args.bin_tokens)
                for row in rows:
                    f.write(json.dumps({"batch": batch, "repeat": repeat, **row, "tokens_per_request": n_tokens,
                                        "wall_seconds": round(wall, 2), **env}) + "\n")
                f.flush()
                print(f"batch {batch} repeat {repeat}: {n_tokens} tokens each, {wall:.1f} s, "
                      f"{rows[0]['seconds_per_iteration'] * 1e3:.2f} ms/iter at context {rows[0]['context_lo']}, "
                      f"{rows[-1]['seconds_per_iteration'] * 1e3:.2f} ms/iter at context {rows[-1]['context_lo']}",
                      flush=True)
    engine.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", type=Path, default=HERE / "prompts")
    ap.add_argument("--out", type=Path, required=True, help="JSONL file to append to")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--bin-tokens", type=int, default=256)
    ap.add_argument("--kv-token-budget", type=int, default=250_000,
                    help="total live context tokens allowed across the batch (L40S: about 300K fit)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
