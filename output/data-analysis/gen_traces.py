#!/usr/bin/env python
"""Task 4, step 2: dense traces with stock vLLM (run on a GPU node).

For every prompt in ``prompts/<split>.jsonl`` this samples 8 responses at
temperature 1.0 (no top-p, no top-k), thinking enabled, token cap 16,384, and
stores token ids, the log-probability of every sampled token, the finish reason
and the seed, in the trace schema of ``grass.schemas.TraceRow``.

One parquet file per batch is written to ``--out`` so an interrupted or
preempted job resumes where it stopped.

Written against the vLLM 0.11.2 offline API (``LLM.generate`` with
``SamplingParams``) and first run on Engaging on 2026-11-24: profiling batch 0
took 37 minutes on an L40S (2.0M tokens). The checks at the bottom of
``generate_batch`` fail loudly if the API returns something else.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from grass.schemas import TRACE_COLUMNS, TraceRow

# Defaults are relative to this file, so the script behaves the same from any directory.
HERE = Path(__file__).resolve().parent

MODEL = "Qwen/Qwen3-1.7B"
SAMPLES_PER_PROMPT = 8
TOKEN_CAP = 16384
BASE_SEED = 20261124


def response_seed(split: str, batch_id: int, prompt_id: int, offset: int = 0) -> int:
    """One seed per prompt; vLLM derives the 8 samples of a request from it. ``offset`` > 0 gives an
    independent second set of answers to the same prompts (the per-prompt length estimate used for
    placement, which must not come from the answers that are replayed)."""
    return BASE_SEED * 100000 + offset * 1_000_000 + (0 if split == "profiling" else 50000) + batch_id * 100 + prompt_id


def load_prompts(path: Path) -> pd.DataFrame:
    return pd.DataFrame([json.loads(line) for line in path.read_text().splitlines() if line.strip()])


def generate_batch(llm, tokenizer, prompts: pd.DataFrame, split: str, batch_id: int, offset: int = 0) -> list[TraceRow]:
    from vllm import SamplingParams

    texts, params = [], []
    for rec in prompts.itertuples():
        messages = [{"role": "user", "content": rec.prompt_text}]
        texts.append(tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True))
        params.append(SamplingParams(
            n=SAMPLES_PER_PROMPT, temperature=1.0, top_p=1.0, top_k=-1,
            max_tokens=TOKEN_CAP, logprobs=1,
            seed=response_seed(split, batch_id, rec.prompt_id, offset),
            skip_special_tokens=False))
    outputs = llm.generate(texts, params)

    rows = []
    for rec, par, out in zip(prompts.itertuples(), params, outputs):
        assert len(out.outputs) == SAMPLES_PER_PROMPT, "vLLM returned a different number of samples"
        assert len({tuple(c.token_ids) for c in out.outputs}) > 1, \
            "all samples of a prompt are identical: the per-sample seeds are not being varied"
        for s, comp in enumerate(out.outputs):
            ids = list(comp.token_ids)
            assert comp.logprobs is not None and len(comp.logprobs) == len(ids), "missing per-token logprobs"
            lps = [float(step[tok].logprob) for tok, step in zip(ids, comp.logprobs)]
            assert comp.finish_reason in ("stop", "length"), f"unexpected finish_reason {comp.finish_reason}"
            rows.append(TraceRow(
                split=split, batch_id=batch_id, prompt_id=int(rec.prompt_id), sample_id=s,
                dataset_index=int(rec.dataset_index), seed=int(par.seed),
                prompt_tokens=len(out.prompt_token_ids), token_ids=ids, logprobs=lps,
                finish_reason=comp.finish_reason, token_cap=TOKEN_CAP))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["profiling", "evaluation"], required=True)
    ap.add_argument("--prompts", type=Path, default=HERE / "prompts")
    ap.add_argument("--out", type=Path, required=True, help="directory in scratch storage")
    ap.add_argument("--batches", type=int, nargs="*", help="batch ids to run (default: all missing)")
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="1 for the independent estimate traces (write them to another --out directory)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=32,
                    help="responses decoded at once. 32 keeps 16K-token responses inside an L40S's KV "
                         "memory most of the time; vLLM preempts and recomputes when it does not fit, "
                         "which wastes time but does not change the samples (the per-request random "
                         "generator is kept across preemption, read in the 0.11.2 source)")
    args = ap.parse_args()

    prompts = load_prompts(args.prompts / f"{args.split}.jsonl")
    todo = args.batches if args.batches else sorted(prompts.batch_id.unique())
    args.out.mkdir(parents=True, exist_ok=True)
    todo = [b for b in todo if not (args.out / f"{args.split}-batch{b:02d}-16k.parquet").exists()]
    if not todo:
        print("nothing to do")
        return

    import torch
    import vllm
    from vllm import LLM

    env = {"vllm": vllm.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    print(env, flush=True)
    llm = LLM(model=MODEL, dtype="bfloat16", seed=BASE_SEED, max_num_seqs=args.max_num_seqs,
              gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=TOKEN_CAP + 2048,
              disable_log_stats=False)
    env["max_num_seqs"] = args.max_num_seqs

    def preemptions():
        """Cumulative preemption count from vLLM's metrics, or None if this build does not report it."""
        try:
            return int(sum(m.value for m in llm.get_metrics() if m.name == "vllm:num_preemptions"))
        except Exception:  # metrics are a convenience here, never a reason to lose a batch
            return None

    tokenizer = llm.get_tokenizer()

    for b in todo:
        if (args.out / f"{args.split}-batch{b:02d}-16k.parquet").exists():
            print(f"batch {b} was written by another job, skipping", flush=True)
            continue
        t0 = time.time()
        rows = generate_batch(llm, tokenizer, prompts[prompts.batch_id == b], args.split, int(b), args.seed_offset)
        df = pd.DataFrame([{c: getattr(r, c) for c in TRACE_COLUMNS} for r in rows])
        tmp = args.out / f".{args.split}-batch{b:02d}-16k.parquet.tmp"
        df.to_parquet(tmp, index=False)
        tmp.rename(args.out / f"{args.split}-batch{b:02d}-16k.parquet")
        n_tok = int(df.token_ids.map(len).sum())
        timing = {"split": args.split, "batch_id": int(b), "responses": len(df), "tokens": n_tok,
                  "seconds": round(time.time() - t0, 1),
                  "cap_hits_16k": int((df.finish_reason == "length").sum()),
                  "preemptions_so_far": preemptions(), **env}
        with (args.out / "timing.jsonl").open("a") as f:
            f.write(json.dumps(timing) + "\n")
        print(timing, flush=True)


if __name__ == "__main__":
    main()
