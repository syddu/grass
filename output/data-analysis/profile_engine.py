#!/usr/bin/env python
"""Task 7, measured cost model: one run of the SparseSpec engine with its per-iteration log.

Run on a GPU node inside the engine's conda environment (``slurm/engine_profile.sbatch`` does that).
One call is one engine run; the engine cannot be started twice in one process.

Two kinds of run:

``grid``    ``--batch`` requests are submitted together and each decodes exactly ``--tokens``
            tokens (the engine's stop tokens are ignored). Context length grows from the prompt
            length to the prompt length plus ``--tokens`` during the run, so one run covers a
            whole range of context lengths at one batch size. ``--tokens`` is limited so that all
            contexts fit in GPU KV memory and nothing is offloaded.
``replay``  the 256 requests of one profiling batch, in group order (prompt 0 samples 0 to 7, then
            prompt 1, ...), at most ``--batch`` active, with the engine's own admission and
            offloading. ``--lengths forced`` gives every request the length its dense trace had
            under the token cap and ignores stop tokens; ``--lengths natural`` lets the engine stop
            at its own stop tokens or at the cap.

``--mode full`` is plain decoding, ``--mode pillar`` sparse self-speculation with draft length
``--stride``. Everything else is fixed here and is the configuration of the authors' evaluation
script (``scripts/eval_specgen.sh``: greedy phase assignment, offloading, minimum sparse budget 192,
sparse ratio 0.05, asynchronous CPU scheduling, CUDA graphs), at temperature 1.0.

What a run leaves behind:
  <scratch dir>/<name>/iter_log.npz     one row per engine iteration (large, stays in scratch)
  <scratch dir>/<name>/engine/          the engine's own summary and outputs
  <results dir>/<name>.csv              the iteration log reduced to windows of 64 iterations
  <results dir>/<name>.json             configuration, totals, per-request lengths, checks
  <results dir>/<name>-spec.npz         drafted and accepted tokens per request and cycle (engine
                                        fork with the GRASS counters only; see ``spec_record``)
The last two are small and are committed. A run whose ``.json`` exists is skipped, so a requeued
job continues where it stopped.

What these runs do not give:
  * In a forced-length run a response that reaches a stop token keeps generating. The text after
    that point is not what the model would normally produce, so the acceptance rate of such a run
    describes this artificial text in part. The ``first_stop`` list in the ``.json`` says where each
    response would have stopped. Iteration times do not depend on the text.
  * The engine samples its own tokens. A replay reproduces the lengths of the trace (when forced),
    not its text.

Only the standard library, numpy, transformers and the engine are imported: the engine environment
has neither pandas nor this repository's package installed. ``grass.engine_log`` is loaded from the
source tree for the same reason.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
from grass import engine_log  # noqa: E402  (numpy only)

MODEL = "Qwen/Qwen3-1.7B"
TOKEN_CAP = 8192
SAMPLES_PER_PROMPT = 8
PROMPTS_PER_BATCH = 32
WINDOW = 64
ENGINE = dict(admit_policy="offloading", batch_policy="greedy", chunk_size=2048, temperature=1.0,
              dtype="bfloat16", budget_ratio=0.05, num_min_budget=192, cuda_graph=True, async_cpu=True,
              tp_ranks=1)
STOP_TOKENS = ("<|endoftext|>", "<|im_end|>")


def run_name(args) -> str:
    arm = "full" if args.mode == "full" else f"k{args.stride:02d}"
    if args.kind == "grid":
        name = f"grid-b{args.batch:03d}-{arm}" + (f"-t{args.tokens}" if args.tokens else "")
    else:
        name = f"replay-b{args.batch_id:02d}-{args.lengths}-{arm}"
        if getattr(args, "subset", ""):
            p, q = (int(x) for x in args.subset.split(","))
            name += f"-p{p:02d}s{q:02d}"
        if getattr(args, "shards", 1) > 1:
            name += f"-n{args.shards}{args.placement}-g{args.shard}"
    policy = getattr(args, "batch_policy", "greedy")
    name = name if policy == "greedy" or args.mode == "full" else f"{name}-{policy}"
    rule = getattr(args, "draft_rule", "")
    name = f"{name}-d{rule.replace(':', 'x')}" if rule and args.mode != "full" else name
    adaptive = getattr(args, "adaptive", "")
    if adaptive and args.mode != "full":   # "2-8+plain,force=0/6" -> "-a2-8p"; --run-tag tells variants apart
        name += "-a" + adaptive.split(",")[0].replace("+plain", "p")
    if getattr(args, "temperature", None) is not None:
        name += f"-temp{args.temperature:g}"
    return name + (f"-{args.run_tag}" if getattr(args, "run_tag", "") else "")


def load_prompts(path: Path, batch_id: int) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = sorted((r for r in rows if r["batch_id"] == batch_id), key=lambda r: r["prompt_id"])
    if [r["prompt_id"] for r in rows] != list(range(PROMPTS_PER_BATCH)):
        raise ValueError(f"{path}: batch {batch_id} does not have prompts 0..{PROMPTS_PER_BATCH - 1}")
    return rows


def load_lengths(path: Path, batch_id: int) -> list[dict]:
    """Rows of a length table (export_lengths.py) for one batch, in group order."""
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["batch_id"]) == batch_id]
    rows.sort(key=lambda r: (int(r["prompt_id"]), int(r["sample_id"])))
    want = [(p, s) for p in range(PROMPTS_PER_BATCH) for s in range(SAMPLES_PER_PROMPT)]
    if [(int(r["prompt_id"]), int(r["sample_id"])) for r in rows] != want:
        raise ValueError(f"{path}: batch {batch_id} is not a complete 32 x 8 batch")
    return rows


def grid_tokens(batch: int, longest_prompt: int, kv_token_budget: int, token_cap: int = TOKEN_CAP) -> int:
    """Tokens each request decodes in a grid run: up to the cap, less if the contexts would not fit.

    Each speculating request can hold a few uncommitted tokens on top of its context; the 16 tokens
    of slack per request cover draft lengths up to 15.
    """
    return min(token_cap, kv_token_budget // batch - longest_prompt - 16)


def joint_plan(args, rows) -> tuple[list, dict]:
    """GRASS-J (grass/joint.py): shares and this share's tail draft length from one cost model, on per-prompt
    estimates only: the upper quartile of the prompt's answer lengths in an independent trace
    (--estimate-table) and its mean tokens per cycle in an independent replay (--acceptance-table, from
    acceptance_table.py). Nothing from the answers being replayed is used."""
    import numpy as np
    from grass import joint
    if not getattr(args, "estimate_table", "") or not getattr(args, "acceptance_table", ""):
        raise ValueError("placement joint_est needs --estimate-table and --acceptance-table")
    lengths: dict[int, list[int]] = {}
    for r in load_lengths(Path(args.estimate_table), args.batch_id):
        lengths.setdefault(int(r["prompt_id"]), []).append(min(int(r["length"]), TOKEN_CAP))
    with Path(args.acceptance_table).open() as f:
        tpc = {int(r["prompt_id"]): float(r["tokens_per_cycle"]) for r in csv.DictReader(f)
               if int(r["batch_id"]) == args.batch_id}
    prompts = [int(r["prompt_id"]) for r in rows]
    missing = sorted(set(prompts) - set(tpc))
    if missing:
        raise ValueError(f"{args.acceptance_table}: no tokens per cycle for prompts {missing} of batch {args.batch_id}")
    coef = json.loads(Path(args.engine_cost).read_text())["all"]["coef"]
    planner = joint.Planner(coef, args.plan_kv_budget, [int(r["prompt_tokens"]) for r in rows],
                            [float(np.quantile(lengths[p], 0.75)) for p in prompts],
                            joint.power_from_tpc(np.array([tpc[p] for p in prompts])),
                            short=dict(joint.SHORT_DRAFT_S) if args.plan_short_draft == "cautious" else {},
                            margin=joint.DRAFT_MARGIN if args.plan_short_draft == "cautious" else 0.0)
    parts, ks, seconds = joint.plan(planner, args.shards, groups=prompts)
    return parts, {"joint_tail_draft": int(ks[args.shard]), "joint_draft_rule": f"{joint.TAIL}:{int(ks[args.shard])}",
                   "joint_predicted_seconds": round(seconds[args.shard], 2),
                   "joint_predicted_rollout_seconds": round(max(seconds), 2),
                   "joint_tail_drafts_all_shares": [int(k) for k in ks], "plan_short_draft": args.plan_short_draft}


def joint_adaptive_plan(args, rows) -> tuple[list, dict]:
    """GRASS (joint), grass/joint_adaptive.py: every answer's GPU from the finishing times predicted with
    adaptive draft length running, on per-prompt estimates only: the upper quartile of the prompt's answer
    lengths in an independent trace (--estimate-table), its tokens per round in an independent replay
    (--acceptance-table), and the step costs adaptive draft length itself uses (--adaptive-cost).

    All shares of one (batch, GPU count) must come from one plan, but the cost file changes from run to
    run. So the plan is made by the first run that needs it and kept next to the results
    (plan-bNN-nN-joint_adapt.json); later runs, also after a resubmission, read it.

    What is missing decides the fallback: without step costs or without any acceptance estimate the
    placement of group-aware scheduling on the length estimate (prompt_est from 8 GPUs, groups_est below),
    without a length estimate dealing in turn as S3R."""
    import numpy as np
    from grass import joint_adaptive as ja
    from grass.placement import place
    n, bid = args.shards, args.batch_id
    path = Path(args.results) / f"plan-b{bid:02d}-n{n}-joint_adapt.json"
    if path.exists():
        saved = json.loads(path.read_text())
        parts = [np.asarray(x, dtype=np.int64) for x in saved["parts"]]
        if sorted(int(i) for x in parts for i in x) != list(range(len(rows))) or len(parts) != n:
            raise ValueError(f"{path} is not a split of {len(rows)} requests over {n} GPUs")
    else:
        prompt_tokens = [int(r["prompt_tokens"]) for r in rows]
        prompts = [int(r["prompt_id"]) for r in rows]
        lengths: dict[int, list[int]] = {}
        if getattr(args, "estimate_table", ""):
            for r in load_lengths(Path(args.estimate_table), bid):
                lengths.setdefault(int(r["prompt_id"]), []).append(min(int(r["length"]), TOKEN_CAP))
        tpc: dict[int, float] = {}
        if getattr(args, "acceptance_table", "") and Path(args.acceptance_table).exists():
            with Path(args.acceptance_table).open() as f:
                tpc = {int(r["prompt_id"]): float(r["tokens_per_cycle"]) for r in csv.DictReader(f)
                       if int(r["batch_id"]) == bid}
        cost = json.loads(Path(args.adaptive_cost).read_text()) if getattr(args, "adaptive_cost", "") else {}
        saved = {"batch_id": bid, "gpus": n, "fallback": "", "cost_file": getattr(args, "adaptive_cost", ""),
                 "cost_model": cost.get("model"), "plain_measured": bool(cost.get("plain_measured", False))}
        if set(prompts) - set(lengths):
            saved["fallback"] = "no length estimate: dealt in turn, as S3R"
            parts = place("rr", n, prompt_tokens, [1] * len(rows), prompts)
        elif not cost.get("model") or not tpc:
            saved["fallback"] = ("no step costs" if not cost.get("model") else "no acceptance estimate") + \
                ": placement of group-aware scheduling"
            parts = place("prompt" if n >= 8 else "groups_bal", n, prompt_tokens, [1] * len(rows), prompts,
                          prompt_estimate={k: sum(v) / len(v) for k, v in lengths.items()})
        else:
            known = float(np.mean(list(tpc.values())))    # a prompt without an estimate gets the batch average
            a = ja.acceptance_from_tokens_per_round([tpc.get(p, known) for p in prompts])
            est = [float(np.quantile(lengths[p], 0.75)) for p in prompts]
            parts, secs = ja.plan(cost, n, prompt_tokens, est, a, min_budget=ENGINE["num_min_budget"],
                                  budget_ratio=ENGINE["budget_ratio"])
            saved.update(predicted_seconds=[round(x, 2) for x in secs],
                         prompts_without_acceptance=sorted(set(prompts) - set(tpc)))
        saved["parts"] = [[int(i) for i in x] for x in parts]
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(saved) + "\n")
        os.replace(tmp, path)
    info = {"joint_plan_file": path.name, "joint_fallback": saved.get("fallback", ""),
            "joint_plan_cost_measured": bool(saved.get("plain_measured", False))}
    if saved.get("predicted_seconds"):
        info.update(joint_predicted_seconds=saved["predicted_seconds"][args.shard],
                    joint_predicted_rollout_seconds=max(saved["predicted_seconds"]))
    return parts, info


def build_requests(args, render) -> tuple[list[tuple[list[int], int]], dict]:
    """(prompt token ids, requested output length) per request, and facts about the workload."""
    # the prompts of the split the length table belongs to (evaluation-batchNN.csv: prompts/evaluation.jsonl)
    lt = getattr(args, "length_table", None) if args.kind == "replay" else None
    split = "evaluation" if lt and Path(lt).name.startswith("evaluation-") else "profiling"
    prompts = load_prompts(args.prompts / f"{split}.jsonl", args.batch_id)
    ids = [render(p["prompt_text"]) for p in prompts]
    if args.kind == "grid":
        use = [ids[r % len(ids)] for r in range(args.batch)]
        tokens = args.tokens or grid_tokens(args.batch, max(len(x) for x in use), args.kv_token_budget)
        if tokens < 4 * WINDOW:
            raise ValueError(f"only {tokens} tokens per request fit at batch size {args.batch}")
        return [(x, tokens) for x in use], {"tokens_per_request": tokens}
    rows = load_lengths(args.length_table, args.batch_id)
    if getattr(args, "subset", ""):
        p, q = (int(x) for x in args.subset.split(","))
        rows = [r for r in rows if int(r["prompt_id"]) < p and int(r["sample_id"]) < q]
    if getattr(args, "shards", 1) > 1:
        from grass.placement import place
        if not 0 <= args.shard < args.shards:
            raise ValueError(f"shard {args.shard} of {args.shards}")
        kind, est = args.placement, None
        if kind in ("groups_est", "prompt_est"):
            # whole prompts (groups_est) or single answers spread longest-first (prompt_est) balanced on a per-prompt length estimate from an independent trace of the
            # same prompts (gen_traces.py --seed-offset 1), never from the answers being replayed
            table = getattr(args, "estimate_table", None)
            if not table:
                raise ValueError(f"placement {kind} needs --estimate-table")
            est_rows = load_lengths(Path(table), args.batch_id)
            est = {}
            for r in est_rows:
                est.setdefault(int(r["prompt_id"]), []).append(min(int(r["length"]), TOKEN_CAP))
            est = {k: sum(v) / len(v) for k, v in est.items()}
            kind = "groups_bal" if kind == "groups_est" else "prompt"
        t_place = time.perf_counter()
        if kind == "joint_est":
            parts, joint_info = joint_plan(args, rows)
        elif kind == "joint_adapt":
            parts, joint_info = joint_adaptive_plan(args, rows)
        else:
            parts = place(kind, args.shards, [int(r["prompt_tokens"]) for r in rows],
                          [min(int(r["length"]), TOKEN_CAP) for r in rows], [int(r["prompt_id"]) for r in rows],
                          prompt_estimate=est)
        place_seconds = time.perf_counter() - t_place
        rows = [rows[i] for i in parts[args.shard]]
    mismatch = sum(int(r["prompt_tokens"]) != len(ids[int(r["prompt_id"])]) for r in rows)
    if mismatch:
        raise ValueError(f"{mismatch} of {len(rows)} prompts tokenize to a different length than in the trace: "
                         "the chat template or tokenizer differs from the one the traces were made with")
    forced = args.lengths == "forced"
    reqs = [(ids[int(r["prompt_id"])], min(int(r["length"]), TOKEN_CAP) if forced else TOKEN_CAP) for r in rows]
    info = {"split": split, "trace_lengths_under_cap": [min(int(r["length"]), TOKEN_CAP) for r in rows]}
    if getattr(args, "shards", 1) > 1:
        info["placement_seconds"] = round(place_seconds, 6)
        if args.placement in ("joint_est", "joint_adapt"):
            info.update(joint_info)
    if getattr(args, "draft_rule", "") == "joint" and "joint_draft_rule" not in info:
        raise ValueError("--draft-rule joint needs --shards above 1 and --placement joint_est")
    return reqs, info


def first_stop(token_ids: list[int], stop_ids: set[int]) -> int | None:
    """Number of tokens up to and including the first stop token, or None."""
    for i, t in enumerate(token_ids):
        if t in stop_ids:
            return i + 1
    return None


def step_graph_sizes(batch: int, stride: int, captured_max: int = 640) -> str:
    """Extra CUDA graph sizes for a batch in step: verify passes up to batch * (stride + 1) tokens.

    The engine pads a pass to a captured size only within 10%, so sizes are spaced by 64 tokens."""
    top = min(batch, 128) * (stride + 1)
    return ",".join(str(x) for x in range(captured_max + 64, top + 64, 64) if x <= ((top + 63) // 64) * 64)


def spec_record(outputs: list[dict]) -> tuple[dict, dict]:
    """Per-request speculation record from the engine's outputs (engine fork with GRASS counters).

    Returns the per-request totals that go into the run's ``.json`` and the per-cycle arrays that go
    into ``<name>-spec.npz``: for request i its cycles are ``indptr[i]:indptr[i + 1]`` of
    ``drafted`` and ``accepted`` (drafted tokens that were accepted, the bonus token not counted),
    and ``verify_gap`` is the number of iterations since the previous verify of the same request
    (since iteration 0 for its first). Empty dicts if the engine has no counters (older engine or
    plain decoding).
    """
    import numpy as np

    if not outputs or "spec_accepted" not in outputs[0] or not any(o["spec_accepted"] for o in outputs):
        return {}, {}
    drafted = [np.asarray(o["spec_drafted"], dtype=np.uint8) for o in outputs]
    accepted = [np.asarray(o["spec_accepted"], dtype=np.uint8) for o in outputs]
    vit = [np.asarray(o["spec_verify_iter"], dtype=np.int64) for o in outputs]
    gaps = [np.diff(v, prepend=0).clip(0, 65535).astype(np.uint16) for v in vit]
    indptr = np.cumsum([0] + [len(a) for a in accepted]).astype(np.int64)
    summary = {
        "per_request_cycles": [len(a) for a in accepted],
        "per_request_drafted": [int(d.sum()) for d in drafted],
        "per_request_accepted": [int(a.sum()) for a in accepted],
        "per_request_first_verify_iter": [int(v[0]) if len(v) else None for v in vit],
        "per_request_last_verify_iter": [int(v[-1]) if len(v) else None for v in vit],
        "per_request_done_iter": [o.get("done_iter") for o in outputs],
    }
    arrays = {"indptr": indptr, "drafted": np.concatenate(drafted), "accepted": np.concatenate(accepted),
              "verify_gap": np.concatenate(gaps)}
    return summary, arrays


def git_head(path: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True, timeout=30).stdout.strip()
    except Exception as e:  # a missing git must not lose a GPU run
        return f"unknown ({type(e).__name__})"


def reduce_log(log_path: Path, csv_path: Path, const: dict) -> dict:
    """Write the window table and return what the summary records about the log."""
    cols, meta = engine_log.load(log_path)
    table = engine_log.windows(cols, meta, WINDOW)
    engine_log.write_csv(csv_path, table, const)
    return {
        "iterations": int(len(cols["t_end"])),
        "engine_seconds": float(cols["t_end"][-1]),
        "windows": int(len(table)),
        "kv_capacity_tokens": int(meta["kv_capacity_pages"]) * int(meta.get("page_size", 1)),
        "captured_graph_sizes": meta.get("captured_bsz", []),
        "padding_check": engine_log.padding_check(cols, meta),
        "spec_proposed": float(cols["spec_proposed"][-1]),
        "spec_accepted": float(cols["spec_accepted"][-1]),
        "max_offloaded_requests": int(cols["n_offloaded"].max()),
        "min_gpu_free_pages": int(cols["gpu_free_pages"].min()),
        "min_cpu_free_pages": int(cols["cpu_free_pages"].min()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["grid", "replay"])
    ap.add_argument("--mode", choices=["full", "pillar"], required=True)
    ap.add_argument("--stride", type=int, default=6, help="draft length k (pillar only)")
    ap.add_argument("--batch", type=int, required=True, help="grid: number of requests; replay: most active at once")
    ap.add_argument("--tokens", type=int, default=0, help="grid: tokens per request (default: as many as fit)")
    ap.add_argument("--kv-token-budget", type=int, default=250_000,
                    help="grid: context tokens allowed across the batch, below the engine's KV pool")
    ap.add_argument("--batch-id", type=int, default=0, help="profiling batch whose prompts are used")
    ap.add_argument("--lengths", choices=["forced", "natural"], default="forced", help="replay only")
    ap.add_argument("--subset", default=os.environ.get("GRASS_REPLAY_SUBSET", ""),
                    help="replay only: 'P,S' replays the first P prompts with their first S responses "
                         "(R3 is 8,4), as the simulator's regimes cut a trace batch")
    ap.add_argument("--draft-rule", default="",
                    help="draft length by number of running requests, e.g. '12:4' (engine GRASS_DRAFT_BY_ACTIVE); "
                         "'joint' with --placement joint_est: this share's tail draft length from the plan")
    ap.add_argument("--adaptive", default="",
                    help="adaptive draft length per request and round (engine GRASS_ADAPTIVE_DRAFT, "
                         "serve/scheduler/adaptive_draft.py): '2-8' or '2-8+plain' (direct decoding as an option); "
                         "--stride is then the longest draft the engine is built for")
    ap.add_argument("--adaptive-cost", default="",
                    help="step costs the adaptive draft length uses (fit_live_cost.py on earlier runs of the same "
                         "GPU); without it every round drafts 6 tokens")
    ap.add_argument("--temperature", type=float, default=None,
                    help="sampling temperature instead of 1.0; 0 = greedy decoding (for output comparisons)")
    ap.add_argument("--run-tag", default="", help="appended to the run's name, to tell variants of one arm apart")
    ap.add_argument("--kv-pool-tokens", type=int, default=0,
                    help="check runs only: limit the engine's GPU KV pool to this many tokens (engine "
                         "GRASS_KV_POOL_TOKENS), so that a small test has to pause requests; use with --run-tag")
    ap.add_argument("--save-tokens", action="store_true",
                    help="also write <name>-tokens.json with the output token ids of every request")
    ap.add_argument("--token-margin", action="store_true",
                    help="with --temperature 0 and --save-tokens: also record, for every generated token, the highest "
                         "logit, its lead over the second highest and the two token ids, and for every verified round "
                         "the drafted and the verified tokens (engine GRASS_TOKEN_MARGIN)")
    ap.add_argument("--shards", type=int, default=1,
                    help="replay only: the batch is split over this many GPUs; this run replays one share")
    ap.add_argument("--shard", type=int, default=0, help="replay only: which share (0 .. shards-1)")
    ap.add_argument("--placement", default="rr", help="replay only: how requests are split, grass.placement, "
                    "or groups_est / prompt_est (groups_bal / prompt on --estimate-table), or joint_adapt "
                    "(GRASS (joint): by the finishing times predicted with adaptive draft length, from "
                    "--estimate-table, --acceptance-table and --adaptive-cost)")
    ap.add_argument("--estimate-table", default="", help="length table of an independent trace of the same batch")
    ap.add_argument("--acceptance-table", default="", help="joint_est: per-prompt tokens per cycle from an "
                    "independent replay (acceptance_table.py): columns batch_id, prompt_id, tokens_per_cycle")
    ap.add_argument("--engine-cost", default=str(HERE / "results" / "engine_cost_l40s.json"),
                    help="joint_est: the fitted engine cost the plan uses")
    ap.add_argument("--plan-kv-budget", type=int, default=295_000, help="joint_est: KV pool per GPU in the plan")
    ap.add_argument("--plan-short-draft", choices=["cautious", "optimistic"], default="cautious",
                    help="joint_est: with or without the extra cost of short drafts fitted on the L40S grid")
    ap.add_argument("--length-table", type=Path, default=HERE / "results" / "lengths" / "profiling-batch00.csv")
    ap.add_argument("--prompts", type=Path, default=HERE / "prompts")
    ap.add_argument("--batch-policy", choices=["greedy", "naive", "random", "step", "adaptive"],
                    default=os.environ.get("GRASS_BATCH_POLICY", "greedy"),
                    help="how the engine assigns the phase of the speculation cycle. greedy (the default and the "
                         "paper's scheduler): a new request gets the least-loaded phase, so every iteration has a "
                         "mix of draft and verify steps. step (engine fork, step_policy.py): all requests in one "
                         "phase, new and restored ones. naive (the engine's own): the most-loaded phase for a new "
                         "request, which leaves about 3 of 8 out of step at draft length 6. Runs with another "
                         "value than greedy carry it in their name")
    ap.add_argument("--mem-fraction", type=float, default=float(os.environ.get("GRASS_MEM_FRACTION", "0.9")))
    ap.add_argument("--gpu", default=os.environ.get("GRASS_GPU_TAG", "unknown"))
    ap.add_argument("--scratch", type=Path, required=True, help="directory for iteration logs and engine output")
    ap.add_argument("--results", type=Path, required=True, help="directory for the committed .csv and .json")
    ap.add_argument("--reduce-only", action="store_true",
                    help="rebuild the .csv from an existing iteration log; no GPU needed")
    ap.add_argument("--dry-run", action="store_true", help="build the requests, print the plan, do not start the engine")
    args = ap.parse_args()
    if args.mode == "full":
        args.stride = 0

    name = run_name(args)
    run_dir = args.scratch / name
    log_path = run_dir / "iter_log.npz"
    csv_path, json_path = args.results / f"{name}.csv", args.results / f"{name}.json"
    const = {"run": name, "gpu": args.gpu, "kind": args.kind, "mode": args.mode, "stride": args.stride,
             "batch": args.batch, "async_cpu": int(ENGINE["async_cpu"])}

    if args.reduce_only:
        info = reduce_log(log_path, csv_path, const)
        summary = json.loads(json_path.read_text()) if json_path.exists() else {"name": name}
        summary.update(info)
        summary.pop("reduction_error", None)
        json_path.write_text(json.dumps(summary, indent=1) + "\n")
        print(f"== {name}: rebuilt {csv_path} ({info['windows']} windows)")
        return
    if json_path.exists():
        print(f"== {name}: {json_path} exists, skipping")
        return

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    def render(text: str) -> list[int]:   # the same rendering as gen_traces.py
        chat = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=True)
        return tokenizer(chat, add_special_tokens=False)["input_ids"]

    reqs, workload = build_requests(args, render)
    longest_prompt = max(len(ids) for ids, _ in reqs)
    ignore_eos = args.kind == "grid" or args.lengths == "forced"
    # max_batch_size below 16 and spec_stride in plain decoding are left at values the engine has
    # been run with here (16, and its default): fewer requests than slots behaves the same, and
    # plain decoding does not use the draft length.
    config = dict(ENGINE, batch_policy=args.batch_policy, model_name=MODEL, kv_cache=args.mode, max_batch_size=max(args.batch, 16),
                  mem_fraction=args.mem_fraction, clip_length=longest_prompt + TOKEN_CAP + 32,
                  ignore_eos=ignore_eos)
    if args.mode == "pillar":
        config["spec_stride"] = args.stride
    if args.temperature is not None:
        config["temperature"] = args.temperature
    print(f"== {name}: {len(reqs)} requests, prompt tokens {min(len(i) for i, _ in reqs)} to {longest_prompt}, "
          f"requested output tokens {min(n for _, n in reqs)} to {max(n for _, n in reqs)} "
          f"(sum {sum(n for _, n in reqs)}), ignore_eos={ignore_eos}", flush=True)
    print(f"== engine arguments: {config}", flush=True)
    if args.dry_run:
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        log_path.unlink()   # left by a run that was interrupted before its summary was written
    os.environ["GRASS_ITER_LOG"] = str(log_path)
    rule = workload.get("joint_draft_rule", "") if args.draft_rule == "joint" else args.draft_rule
    os.environ["GRASS_DRAFT_BY_ACTIVE"] = rule if args.mode == "pillar" else ""
    os.environ["GRASS_ADAPTIVE_DRAFT"] = args.adaptive if args.mode == "pillar" else ""
    os.environ["GRASS_ADAPTIVE_COST"] = args.adaptive_cost if args.mode == "pillar" else ""
    os.environ["GRASS_TOKEN_MARGIN"] = "1" if args.token_margin else ""
    os.environ["GRASS_KV_POOL_TOKENS"] = str(args.kv_pool_tokens) if args.kv_pool_tokens else ""
    if args.batch_policy == "step" and args.mode == "pillar":
        # All requests verify in the same iteration: the verify buffer must hold the KV of the whole
        # batch (the authors' 256K faults once the pool is fuller than that), and verify passes above
        # 640 query tokens need graphs of their own (eager at 128 requests was 42% slower).
        os.environ.setdefault("GRASS_MAX_VERIFY_KV", str(320 * 1024))
        os.environ.setdefault("GRASS_GRAPH_SIZES", step_graph_sizes(args.batch, args.stride))

    from serve.request.request import Request
    from serve.run import run_inference

    requests = [Request(token_ids=ids, desired_output_length=n) for ids, n in reqs]
    t0 = time.time()
    outputs = run_inference(reqs=requests, result_dir=str(run_dir / "engine"), dataset_name=name, **config)
    wall = time.time() - t0

    outputs = sorted(outputs, key=lambda o: o["id"])
    stop_ids = {tokenizer.convert_tokens_to_ids(t) for t in STOP_TOKENS}
    summary = {
        "name": name, **const, "batch_policy": args.batch_policy, "model": MODEL, "num_requests": len(reqs), "ignore_eos": ignore_eos,
        "engine_arguments": config, "host_kv_factor": os.environ.get("GRASS_HOST_KV_FACTOR", "1.5 (engine default)"),
        "max_verify_kv": os.environ.get("GRASS_MAX_VERIFY_KV", "262144 (engine default)"),
        "extra_graph_sizes": os.environ.get("GRASS_GRAPH_SIZES", ""),
        "subset": getattr(args, "subset", ""),
        "draft_rule": getattr(args, "draft_rule", ""),
        "draft_rule_resolved": os.environ.get("GRASS_DRAFT_BY_ACTIVE", ""),
        "adaptive": os.environ.get("GRASS_ADAPTIVE_DRAFT", ""),
        "adaptive_cost_file": os.environ.get("GRASS_ADAPTIVE_COST", ""),
        "adaptive_cost": (json.loads(Path(args.adaptive_cost).read_text())
                          if args.adaptive_cost and args.mode == "pillar" else None),
        "temperature": config["temperature"],
        "per_request_plain_steps": [o.get("plain_steps", 0) for o in outputs],
        "acceptance_table": getattr(args, "acceptance_table", ""),
        "estimate_table": getattr(args, "estimate_table", ""),
        "shards": getattr(args, "shards", 1), "shard": getattr(args, "shard", 0),
        "placement": getattr(args, "placement", "rr") if getattr(args, "shards", 1) > 1 else "",
        "step_below": (int(os.environ.get("GRASS_STEP_BELOW", "16")) if args.batch_policy == "adaptive" else None),
        "wall_seconds_with_startup": round(wall, 2), "started_unix": round(t0, 2), "ended_unix": round(t0 + wall, 2), "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "node": os.environ.get("SLURMD_NODENAME"), "grass_commit": git_head(HERE),
        "engine_commit": git_head(Path(os.environ.get("GRASS_ENGINE_SRC", "."))),
        "finished_requests": len(outputs),
        "prompt_tokens": [o["len_input"] for o in outputs],
        "requested_output_tokens": [n for _, n in reqs],
        "output_tokens": [o["len_output"] for o in outputs],
        "first_stop": [first_stop(o["output_token_ids"], stop_ids) for o in outputs],
        **workload,
    }
    import serve as _serve   # which engine source was run (the job may put its own tree first on the path)
    summary["engine_source"] = str(Path(list(_serve.__path__)[0]).resolve().parent)
    if args.save_tokens:
        args.results.mkdir(parents=True, exist_ok=True)
        (args.results / f"{name}-tokens.json").write_text(json.dumps(
            {"prompt_tokens": summary["prompt_tokens"], "requested_output_tokens": summary["requested_output_tokens"],
             "output_token_ids": [[int(t) for t in o["output_token_ids"]] for o in outputs],
             # per request: [index in the output, highest logit, lead over the second, token id, token id]
             "token_margin": [[list(m) for m in o.get("token_margin", [])] for o in outputs],
             # per request and verified round: [iteration, index in the output of the first drafted token,
             # drafted token ids, token ids after verification (accepted drafts + one more token)]
             "verify_log": [[list(v) for v in o.get("verify_log", [])] for o in outputs]}) + "\n")
    try:   # per-request acceptance; needs the engine's GRASS counters, skipped quietly without them
        import numpy as np
        spec_summary, spec_arrays = spec_record(outputs)
        if spec_arrays:
            args.results.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.results / f"{name}-spec.npz", **spec_arrays)
            summary.update(spec_summary)
    except Exception as e:   # never lose the run over the extra record
        summary["spec_record_error"] = f"{type(e).__name__}: {e}"
    if not log_path.exists():
        summary["reduction_error"] = "the engine wrote no iteration log; see its messages above"
    else:
        try:
            summary.update(reduce_log(log_path, csv_path, const))
        except Exception as e:   # the raw log is kept; --reduce-only rebuilds the table after a fix
            summary["reduction_error"] = f"{type(e).__name__}: {e}"
    args.results.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=1) + "\n")
    if "reduction_error" in summary:
        print(f"== {name}: REDUCTION FAILED: {summary['reduction_error']}")
        print(f"== {name}: raw log (if any) is {log_path}")
        sys.exit(5)
    acc = summary["spec_accepted"] / summary["spec_proposed"] if summary["spec_proposed"] else float("nan")
    print(f"== {name}: RUN OK  {summary['engine_seconds']:.1f} s in the engine loop, {summary['iterations']} iterations, "
          f"{sum(summary['output_tokens'])} output tokens, acceptance {acc:.3f}, "
          f"most requests offloaded at once {summary['max_offloaded_requests']}", flush=True)


if __name__ == "__main__":
    main()
