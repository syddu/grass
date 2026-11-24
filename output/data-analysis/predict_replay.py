#!/usr/bin/env python
"""Simulator predictions for the engine replays of a profiling batch, written before the replays run.

    python predict_replay.py --lengths results/lengths/profiling-batch00.csv \
        --cost results/cost_model_provisional_l40s.json --out results/replay_prediction_l40s.json

The replays (``profile_engine.py replay``, forced lengths) run the engine as shipped: at most 128
requests active, no AIMD controller, group order, smallest-KV pause, last-paused-first restore. This
script runs the simulator with the same policy and the same response lengths, for plain decoding and
draft lengths 2 to 10, and writes completion time, iterations, KV tokens moved and the peak of the
host store. Comparing the file with the measured replays says how far the simulator can be trusted
before any coefficient is fitted on engine data.

What goes in, and what is assumed rather than measured:
  * Cost: the provisional model, fitted on plain decoding in stock vLLM, not on this engine.
  * Two unknowns are bracketed, giving four predictions per draft length. ``verify`` is whether the
    k + 1 tokens of a verify step cost one pass over the request's cache ("shared", factor 0) or
    k + 1 passes ("per_token", factor 1). ``transfer`` is the cost of moving one KV token between
    GPU and host: 0, or 11.5 microseconds (112 KiB per token at about 10 GB/s; a guess).
  * Acceptance: S3R's published per-position survival for Qwen3-1.7B, extrapolated beyond position 6.
  * KV budget: the pool the engine reports on an L40S at memory share 0.80, 295K in units of 1,024.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from grass import policies as P
from grass.engine_cost import IterCost
from grass.schemas import CostModel
from grass.sim import AcceptanceModel, SimConfig, simulate

TOKEN_CAP = 8192
KV_POOL_L40S = 295 * 1024
TRANSFER_GUESS = 11.5e-6


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lengths", type=Path, required=True)
    ap.add_argument("--cost", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-id", type=int, default=0)
    ap.add_argument("--limit", type=int, default=128)
    ap.add_argument("--kv-budget", type=int, default=KV_POOL_L40S)
    ap.add_argument("--strides", type=int, nargs="+", default=[0, 2, 4, 6, 8, 10])
    ap.add_argument("--engine-fit", type=Path,
                    help="output of fit_engine_cost.py: one prediction per draft length with the measured "
                         "engine costs, in place of the four provisional ones")
    args = ap.parse_args()

    df = pd.read_csv(args.lengths)
    df = df[df["batch_id"] == args.batch_id].sort_values(["prompt_id", "sample_id"])
    if len(df) != 256:
        raise SystemExit(f"expected 256 responses for batch {args.batch_id}, found {len(df)}")
    lengths = df["length"].clip(upper=TOKEN_CAP).to_numpy()
    prompts, groups = df["prompt_tokens"].to_numpy(), df["prompt_id"].to_numpy()
    cost = CostModel.from_json(args.cost)
    acceptance = AcceptanceModel.s3r_qwen3_1p7b()

    engine = IterCost.from_fit_json(args.engine_fit) if args.engine_fit else None
    if engine:
        cases = [("measured", None, None)]
    else:
        cases = [(v, f, t) for v, f in (("shared", 0.0), ("per_token", 1.0)) for t in (0.0, TRANSFER_GUESS)]
    rows = []
    for k in args.strides:
        for verify, factor, transfer in cases:
            if k == 0 and verify == "per_token":
                continue   # plain decoding has no verify step
            how = {"engine": engine} if engine else {"verify_read_factor": factor, "transfer_s_per_token": transfer}
            cfg = SimConfig(limit=args.limit, kv_budget=args.kv_budget, cost=cost, acceptance=acceptance,
                            token_cap=TOKEN_CAP, **how)
            policy = P.ComposedPolicy(f"engine-k{k}", P.admit_group_order, P.pause_smallest_kv, P.make_fixed_k(k))
            r = simulate(prompts, lengths, groups, policy, cfg)
            rows.append({"run": f"replay-b{args.batch_id:02d}-forced-" + ("full" if k == 0 else f"k{k:02d}"),
                         "stride": k, "verify": verify, "transfer_s_per_token": transfer,
                         "seconds": round(r.makespan_s, 1), "iterations": r.iterations,
                         "kv_tokens_moved": r.kv_tokens_moved, "offloads": r.offloads,
                         "peak_host_tokens": r.peak_host_used,
                         "peak_host_in_pools": round(r.peak_host_used / args.kv_budget, 2),
                         "acceptance": r.summary()["acceptance"]})
            print(rows[-1], flush=True)
    out = {"lengths": str(args.lengths), "batch_id": args.batch_id,
           "cost_model": engine.source if engine else cost.source,
           "acceptance": acceptance.source, "limit": args.limit, "kv_budget": args.kv_budget,
           "output_tokens": int(lengths.sum()), "predictions": rows}
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
