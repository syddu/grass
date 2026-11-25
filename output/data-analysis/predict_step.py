#!/usr/bin/env python
"""Simulator predictions for the "cycles in step" engine runs, written before those runs are read.

    python predict_step.py --lengths results/lengths/profiling-batch00.csv \
        --engine-fit results/engine_cost_l40s.json --out results/step_prediction_l40s.json

The engine gives every new request a phase in the speculation cycle (``batch_policy``). ``greedy``,
the default, spreads requests over the phases; ``naive`` puts a new request in the phase most
requests are in, so they draft, verify and wait in the same iterations. A restored request keeps the
phase it was paused in under both. The runs compare the two on synchronized batches (``grid``: no
pausing) and on one replay of a profiling batch.

Three simulator settings per run:
  greedy         requests keep the phase they start with (one admission per iteration spreads them)
  naive          new requests wait until they are in step, restored ones do not (``align_restored=False``)
  all_in_step    restored requests are brought back in step too; the engine cannot do this today

What the cost model was not fitted on, so these numbers can be off: an iteration without a forward
pass while many requests are active (measured with one request left), and forward passes with more
than 640 query tokens, the largest captured CUDA graph. In step, a verify pass of 128 requests at
draft length 6 has 896 query tokens.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from grass import policies as P
from grass.engine_cost import IterCost
from grass.schemas import CostModel
from grass.sim import AcceptanceModel, SimConfig, simulate
from profile_engine import grid_tokens

TOKEN_CAP = 8192
KV_POOL_L40S = 295 * 1024
PHASES = {"greedy": {}, "naive": {"align_cycles": True, "align_restored": False},
          "all_in_step": {"align_cycles": True}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lengths", type=Path, required=True)
    ap.add_argument("--engine-fit", type=Path, required=True)
    ap.add_argument("--cost", type=Path, default=Path("results/cost_model_provisional_l40s.json"),
                    help="required by the simulator's configuration; unused when --engine-fit is given")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-id", type=int, default=0)
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--grid-batches", type=int, nargs="+", default=[16, 64, 128])
    ap.add_argument("--grid-kv-token-budget", type=int, default=250_000, help="GRASS_KV_TOKEN_BUDGET on the L40S")
    args = ap.parse_args()

    df = pd.read_csv(args.lengths)
    df = df[df["batch_id"] == args.batch_id].sort_values(["prompt_id", "sample_id"])
    if len(df) != 256:
        raise SystemExit(f"expected 256 responses for batch {args.batch_id}, found {len(df)}")
    per_prompt = df.groupby("prompt_id")["prompt_tokens"].first().to_numpy()
    engine = IterCost.from_fit_json(args.engine_fit)
    base = dict(cost=CostModel.from_json(args.cost), acceptance=AcceptanceModel.s3r_qwen3_1p7b(),
                token_cap=TOKEN_CAP, engine=engine)
    k = args.stride

    def one(name, prompts, lengths, groups, limit, kv_budget):
        for phases, kw in PHASES.items():
            policy = P.ComposedPolicy(f"engine-k{k}", P.admit_group_order, P.pause_smallest_kv, P.make_fixed_k(k))
            r = simulate(prompts, lengths, groups, policy, SimConfig(limit=limit, kv_budget=kv_budget, **base, **kw),
                         log=True)
            rows.append({"run": name, "phases": phases, "seconds": round(r.makespan_s, 1),
                         "iterations": r.iterations,
                         "forward_passes": sum(1 for x in r.iterlog if x["query_tokens"] > 0),
                         "passes_above_640_query_tokens": sum(1 for x in r.iterlog if x["query_tokens"] > 640),
                         "offloads": r.offloads})
            print(rows[-1], flush=True)

    rows: list[dict] = []
    for b in args.grid_batches:
        prompts = np.array([per_prompt[r % len(per_prompt)] for r in range(b)])
        tokens = grid_tokens(b, int(prompts.max()), args.grid_kv_token_budget)
        one(f"grid-b{b:03d}-k{k:02d}", prompts, np.full(b, tokens), np.arange(b), b, 0)
    one(f"replay-b{args.batch_id:02d}-forced-k{k:02d}", df["prompt_tokens"].to_numpy(),
        df["length"].clip(upper=TOKEN_CAP).to_numpy(), df["prompt_id"].to_numpy(), 128, KV_POOL_L40S)
    out = {"lengths": str(args.lengths), "batch_id": args.batch_id, "stride": k, "cost_model": engine.source,
           "grid_kv_token_budget": args.grid_kv_token_budget, "predictions": rows}
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
