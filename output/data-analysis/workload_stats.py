#!/usr/bin/env python
"""Task 5: workload statistics on the dense profiling traces.

Reads the per-batch parquet files written by gen_traces.py (``--traces``) or the per-batch length
tables written by export_lengths.py (``--lengths``, what is shared through git) and writes
results/workload.json:
length distribution at both caps, how much of the length and of the cap hits is a property of the
prompt (intraclass correlation with a bootstrap interval over prompts), and the two makespan lower
bounds per batch for R1, R2 and R3.

Profiling traces only: the evaluation traces are not looked at before the code freeze.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from grass import workload as W

HERE = Path(__file__).resolve().parent
SEED = 20261124


def load_lengths(trace_dir: Path, split: str) -> pd.DataFrame:
    files = sorted(trace_dir.glob(f"{split}-batch*-16k.parquet"))
    if not files:
        raise SystemExit(f"no {split} trace files in {trace_dir}")
    frames = []
    for f in files:
        d = pd.read_parquet(f, columns=["batch_id", "prompt_id", "sample_id", "token_ids", "finish_reason", "prompt_tokens"])
        d["length"] = d["token_ids"].map(len)
        frames.append(d.drop(columns="token_ids"))
    return pd.concat(frames, ignore_index=True)


def load_length_tables(length_dir: Path, split: str) -> pd.DataFrame:
    files = sorted(length_dir.glob(f"{split}-batch*.csv"))
    if not files:
        raise SystemExit(f"no {split} length tables in {length_dir}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--traces", type=Path, help="directory with the parquet trace files")
    src.add_argument("--lengths", type=Path, help="directory with length tables (default: results/lengths)")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "workload.json")
    args = ap.parse_args()

    if args.traces:
        df = load_lengths(args.traces, "profiling")
    else:
        df = load_length_tables(args.lengths or HERE / "results" / "lengths", "profiling")
    result = {
        "split": "profiling", "trace_batches": int(df["batch_id"].nunique()), "responses": int(len(df)),
        "prompt_tokens": {"mean": float(df["prompt_tokens"].mean()), "max": int(df["prompt_tokens"].max())},
        "length": {str(cap): W.length_summary(df, cap) for cap in (8192, 16384)},
        "within_group": {str(cap): W.within_group_structure(df, cap, SEED) for cap in (8192, 16384)},
        "bounds": {},
    }
    for name in ("R1", "R2", "R3"):
        table = W.bounds_table(df, W.REGIMES[name])
        ratios = np.array([t["load_over_critical"] for t in table])
        result["bounds"][name] = {
            "limit": W.REGIMES[name].limit, "per_batch": table,
            "load_over_critical_median": float(np.median(ratios)),
            "batches_where_load_binds": int(sum(t["binding"] == "load" for t in table)),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "bounds"}, indent=2))
    for name, b in result["bounds"].items():
        print(f"{name}: load/critical median {b['load_over_critical_median']:.2f}, "
              f"load binds in {b['batches_where_load_binds']} of {len(b['per_batch'])} batches")


if __name__ == "__main__":
    main()
