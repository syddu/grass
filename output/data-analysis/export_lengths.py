#!/usr/bin/env python
"""Write the small per-response length table of each dense trace batch, for sharing through git.

The trace parquet files (token ids and log-probabilities, several MB per batch) stay in scratch on the
cluster. The simulator, the workload statistics and the predictors need only one row per response:
``split, batch_id, prompt_id, sample_id, dataset_index, prompt_tokens, length, finish_reason`` where
``length`` is the number of generated tokens under the 16,384 cap. This script writes that as
``results/lengths/<split>-batchNN.csv`` (256 rows each), one file per batch so that people exporting
different batches never touch the same file. It also copies the matching ``timing.jsonl`` lines.

Runs on a login node: it reads a few MB per batch and takes seconds.

    python export_lengths.py --traces $GRASS_SCRATCH/traces --split profiling

Evaluation batches are refused unless ``--after-freeze`` is given: the plan generates and looks at
evaluation traces only after the hypotheses are frozen (Tue Dec 1, 12:00 Eastern).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
COLUMNS = ["split", "batch_id", "prompt_id", "sample_id", "dataset_index", "prompt_tokens", "length", "finish_reason"]


def length_table(trace_file: Path) -> pd.DataFrame:
    d = pd.read_parquet(trace_file, columns=["split", "batch_id", "prompt_id", "sample_id", "dataset_index",
                                              "prompt_tokens", "token_ids", "finish_reason"])
    d["length"] = d["token_ids"].map(len)
    d = d[COLUMNS].sort_values(["batch_id", "prompt_id", "sample_id"]).reset_index(drop=True)
    if len(d) != 256 or d.groupby("prompt_id").size().ne(8).any():
        raise SystemExit(f"{trace_file.name}: expected 32 prompts x 8 responses, found {len(d)} rows")
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", type=Path, required=True, help="directory with the parquet trace files")
    ap.add_argument("--split", choices=["profiling", "evaluation"], required=True)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "lengths")
    ap.add_argument("--after-freeze", action="store_true", help="required for the evaluation split")
    args = ap.parse_args()
    if args.split == "evaluation" and not args.after_freeze:
        raise SystemExit("evaluation lengths are exported only after the Dec 1 freeze (pass --after-freeze then)")

    files = sorted(args.traces.glob(f"{args.split}-batch*-16k.parquet"))
    if not files:
        raise SystemExit(f"no {args.split} trace files in {args.traces}")
    args.out.mkdir(parents=True, exist_ok=True)
    timing = {}
    tfile = args.traces / "timing.jsonl"
    if tfile.exists():
        for line in tfile.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                timing[(r["split"], r["batch_id"])] = r   # the last line of a batch wins
    for f in files:
        d = length_table(f)
        b = int(d["batch_id"].iloc[0])
        d.to_csv(args.out / f"{args.split}-batch{b:02d}.csv", index=False)
        if (args.split, b) in timing:
            (args.out / f"{args.split}-batch{b:02d}.timing.json").write_text(json.dumps(timing[(args.split, b)]) + "\n")
        print(f"{f.name}: mean length {d['length'].mean():.0f}, cap hits at 16K {(d['finish_reason'] == 'length').sum()}")


if __name__ == "__main__":
    main()
