#!/usr/bin/env python
"""Task 7: fit the cost model from timing rows (the output of time_dense.py or profile_engine.py).

Fits theta0, theta1, theta2 on 80% of the grid points, reports the median absolute relative error on
the other 20%, and falls back to a lookup table if that error is above 10% (plan, Task 7). Prints the
per-batch-size error as well, so a misfit at one end of the grid is visible and not averaged away.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from grass.cost_model import fit_cost_model, iter_time, points_from_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("timings", type=Path, help="JSONL from time_dense.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--provisional", action="store_true", help="timings are not from the SparseSpec engine")
    ap.add_argument("--seed", type=int, default=20261124)
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.timings.read_text().splitlines() if line.strip()]
    gpus, models = {r["gpu"] for r in rows}, {r["model"] for r in rows}
    if len(gpus) != 1 or len(models) != 1:
        raise SystemExit(f"timings mix GPUs or models: {gpus} {models}")
    points = points_from_rows(rows)
    source = (f"{args.timings.name}: {len(points)} points, {len({p.group for p in points})} grid cells, "
              f"vLLM {rows[0].get('vllm', 'n/a')}, plain decoding, split seed {args.seed}")
    model = fit_cost_model(points, gpu=gpus.pop(), model=models.pop(), source=source,
                           provisional=args.provisional, seed=args.seed)
    model.to_json(args.out)
    print(json.dumps({k: v for k, v in model.__dict__.items() if k != "lookup"}, indent=2))
    print("fit over ALL points, by batch size (median abs rel error, includes the fit points):")
    for b in sorted({p.query_tokens for p in points}):
        errs = [abs(iter_time(model, p.query_tokens, p.kv_tokens_read) - p.seconds) / p.seconds
                for p in points if p.query_tokens == b]
        print(f"  batch {int(b):4d}: {np.median(errs):.3f}  (n={len(errs)})")


if __name__ == "__main__":
    main()
