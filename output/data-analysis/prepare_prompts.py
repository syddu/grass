#!/usr/bin/env python
"""Task 4, step 1: de-duplicate DAPO-Math-17K and freeze the prompt sets.

Writes, under ``--out`` (default ``output/data-analysis/prompts``):
  profiling.jsonl   10 batches x 32 prompts
  evaluation.jsonl  20 batches x 32 prompts
  dataset_info.json row counts, columns, licence field, dataset revision
  MANIFEST.sha256   hashes of the three files above

The evaluation prompts are frozen from the moment the manifest is committed.
The script refuses to overwrite an existing manifest unless ``--force`` is given.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Defaults are relative to this file, so the script behaves the same from any directory.
HERE = Path(__file__).resolve().parent
SEED = 20261124
PROMPTS_PER_BATCH = 32
N_PROFILING_BATCHES = 10
N_EVALUATION_BATCHES = 20
DATASET_ID = "BytedTsinghua-SIA/DAPO-Math-17k"


def prompt_text(value) -> str:
    """The user-visible prompt as one string (the column holds chat messages in verl format)."""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple, np.ndarray)):
        return "\n".join(str(m["content"]) if isinstance(m, dict) else str(m) for m in value)
    raise TypeError(f"unsupported prompt type {type(value)!r}")


def dedupe(df: pd.DataFrame, prompt_col: str = "prompt") -> pd.DataFrame:
    """Keep the first row of every distinct prompt text, in dataset order."""
    text = df[prompt_col].map(prompt_text)
    out = df.loc[~text.duplicated()].copy()
    out["prompt_text"] = text[out.index]
    out["dataset_index"] = np.arange(len(out))
    return out.reset_index(drop=True)


def sample_batches(n_rows: int, seed: int = SEED) -> dict[str, np.ndarray]:
    """Disjoint prompt indices per split, shape (n_batches, PROMPTS_PER_BATCH)."""
    n_batches = N_PROFILING_BATCHES + N_EVALUATION_BATCHES
    need = n_batches * PROMPTS_PER_BATCH
    if n_rows < need:
        raise ValueError(f"need {need} distinct prompts, dataset has {n_rows}")
    rng = np.random.default_rng(seed)
    idx = rng.choice(n_rows, size=need, replace=False).reshape(n_batches, PROMPTS_PER_BATCH)
    return {"profiling": idx[:N_PROFILING_BATCHES], "evaluation": idx[N_PROFILING_BATCHES:]}


def split_records(df: pd.DataFrame, idx: np.ndarray, split: str) -> list[dict]:
    recs = []
    for b, row_ids in enumerate(idx):
        for p, i in enumerate(row_ids):
            row = df.iloc[int(i)]
            recs.append({
                "split": split, "batch_id": b, "prompt_id": p,
                "dataset_index": int(row["dataset_index"]),
                "prompt_text": row["prompt_text"],
            })
    return recs


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HERE / "prompts")
    ap.add_argument("--dataset", default=DATASET_ID)
    ap.add_argument("--split", default="train")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    manifest = args.out / "MANIFEST.sha256"
    if manifest.exists() and not args.force:
        raise SystemExit(f"{manifest} exists: the prompt sets are frozen. Use --force only before any evaluation run.")

    from datasets import load_dataset  # imported late so the pure functions test without it

    ds = load_dataset(args.dataset, split=args.split)
    df = ds.to_pandas()
    if "prompt" not in df.columns:
        raise SystemExit(f"no 'prompt' column; columns are {list(df.columns)}")
    dd = dedupe(df)
    idx = sample_batches(len(dd))

    args.out.mkdir(parents=True, exist_ok=True)
    files = []
    for split, ids in idx.items():
        path = args.out / f"{split}.jsonl"
        with path.open("w") as f:
            for rec in split_records(dd, ids, split):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        files.append(path)
    info = args.out / "dataset_info.json"
    info.write_text(json.dumps({
        "dataset": args.dataset, "split": args.split,
        "fingerprint": getattr(ds, "_fingerprint", None),
        "rows_raw": int(len(df)), "rows_deduplicated": int(len(dd)),
        "columns": list(df.columns),
        "license": getattr(ds.info, "license", None) or "not stated in dataset info; check the dataset card",
        "seed": SEED, "prompts_per_batch": PROMPTS_PER_BATCH,
        "profiling_batches": N_PROFILING_BATCHES, "evaluation_batches": N_EVALUATION_BATCHES,
    }, indent=2) + "\n")
    files.append(info)
    manifest.write_text("".join(f"{sha256(p)}  {p.name}\n" for p in files))
    print(f"raw rows {len(df)}, distinct prompts {len(dd)}; wrote {[p.name for p in files]} and {manifest.name}")


if __name__ == "__main__":
    main()
