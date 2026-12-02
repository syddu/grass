# Usage: python acceptance_table.py results/engine_timing/l40s-mg/replay-b00-forced-k06.json results/acceptance-est/profiling-batch00.csv
"""Per-prompt tokens per speculation cycle from a 1-GPU replay of a whole batch at one draft length.

The table is the second per-prompt estimate GRASS-J plans with (`profile_engine.py --placement joint_est
--acceptance-table`). It must come from a run other than the one being timed: an earlier replay of the
batch, or better a replay of the independent estimate trace (`results/lengths-est`).
Columns: split, batch_id, prompt_id, tokens_per_cycle, answers, source_run.
"""
from __future__ import annotations  # list[dict] hints on the cluster's Python 3.6/3.8 too

import csv
import json
import sys
from pathlib import Path

SAMPLES_PER_PROMPT = 8
PROMPTS_PER_BATCH = 32


def table(summary: dict, split: str = "profiling") -> list[dict]:
    n = PROMPTS_PER_BATCH * SAMPLES_PER_PROMPT
    if summary.get("kind") != "replay" or summary.get("shards", 1) != 1 or summary.get("subset") or summary["num_requests"] != n:
        raise ValueError("need a 1-GPU replay of a whole 32 x 8 batch (requests in prompt order)")
    if summary.get("mode") != "pillar" or summary.get("draft_rule"):
        raise ValueError("need a speculative replay at one draft length, without a draft rule")
    tokens, cycles = summary["output_tokens"], summary["per_request_cycles"]
    if len(tokens) != n or len(cycles) != n or min(cycles) < 1:
        raise ValueError("the replay has no per-request cycle counts")
    batch = int(summary["name"].split("-")[1][1:])
    rows = []
    for p in range(PROMPTS_PER_BATCH):
        i = slice(p * SAMPLES_PER_PROMPT, (p + 1) * SAMPLES_PER_PROMPT)
        tpc = [t / c for t, c in zip(tokens[i], cycles[i])]
        rows.append({"split": split, "batch_id": batch, "prompt_id": p, "tokens_per_cycle": round(sum(tpc) / len(tpc), 4),
                     "answers": len(tpc), "source_run": summary["name"]})
    return rows


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    rows = table(json.loads(src.read_text()), dst.name.split("-")[0])
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"{dst}: {len(rows)} prompts, tokens per cycle {min(r['tokens_per_cycle'] for r in rows)} to "
          f"{max(r['tokens_per_cycle'] for r in rows)}")
