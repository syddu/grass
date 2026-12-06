# Usage: python suspect.py --dir <result dir> --batch <b> --n <GPUs> [--g0 G0 --g1 G1] [--only REGEX]
"""Is one finished job's result trustworthy? Prints OK, or RERUN <reason> plus the node to avoid.

The runs of the job are grouped by arm (same file name apart from the share -gNN). In every arm with
at least two shares, the share with the longest time is checked:
  - slow node: its time per engine iteration is at least 10% (30% for the whole-prompt placements
    contig and groups_*, whose shares differ in load by design) above the median of the other shares of
    that arm (at 2 GPUs the median of one other share: the earlier check needed 4 shares and missed
    batch 9 at 2 GPUs, where S3R share 0 ran 11% slower per step on the same node);
  - still learning: an adaptive run whose step costs were not yet measured (plain_measured false).
The rollout time of a batch is its slowest share, so only that share can distort the result.
Unscored warm-up runs (-warm) are left out. Exit code 0 always; the first word of the output decides.
"""
import argparse, json, re, statistics
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--dir", type=Path, required=True)
ap.add_argument("--batch", type=int, required=True)
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--g0", type=int, default=0)
ap.add_argument("--g1", type=int, default=None)
ap.add_argument("--only", default="", help="only arms whose name matches this regular expression")
ap.add_argument("--slow", type=float, default=1.10)
ap.add_argument("--slow-whole", type=float, default=1.30)
a = ap.parse_args()
g1 = a.n if a.g1 is None else a.g1

arms = {}
for p in a.dir.glob(f"replay-b{a.batch:02d}-*.json"):
    if "-warm" in p.stem:
        continue
    try:
        d = json.loads(p.read_text())
    except Exception:
        continue
    if "engine_seconds" not in d or int(d.get("shards", 1)) != a.n:
        continue
    g = int(d.get("shard", 0))
    if not a.g0 <= g < g1:
        continue
    arm = re.sub(r"-g\d+(?=-|$)", "", p.stem)
    if a.only and not re.search(a.only, arm):
        continue
    arms.setdefault(arm, []).append(d)

found = []
for arm, runs in sorted(arms.items()):
    if len(runs) < 2:
        continue
    top = max(runs, key=lambda r: r["engine_seconds"])
    others = [r["engine_seconds"] / r["iterations"] for r in runs if r is not top and r.get("iterations")]
    if top.get("iterations") and others:
        ratio = (top["engine_seconds"] / top["iterations"]) / statistics.median(others)
        # whole-prompt placements (contig = verl's split, groups_*) load the shares unevenly by design, so
        # their heaviest share is legitimately slower per step: a higher bar (contig reaches 1.20x on clean nodes)
        bar = a.slow_whole if re.search(r"n\d+(contig|groups_)", arm) else a.slow
        if ratio >= bar:
            found.append((f"slow-node {arm} share {top.get('shard')} {ratio:.2f}x per step", top.get("node", "")))
    c = top.get("adaptive_cost", "absent")
    if top.get("adaptive") and (c is None or (isinstance(c, dict) and not c.get("plain_measured"))):
        found.append((f"still-learning {arm} share {top.get('shard')}", ""))
if found:
    nodes = sorted({n for _, n in found if n})
    print("RERUN", "; ".join(r for r, _ in found), "| exclude=" + ",".join(nodes))
else:
    print("OK", f"{sum(len(r) for r in arms.values())} runs in {len(arms)} arms")
