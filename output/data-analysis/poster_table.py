# Usage (from output/data-analysis): PYTHONPATH=../code python poster_table.py
"""One table of every finished result for the poster: results/poster/speedups.csv (+ summary.csv).

Speed-up = S3R time / method time - 1 (positive = faster than S3R), rollout time = slowest share.
- group-aware (draft 6), verl split + speculation (contig, draft 6) and plain verl (plain decoding, contig)
  come from results/engine_timing/l40s-mg[-eval][-r2] (replays); S3R there is placement rr of the same folder.
- adaptive / both / joint come from results/adaptive_test/<dir>; S3R is the one in the same job. The two
  halves of a 32-GPU job of the shared queue (<dir>-h1, -h2: shares 0-15 and 16-31) are one run.
- split: profiling (batches 0-9 of prompts/profiling.jsonl) or evaluation (batches 0-9 of evaluation.jsonl;
  the new batches of the final report). Folders of the shared queue (slurm/run_all.sh) start with p or e,
  the -eval folders hold evaluation runs, everything else is profiling.
- plain verl is also SIMULATED at 2-32 GPUs (method "plain verl, simulated ...": cost model, x0.975
  calibration, within ~2.5% of measured plain-decoding shares); the measured rows supersede it.
A run is excluded (used=0) when its slowest share was still learning step costs, or when the slowest
share of the method or of S3R ran >10% slower per iteration than the median share (slow node).
Where a batch and GPU count have several clean runs, the latest is used (reruns win).
"""
import csv, json, re, statistics as S, math
from pathlib import Path
import numpy as np
from grass.placement import place

R = Path("results")
C = json.load(open(R / "cycle_cost_l40s.json"))
F, NN, KV = C["coef"]["forwards"], C["plain"]["n_normal"], C["plain"]["kv_normal"]


def state_of(d):
    c = d.get("adaptive_cost")
    if c is None: return "nocost"
    if "own_runs_only" not in c and "-a2-8p-" in c.get("source", ""): return "mixed"
    return "measured" if c.get("plain_measured") else "first"


def split_of(name):
    return "evaluation" if re.match(r"e\d\d-", name) or "-eval" in name else "profiling"


runs = {}   # (src, split, b, n, arm) -> {g: (sec, it, state)}
for out in sorted((R / "adaptive_test").iterdir()):
    if not out.is_dir(): continue
    src = re.sub(r"-h[12](?=-|$)", "", out.name)    # the two halves of a 32-GPU job are one run
    for p in out.glob("replay-*.json"):
        try: d = json.loads(p.read_text())
        except Exception: continue
        if "engine_seconds" not in d or d.get("lengths", "forced") != "forced": continue
        b = int(p.stem.split("-b")[1][:2])
        if d.get("mode") == "pillar" and d.get("stride") == 6 and not d.get("adaptive") and p.stem.endswith(("-k06", f"-g{d.get('shard', 0)}")):
            arm, st = "s3r", ""
        elif d.get("adaptive") == "2-8+plain" and p.stem.endswith("-x"):
            arm = {"rr": "adaptive", "prompt_est": "both", "groups_est": "both", "joint_adapt": "joint"}.get(d.get("placement") or "rr")
            st = state_of(d)
            if not arm: continue
        else: continue
        runs.setdefault((src, split_of(out.name), b, int(d.get("shards", 1)), arm), {})[int(d.get("shard", 0))] = (d["engine_seconds"], d.get("iterations"), st)
MG = [f for f in sorted((R / "engine_timing").glob("l40s-mg*")) if re.fullmatch(r"l40s-mg(-eval)?(-r2)?", f.name)]
for f in MG:
    for p in f.glob("replay-b*-forced-*.json"):
        m = re.match(r"replay-b(\d+)-forced-(k06|full)(?:-n(\d+)([a-z_]+))?(?:-g(\d+))?$", p.stem)
        if not m: continue
        d = json.loads(p.read_text()); pl = m[4] or "rr"
        if m[2] == "full": arm = "plain_verl" if pl in ("contig", "rr") and (m[3] is None) == (pl == "rr") else None
        else: arm = {"rr": "s3r", "contig": "verl_split", "prompt_est": "ga_prompt", "groups_est": "ga_groups"}.get(pl)
        if arm: runs.setdefault((f.name, split_of(f.name), int(m[1]), int(m[3] or 1), arm), {})[int(d.get("shard", 0))] = (d["engine_seconds"], d.get("iterations"), "")


def summ(src, sp, b, n, arm, check_slow=True):
    s = runs.get((src, sp, b, n, arm), {})
    if len(s) < n: return None
    sh = [s[g] for g in range(n)]
    gi = max(range(n), key=lambda g: sh[g][0]); top = sh[gi]
    slow = None
    if check_slow and n >= 2 and top[1]:   # at 2 GPUs the median of the one other share
        others = [x[0] / x[1] for k, x in enumerate(sh) if k != gi and x[1]]
        r = (top[0] / top[1]) / S.median(others)
        if r > 1.10: slow = r
    return dict(t=top[0], g=gi, slow=slow, toplearn=top[2] not in ("", "measured"))


def order(src):
    if src.startswith("req-"): return int(src[4:])
    return 1000 if src.endswith("-r2") else 500


rows = []
MGN = {f.name for f in MG}
for (src, sp, b, n) in sorted({k[:4] for k in runs}, key=lambda k: (order(k[0]), k)):
    base = summ(src, sp, b, n, "s3r", check_slow=(src not in MGN))
    if not base: continue
    arms = {k[4] for k in runs if k[:4] == (src, sp, b, n)} - {"s3r"}
    for arm in sorted(arms):
        if src in MGN:
            if arm == "ga_prompt" and n < 8 or arm == "ga_groups" and n >= 8: continue
            method = {"ga_prompt": "group-aware", "ga_groups": "group-aware", "verl_split": "verl split + speculation (draft 6)",
                      "plain_verl": "plain verl (no speculation, verl split)"}[arm]
            i = summ(src, sp, b, n, arm, check_slow=False)
        else:
            method = {"adaptive": "adaptive draft length", "both": "both independently", "joint": "joint (GRASS)"}[arm]
            i = summ(src, sp, b, n, arm)
        if not i: continue
        why = []
        if i["toplearn"]: why.append("slowest share still learning step costs")
        if i["slow"]: why.append(f"slow node on share g{i['g']} ({i['slow']:.2f}x per iteration)")
        if base["slow"]: why.append("S3R slow node")
        rows.append(dict(split=sp, batch=b, gpus=n, method=method, s3r_seconds=round(base["t"], 1), method_seconds=round(i["t"], 1),
                         speedup_pct=round(100 * (base["t"] / i["t"] - 1), 2), kind="measured", source=f"{src}",
                         excluded="; ".join(why), used=0 if why else 1))
# latest clean run wins
seen = {}
for r in rows:
    if r["used"]:
        k = (r["split"], r["batch"], r["gpus"], r["method"])
        if k in seen: seen[k]["used"] = 0; seen[k]["excluded"] = f"superseded by {r['source']}"
        seen[k] = r


# plain verl: simulated at 2-32, measured at 1 GPU
def batch(sp, b):
    t = list(csv.DictReader(open(R / f"lengths/{sp}-batch{b:02d}.csv")))
    return (np.array([int(x["prompt_tokens"]) for x in t]), np.minimum(np.array([int(x["length"]) for x in t]), 8445),
            np.array([int(x["prompt_id"]) for x in t]))


def share_time(p, L):
    t = np.arange(1, int(L.max()) + 1); o = np.argsort(L); Ls, ps = L[o], p[o]
    running = len(L) - np.searchsorted(Ls, t, side="left")
    cp = np.cumsum(ps[::-1])[::-1]; idx = np.searchsorted(Ls, t, side="left")
    psum = np.where(idx < len(L), cp[np.minimum(idx, len(L) - 1)], 0)
    return float(np.sum(F + NN * running + KV * (psum + running * t)))


for sp, src in (("profiling", "l40s-mg"), ("evaluation", "l40s-mg-eval")):
  for n in (2, 4, 8, 16, 32):
    for b in range(10):
        base = summ(src, sp, b, n, "s3r", check_slow=False)
        if not base: continue
        p, L, g = batch(sp, b)
        v = 0.975 * max(share_time(p[x], L[x]) for x in place("contig", n, p, L, g))
        rows.append(dict(split=sp, batch=b, gpus=n, method="plain verl, simulated (no speculation, verl split)", s3r_seconds=round(base["t"], 1),
                         method_seconds=round(v, 1), speedup_pct=round(100 * (base["t"] / v - 1), 2), kind="simulated",
                         source="poster_table.py cost model", excluded="", used=1))
for b in (0, 7, 8):
    f = json.load(open(R / f"engine_timing/l40s/replay-b{b:02d}-forced-full.json")); k = json.load(open(R / f"engine_timing/l40s/replay-b{b:02d}-forced-k06.json"))
    rows.append(dict(split="profiling", batch=b, gpus=1, method="plain verl (no speculation, verl split)", s3r_seconds=round(k["engine_seconds"], 1),
                     method_seconds=round(f["engine_seconds"], 1), speedup_pct=round(100 * (k["engine_seconds"] / f["engine_seconds"] - 1), 2),
                     kind="measured", source="engine_timing/l40s (same job)", excluded="", used=1))

out = R / "poster"; out.mkdir(exist_ok=True)
cols = ["split", "batch", "gpus", "method", "s3r_seconds", "method_seconds", "speedup_pct", "kind", "used", "excluded", "source"]
rows.sort(key=lambda r: (r["method"], r["gpus"], r["split"], r["batch"], -r["used"]))
with open(out / "speedups.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, cols); w.writeheader(); w.writerows(rows)
summ_rows = []
for sps in (("profiling",), ("evaluation",), ("profiling", "evaluation")):   # each split, then both together
  for m in sorted({r["method"] for r in rows}):
    for n in (1, 2, 4, 8, 16, 32):
        v = {(r["split"][0], r["batch"]): r["speedup_pct"] for r in rows if r["method"] == m and r["gpus"] == n and r["used"] and r["split"] in sps}
        if not v: continue
        x = list(v.values()); k = len(x)
        kinds = {r["kind"] for r in rows if r["method"] == m and r["gpus"] == n and r["used"] and r["split"] in sps}
        summ_rows.append(dict(split="+".join(sps), method=m, gpus=n, batches=" ".join(f"{a}{b}" for a, b in sorted(v)), n_batches=k, mean_speedup_pct=round(S.mean(x), 2),
                              se=round(S.stdev(x) / math.sqrt(k), 2) if k > 1 else "", min=round(min(x), 2), max=round(max(x), 2),
                              kind="/".join(sorted(kinds))))
with open(out / "summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(summ_rows[0])); w.writeheader(); w.writerows(summ_rows)
for s in summ_rows: print(s)
