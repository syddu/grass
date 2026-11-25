#!/usr/bin/env python
"""How much the acceptance of speculation differs between the requests of one engine run.

Two sources, used when present:

1. The window tables of grid runs (``results/engine_timing/<dir>/grid-*.csv``). Every request of a
   grid run decodes the same number of tokens and all start together, so the iteration at which a
   request finishes is set by its tokens per cycle alone. The finish iterations come from the
   ``completed_last`` column (resolution: one window of 64 iterations). They are compared with
   what an iid model gives, in which every cycle of every request accepts with the run's mean
   per-token probability (the simulator's assumption).

2. The per-request record ``<name>-spec.npz`` that ``profile_engine.py`` writes with the engine
   fork's GRASS counters (fork commit 9e09be2 or later). From it: tokens per cycle per request,
   split-half reliability (first against second half of a request's cycles), how well the first
   32 cycles predict the rest, and the share of the variance that lies between prompts (requests
   of one prompt form a group: ``r % n_prompts`` in a grid run, ``r // 8`` in a replay).

Prints a table; ``--out`` also writes it to a file. Numpy only.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def finish_iterations(rows: list[dict], n: int) -> np.ndarray:
    """Upper end of the window in which each request finished, sorted."""
    fin, prev = [], 0
    for r in rows:
        c = int(r["completed_last"])
        fin += [int(r["iter_hi"])] * (c - prev)
        prev = c
    fin += [int(rows[-1]["iter_hi"])] * (n - prev)
    return np.sort(np.asarray(fin, dtype=float))


def per_token_p(acc: float, k: int) -> float:
    """Per-token acceptance p whose mean accepted share of k drafts, (sum_{i<=k} p^i) / k, is acc."""
    lo, hi = 1e-6, 1 - 1e-9
    for _ in range(60):
        p = (lo + hi) / 2
        m = sum(p ** i for i in range(1, k + 1)) / k
        lo, hi = (p, hi) if m < acc else (lo, p)
    return (lo + hi) / 2


def iid_finish_spread(n: int, tokens: int, acc: float, k: int, reps: int = 50, seed: int = 0) -> dict:
    """Spread of cycles-to-finish under the iid model: max/median and sd of tokens per cycle."""
    rng = np.random.default_rng(seed)
    p = per_token_p(acc, k)
    ratios, sds = [], []
    for _ in range(reps):
        # accepted drafts per cycle: number of leading successes, capped at k; +1 bonus token
        u = rng.random((n, int(tokens / 2) + 64, k)) < p     # enough cycles unless acc is tiny
        acc_c = np.where(u.all(axis=2), k, np.argmin(u, axis=2)) + 1
        done = np.cumsum(acc_c, axis=1) >= tokens
        assert done[:, -1].all(), "simulate more cycles"
        cyc = done.argmax(axis=1) + 1
        ratios.append(cyc.max() / np.median(cyc))
        sds.append(np.std(tokens / cyc))
    return {"max_over_median": float(np.mean(ratios)), "sd_tokens_per_cycle": float(np.mean(sds))}


def grid_table(results: Path) -> list[str]:
    lines = ["Grid runs, finish iterations from the window tables (all requests decode the same tokens):",
             f"{'run':28s} {'req':>4s} {'tokens':>6s} {'acc':>6s} {'max/med':>8s} {'iid':>6s} "
             f"{'min/med':>8s} {'tok/cyc med':>11s} {'min':>5s} {'max':>5s} {'sd':>5s} {'iid sd':>6s}"]
    for csv_path in sorted(results.glob("grid-*.csv")):
        js = json.loads(csv_path.with_suffix(".json").read_text())
        if js.get("mode") != "pillar":
            continue
        rows = list(csv.DictReader(csv_path.open()))
        n, k, T = js["num_requests"], js["stride"], js["tokens_per_request"]
        cycle = k + 2 if js.get("async_cpu", 1) else k + 1
        fin = finish_iterations(rows, n)
        tpc = T / (fin / cycle)
        acc = js["spec_accepted"] / js["spec_proposed"]
        null = iid_finish_spread(n, T, acc, k, reps=20)
        med = np.median(fin)
        lines.append(f"{csv_path.stem:28s} {n:4d} {T:6d} {acc:6.3f} {fin.max() / med:8.3f} {null['max_over_median']:6.3f} "
                     f"{fin.min() / med:8.3f} {np.median(tpc):11.2f} {tpc.min():5.2f} {tpc.max():5.2f} "
                     f"{tpc.std():5.2f} {null['sd_tokens_per_cycle']:6.3f}")
    return lines


def between_group_share(x: np.ndarray, groups: np.ndarray) -> float:
    """One-way ANOVA intraclass correlation ICC(1) of x over groups of equal or unequal size."""
    ids = np.unique(groups)
    sizes = np.array([np.sum(groups == g) for g in ids])
    if len(ids) < 2 or sizes.min() < 2:
        return float("nan")
    means = np.array([x[groups == g].mean() for g in ids])
    grand = x.mean()
    msb = np.sum(sizes * (means - grand) ** 2) / (len(ids) - 1)
    msw = sum(np.sum((x[groups == g] - x[groups == g].mean()) ** 2) for g in ids) / (len(x) - len(ids))
    n0 = (len(x) - np.sum(sizes ** 2) / len(x)) / (len(ids) - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw))


def spec_table(results: Path, early_cycles: int = 32) -> list[str]:
    lines = []
    for npz_path in sorted(results.glob("*-spec.npz")):
        name = npz_path.name[: -len("-spec.npz")]
        js = json.loads((results / f"{name}.json").read_text())
        z = np.load(npz_path)
        ip, acc, dr = z["indptr"], z["accepted"].astype(float), z["drafted"].astype(float)
        n = len(ip) - 1
        tpc, half1, half2, early, rest = [], [], [], [], []
        for i in range(n):
            a, d = acc[ip[i]:ip[i + 1]], dr[ip[i]:ip[i + 1]]
            tpc.append((a.sum() + len(a)) / len(a))
            h = len(a) // 2
            half1.append(a[:h].sum() / max(d[:h].sum(), 1))
            half2.append(a[h:].sum() / max(d[h:].sum(), 1))
            early.append(a[:early_cycles].sum() / max(d[:early_cycles].sum(), 1))
            rest.append(a[early_cycles:].sum() / max(d[early_cycles:].sum(), 1))
        tpc = np.asarray(tpc)
        if js["kind"] == "grid":
            groups = np.arange(n) % min(32, n)   # profile_engine: request r uses prompt r % 32
        else:
            groups = np.arange(n) // 8
        lines += [f"{name}: {n} requests, tokens per cycle median {np.median(tpc):.2f}, "
                  f"p5 {np.percentile(tpc, 5):.2f}, p95 {np.percentile(tpc, 95):.2f}, sd {tpc.std():.2f}",
                  f"  split-half correlation of acceptance {np.corrcoef(half1, half2)[0, 1]:.2f}; "
                  f"first {early_cycles} cycles against the rest {np.corrcoef(early, rest)[0, 1]:.2f}; "
                  f"between-prompt share (ICC) of tokens per cycle {between_group_share(tpc, groups):.2f}"]
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=HERE / "results" / "engine_timing" / "l40s-step")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    lines = grid_table(a.results)
    spec = spec_table(a.results)
    if spec:
        lines += ["", "Per-request record (engine GRASS counters):", *spec]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if a.out:
        a.out.write_text(text)


if __name__ == "__main__":
    main()
