#!/usr/bin/env python
"""Is the acceptance of speculation a property of the prompt (GRPO group), and what would a draft
length per group gain? Reads the per-request records ``<run>-spec.npz`` (see profile_engine.py).

    python acceptance_groups.py --results results/engine_timing/l40s-acc --out results/acceptance_groups_l40s.txt

Per run:
  * accepted share of drafted tokens per request inside fixed windows of output position, so that
    requests of different length are compared at the same context length; its intraclass
    correlation over prompts (ICC(1)) and the correlation of a request with the mean of its
    siblings in the same window;
  * how well the first 256 tokens predict tokens 256 to 1,024: the request's own, its siblings';
  * the survival curve (share of cycles in which the first j drafts are all accepted) per prompt
    from cycles after token 256, extended beyond the measured draft length with the last
    conditional rate, and tokens per iteration tau(k) / (k + 2) for k = 1..10: the k that is best
    for all prompts together, the best k per prompt, and the gain of the latter over the former.
    This counts iterations, not seconds: it ignores what a query token costs.

Groups: request r of a grid run uses prompt r % 32, of a replay prompt r // 8. Numpy only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from acceptance_spread import between_group_share

HERE = Path(__file__).resolve().parent
WINDOWS = ((0, 256), (256, 1024), (1024, 1600))


def load(results: Path, name: str):
    js = json.loads((results / f"{name}.json").read_text())
    z = np.load(results / f"{name}-spec.npz")
    ip = z["indptr"]
    n = len(ip) - 1
    groups = np.arange(n) % 32 if js["kind"] == "grid" else np.arange(n) // 8
    cyc = [(z["accepted"][ip[i]:ip[i + 1]].astype(np.int64), z["drafted"][ip[i]:ip[i + 1]].astype(np.int64))
           for i in range(n)]
    return js, cyc, groups, np.asarray(js["output_tokens"])


def window_share(cyc, out, lo: int, hi: int) -> np.ndarray:
    """Accepted share of drafted tokens in cycles that start at output position [lo, hi); nan for
    requests shorter than hi."""
    r = np.full(len(cyc), np.nan)
    for i, (a, d) in enumerate(cyc):
        pos = np.cumsum(a + 1) - (a + 1)
        m = (pos >= lo) & (pos < hi)
        if out[i] >= hi and d[m].sum() > 0:
            r[i] = a[m].sum() / d[m].sum()
    return r


def sibling_mean(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Mean of x over the other members of the group (nan where there is none)."""
    r = np.full(len(x), np.nan)
    for i in range(len(x)):
        m = (groups == groups[i]) & ~np.isnan(x)
        m[i] = False
        if m.any():
            r[i] = x[m].mean()
    return r


def corr(a, b) -> float:
    ok = ~np.isnan(a) & ~np.isnan(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else float("nan")


def group_survival(cyc, groups, k: int, after: int = 256, k_max: int = 10) -> np.ndarray:
    ids = np.unique(groups)
    s = np.zeros((len(ids), k))
    cnt = np.zeros(len(ids))
    for i, (a, d) in enumerate(cyc):
        m = (d == k) & (np.cumsum(a + 1) > after)
        g = np.searchsorted(ids, groups[i])
        for j in range(1, k + 1):
            s[g, j - 1] += (a[m] >= j).sum()
        cnt[g] += m.sum()
    s /= cnt[:, None]
    cols = [s]
    ratio, cur = s[:, -1] / s[:, -2], s[:, -1]
    for _ in range(k + 1, k_max + 1):
        cur = cur * ratio
        cols.append(cur[:, None])
    return np.concatenate(cols, axis=1)


def report(results: Path, name: str) -> list[str]:
    js, cyc, groups, out = load(results, name)
    k = js["stride"]
    full = np.array([a.sum() / d.sum() for a, d in cyc])
    lines = [f"{name}: {len(cyc)} requests, accepted share mean {full.mean():.3f}, sd {full.std():.3f}, "
             f"correlation with output length {corr(full, out.astype(float)):+.2f}"]
    shares = {}
    for lo, hi in WINDOWS:
        w = shares[(lo, hi)] = window_share(cyc, out, lo, hi)
        ok = ~np.isnan(w)
        multi = ok & np.isin(groups, [g for g in np.unique(groups[ok]) if (groups[ok] == g).sum() >= 2])
        lines.append(f"  tokens {lo:4d}-{hi:4d}: {ok.sum():3d} requests, mean {np.nanmean(w):.3f}, sd {np.nanstd(w):.3f}, "
                     f"ICC over prompts {between_group_share(w[multi], groups[multi]):.2f}, "
                     f"r with siblings' mean {corr(w, sibling_mean(w, groups)):.2f}")
    early, later = shares[WINDOWS[0]], shares[WINDOWS[1]]
    sib = sibling_mean(early, groups)
    lines.append(f"  tokens 256-1024 predicted from the first 256 tokens: own r {corr(early, later):.2f}, "
                 f"siblings' r {corr(sib, later):.2f}")
    s = group_survival(cyc, groups, k)
    ks = np.arange(1, s.shape[1] + 1)
    rate = (1 + np.cumsum(s, axis=1)) / (ks + 2)[None, :]
    pooled = rate.mean(axis=0)
    best = ks[rate.argmax(axis=1)]
    tau = 1 + s[:, :k].sum(axis=1)
    lines += [f"  survival after token 256, all prompts, j=1..{k}: " + " ".join(f"{x:.3f}" for x in s[:, :k].mean(axis=0)),
              f"  tokens per cycle at k={k} by prompt: min {tau.min():.2f}, median {np.median(tau):.2f}, max {tau.max():.2f}",
              "  tokens per iteration by k=1..10, all prompts: " + " ".join(f"{x:.3f}" for x in pooled)
              + f"  (best k={ks[pooled.argmax()]}; k>{k} extrapolated)",
              "  best k per prompt (count of prompts for k=1..10): " + " ".join(str(int((best == x).sum())) for x in ks),
              f"  a draft length per prompt against the best common one: {100 * (rate.max(axis=1).mean() / pooled.max() - 1):+.2f}% tokens per iteration"]
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=HERE / "results" / "engine_timing" / "l40s-acc")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    lines: list[str] = []
    for p in sorted(a.results.glob("*-spec.npz")):
        lines += report(a.results, p.name[: -len("-spec.npz")]) + [""]
    text = "\n".join(lines)
    print(text, end="")
    if a.out:
        a.out.write_text(text)


if __name__ == "__main__":
    main()
