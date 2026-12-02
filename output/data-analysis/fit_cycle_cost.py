# Usage: python fit_cycle_cost.py   (writes results/cycle_cost_l40s.json and results/cycle_cost_l40s.txt)
"""What one draft step and one verification of one request cost on the L40S, from the window tables.

The seconds of a 64-iteration window are regressed (non-negative least squares) on what the engine
did in it: forward passes (one per iteration, the fixed cost), draft steps, verifications, and the KV
tokens that the draft steps and the verifications read. A speculation cycle of one request with draft
length k and a context of ctx tokens then costs

    k * (n_draft + kv_draft * sparse(ctx)) + n_verify + kv_verify * ctx        seconds,

next to the k + 2 iterations it takes. This is the cost that `adaptive_sim.py` uses to choose a draft
length per request.

Data: the multi-GPU replays of profiling batches 0 to 3 at draft length 6 and with the running-count
schedule `12:4,4:6` (`l40s-mg`, windows without KV offloading, every fourth window so that the grid
has weight) and the synchronized grid at draft lengths 2 to 10 with 1 to 32 requests (`l40s-dla`,
`l40s-dlb`). The text file reports predicted over measured seconds for every grid cell, for the
replays by number of running requests, and for each grid draft length when it is left out of the fit.
"""
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

D = Path(__file__).resolve().parent
FEATURES = ["forwards", "n_draft", "n_verify", "kv_draft", "kv_verify"]


def fit(t):
    x = t[FEATURES].to_numpy(float)
    s = x.std(0) + 1e-12
    return nnls(x / s, t.seconds.to_numpy())[0] / s


def main():
    mg = pd.concat([pd.read_csv(f).assign(src="schedule 12:4" if "-d12x4" in f else "draft 6")
                    for f in sorted(glob.glob(str(D / "results/engine_timing/l40s-mg/replay-b0[0-3]-forced-k06*.csv")))])
    mg = mg[mg.offload_tokens + mg.restore_tokens == 0]
    grid = pd.concat([pd.read_csv(f).assign(k=int(re.search(r"-k(\d+)", f)[1]), n=int(re.search(r"b(\d+)-k", f)[1]))
                      for f in sorted(glob.glob(str(D / "results/engine_timing/l40s-dl[ab]/grid-b*-k*.csv")))])
    train = mg.iloc[::4]
    coef = fit(pd.concat([train, grid]))
    out = ["Cycle cost on the L40S (fit_cycle_cost.py). Coefficients in seconds:"]
    out += [f"  {f:10s} {c:.4g}" for f, c in zip(FEATURES, coef)]
    grid = grid.assign(p=grid[FEATURES].to_numpy(float) @ coef)
    mg = mg.assign(p=mg[FEATURES].to_numpy(float) @ coef)
    r = grid.groupby(["n", "k"])[["p", "seconds"]].sum()
    out += ["", "Grid, predicted / measured seconds (rows: requests, columns: draft length):",
            (r.p / r.seconds).unstack().round(3).to_string()]
    out += ["", "Replays, predicted / measured seconds by number of running requests:"]
    for src, t in mg.groupby("src"):
        parts = {"all": t, "more than 12": t[t.active_mean > 12],
                 "5 to 12": t[(t.active_mean >= 5) & (t.active_mean <= 12) & (t.completed_last > 0)],
                 "at most 4": t[t.active_mean <= 4]}
        out.append(f"  {src:14s} " + ", ".join(f"{k} {v.p.sum() / v.seconds.sum():.3f}" for k, v in parts.items()))
    out += ["", "Grid draft length left out of the fit, predicted / measured seconds of its runs:"]
    for k in sorted(grid.k.unique()):
        c = fit(pd.concat([train, grid[grid.k != k]]))
        t = grid[grid.k == k]
        out.append(f"  draft length {k:2d}: {(t[FEATURES].to_numpy(float) @ c).sum() / t.seconds.sum():.3f}")
    # plain decoding (no draft): seconds of a step beyond the fixed cost, per request and per KV token read,
    # from the grid runs in plain mode, with the fixed cost per forward pass held at the value above
    full = pd.concat([pd.read_csv(f).assign(n=int(re.search(r"b(\d+)-full", f)[1]))
                      for f in sorted(glob.glob(str(D / "results/engine_timing/l40s-dl[ab]/grid-b*-full.csv")))])
    x = full[["n_normal", "kv_normal"]].to_numpy(float)
    sx = x.std(0)
    plain = nnls(x / sx, (full.seconds - coef[0] * full.forwards).to_numpy())[0] / sx
    full = full.assign(p=coef[0] * full.forwards + x @ plain)
    r = full.groupby("n")[["p", "seconds"]].sum()
    out += ["", f"Plain decoding step: {plain[0]:.4g} s per request + {plain[1]:.4g} s per KV token read; "
            "predicted / measured seconds by number of requests: "
            + ", ".join(f"{n}: {v:.3f}" for n, v in (r.p / r.seconds).items())]
    (D / "results/cycle_cost_l40s.txt").write_text("\n".join(out) + "\n")
    json.dump({"coef": dict(zip(FEATURES, map(float, coef))),
               "plain": {"n_normal": float(plain[0]), "kv_normal": float(plain[1])}, "source": "fit_cycle_cost.py: l40s-mg replays b0-3 "
               "(draft 6 and schedule 12:4, windows without offloading, every fourth) and the l40s-dla/dlb grid"},
              open(D / "results/cycle_cost_l40s.json", "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
