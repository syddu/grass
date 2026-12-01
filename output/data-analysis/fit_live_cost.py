# Usage: python fit_live_cost.py --out cost.json <window table .csv> [more .csv ...]
"""Step costs of the engine from its own timings of earlier runs, for the adaptive draft length.

Input: the 64-iteration window tables that the engine's iteration log is reduced to (one .csv per
run, written by profile_engine.py). Nothing else is used: no stored numbers, no profiling batch. In
training this is the previous rollout on the same kind of GPU; the first rollout has no table, and
the engine then drafts 6 tokens per round as S3R does.

The seconds of a window are regressed (non-negative least squares) on four counts of what the engine
did in it, the same four for every kind of step:

    forwards   forward passes: the cost that all running requests share
    q          tokens fed to the model (query tokens)
    kv         KV tokens read by a step, counted once per step
    qkv        KV tokens read times the query tokens of the step

A step of one request then costs  q * c_q + kv * (c_kv + q * c_qkv):
    draft step      q = 1, kv = the sparse part of the context
    verification    q = draft length + 1, kv = the whole context
    direct step     q = 1, kv = the whole context
Because the three kinds of step share the coefficients, a rollout of S3R alone already gives an
estimate of a direct step, although it contains none (the engine's own separate counts of drafts
and verifications move together in such a run and cannot be told apart, which is why they are not
fitted separately). That estimate is rough (about a third too low on an L40S); once a rollout
contains direct steps the fit is within a few percent, so the estimate corrects itself after the
first rollout that falls back.

Windows with KV offloading or restoring, and windows in which a prompt is processed, are left out.
Windows that took much longer than the fit says (the node was busy with something else) are
dropped and the fit is repeated.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

TERMS = ["forwards", "q", "kv", "qkv"]
MIN_WINDOWS = 30
MIN_PLAIN_STEPS = 2000     # from here on the direct step counts as measured
OUTLIER = 0.08             # a window more than this fraction off the fit is dropped ...
MAX_DROPPED = 0.35         # ... unless that would drop more than this share of the windows


def load(paths):
    t = pd.concat([pd.read_csv(p).assign(file=Path(p).name) for p in paths], ignore_index=True)
    keep = (t.offload_tokens + t.restore_tokens == 0) & (t.q_normal == t.n_normal) & (t.forwards > 0)
    return t[keep]


def design(t):
    return np.column_stack([
        t.forwards,
        t.q_normal + t.q_draft + t.q_verify,
        t.kv_normal + t.kv_draft + t.kv_verify,
        t.qkv_normal + t.qkv_draft + t.qkv_verify,
    ]).astype(float)


def nnls_fit(x, y):
    s = x.std(0) + 1e-12
    return nnls(x / s, y)[0] / s


def fit(t):
    """(cost dict for the engine, notes)."""
    notes = []
    if len(t) < MIN_WINDOWS:
        raise SystemExit(f"fit_live_cost: only {len(t)} usable windows (need {MIN_WINDOWS}); no cost file written")
    x, y = design(t), t.seconds.to_numpy(float)
    keep = np.ones(len(t), bool)
    for _ in range(4):
        c = nnls_fit(x[keep], y[keep])
        off = np.abs(x @ c / y - 1)
        new = off <= max(OUTLIER, np.quantile(off, 1 - MAX_DROPPED))
        if (new == keep).all():
            break
        keep = new
    c = nnls_fit(x[keep], y[keep])
    if not keep.all():
        notes.append(f"{int((~keep).sum())} of {len(t)} windows left out as disturbed (more than {OUTLIER:.0%} off the fit)")
    m = dict(zip(TERMS, map(float, c)))
    if m["forwards"] <= 0 or m["kv"] + m["qkv"] <= 0:
        raise SystemExit(f"fit_live_cost: degenerate fit {m}; no cost file written")
    plain_steps = int(t.n_normal.sum())
    notes.append(f"{plain_steps} direct-decoding steps in these runs: the cost of a direct step is "
                 + ("measured" if plain_steps >= MIN_PLAIN_STEPS else "an estimate from the other steps"))
    pred = x[keep] @ c
    out = {
        "model": m,
        "plain_measured": plain_steps >= MIN_PLAIN_STEPS,
        # the same costs in the older layout (a verification of 6 drafts), for readers of the file
        "coef": {"forwards": m["forwards"], "n_draft": m["q"], "kv_draft": m["kv"] + m["qkv"],
                 "n_verify": 7 * m["q"], "kv_verify": m["kv"] + 7 * m["qkv"]},
        "plain": {"n_normal": m["q"], "kv_normal": m["kv"] + m["qkv"]},
        "check": {"windows": int(keep.sum()), "windows_left_out": int((~keep).sum()), "seconds": float(y[keep].sum()),
                  "predicted_over_measured": float(pred.sum() / y[keep].sum()),
                  "median_abs_window_error": float(np.median(np.abs(pred / y[keep] - 1))),
                  "direct_steps": plain_steps,
                  "active_mean_range": [float(t.active_mean.min()), float(t.active_mean.max())]},
    }
    return out, notes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tables", nargs="+", help="window tables (.csv) of earlier runs on this GPU type")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out, notes = fit(load(args.tables))
    out["source"] = "fit_live_cost.py on " + ", ".join(Path(p).name for p in args.tables)
    out["notes"] = notes
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    m = out["model"]
    print(f"== step costs from {len(args.tables)} run(s), {out['check']['windows']} windows, {out['check']['seconds']:.0f} s: "
          f"forward pass {1e3 * m['forwards']:.3f} ms; per query token {1e3 * m['q']:.4f} ms; per KV token read "
          f"{1e6 * m['kv']:.4f} us + {1e6 * m['qkv']:.4f} us per query token; direct step "
          f"{1e3 * m['q']:.4f} ms + {1e6 * (m['kv'] + m['qkv']):.4f} us/KV token; predicted/measured {out['check']['predicted_over_measured']:.3f}")
    for n in notes:
        print("== " + n)


if __name__ == "__main__":
    main()
