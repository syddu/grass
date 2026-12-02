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

Which runs: the method's own earlier runs on this GPU when there are any (see own_runs below);
before its first run, the S3R runs. From S3R runs alone the direct step is never "measured".

Windows with KV offloading or restoring, and windows in which a prompt is processed, are left out.
Windows that took much longer than the fit says (the node was busy with something else) are
dropped and the fit is repeated.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

TERMS = ["forwards", "q", "kv", "qkv"]
MIN_WINDOWS = 30
MIN_PLAIN_STEPS = 2000     # from here on the direct step counts as measured
OUTLIER = 0.08             # a window more than this fraction off the fit is dropped ...
MAX_DROPPED = 0.35         # ... unless that would drop more than this share of the windows
MAX_DISAGREE = 0.15        # direct step: the two fits may differ by this fraction at most ...
MAX_REL_SE = 0.05          # ... and its standard error may be this fraction at most


OWN_RUN = re.compile(r"-a\d+-\d+p?(-|$)")     # run names of adaptive draft length: "...-k08-n4rr-g0-a2-8p-x"


def own_runs(paths):
    """The tables to fit: the method's own earlier runs when there are any, otherwise all tables.

    The engine is built for one longest draft (6 for S3R, 8 for adaptive draft length), and a pass of
    the larger build costs a few percent more at the same counts. Fitting runs of both builds together
    puts that difference on whatever else differs between the runs, the direct steps, and gave a direct
    step at a third of its real cost (Dec 1, job 31244490). So the costs of adaptive draft length come
    from its own runs; only before its first run, when there are none, from the S3R runs.
    """
    own = [p for p in paths if OWN_RUN.search(Path(p).stem)]
    return (own, True) if own else (list(paths), False)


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
    # The direct step counts as measured when enough of them were timed and the estimate does not hang
    # on how the fit was made: ordinary least squares over the same windows must give the same cost per KV
    # token within MAX_DISAGREE, with a standard error of at most MAX_REL_SE of it.
    direct = m["kv"] + m["qkv"]
    xk, yk = x[keep], y[keep]       # the same windows as the fit: a few disturbed ones would decide the test
    ols = np.linalg.lstsq(xk, yk, rcond=None)[0]
    cov = ((yk - xk @ ols) ** 2).sum() / max(len(yk) - xk.shape[1], 1) * np.linalg.pinv(xk.T @ xk)
    v = np.array([0.0, 0.0, 1.0, 1.0])
    direct_ols, direct_se = float(v @ ols), float(np.sqrt(max(v @ cov @ v, 0.0)))
    agree = direct_ols > 0 and abs(direct - direct_ols) <= MAX_DISAGREE * direct_ols and direct_se <= MAX_REL_SE * direct_ols
    measured = plain_steps >= MIN_PLAIN_STEPS and bool(agree)
    notes.append(f"{plain_steps} direct-decoding steps in these runs: the cost of a direct step is "
                 + ("measured" if measured else "an estimate from the other steps"
                    + ("" if plain_steps < MIN_PLAIN_STEPS else
                       f" (two ways of fitting disagree: {1e6 * direct:.4f} and {1e6 * direct_ols:.4f} +- {1e6 * direct_se:.4f} us per KV token)")))
    pred = x[keep] @ c
    out = {
        "model": m,
        "plain_measured": measured,
        # the same costs in the older layout (a verification of 6 drafts), for readers of the file
        "coef": {"forwards": m["forwards"], "n_draft": m["q"], "kv_draft": m["kv"] + m["qkv"],
                 "n_verify": 7 * m["q"], "kv_verify": m["kv"] + 7 * m["qkv"]},
        "plain": {"n_normal": m["q"], "kv_normal": m["kv"] + m["qkv"]},
        "check": {"windows": int(keep.sum()), "windows_left_out": int((~keep).sum()), "seconds": float(y[keep].sum()),
                  "predicted_over_measured": float(pred.sum() / y[keep].sum()),
                  "median_abs_window_error": float(np.median(np.abs(pred / y[keep] - 1))),
                  # read by the engine as "direct steps already timed": 0 when there are enough of them but
                  # they did not give a usable cost, so that the next run takes direct steps on purpose again
                  "direct_steps": plain_steps if measured or plain_steps < MIN_PLAIN_STEPS else 0,
                  "direct_steps_timed": plain_steps,
                  "direct_us_per_kv_token": 1e6 * direct, "direct_us_per_kv_token_ols": 1e6 * direct_ols,
                  "direct_us_per_kv_token_ols_se": 1e6 * direct_se,
                  "active_mean_range": [float(t.active_mean.min()), float(t.active_mean.max())]},
    }
    return out, notes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tables", nargs="+", help="window tables (.csv) of earlier runs on this GPU type")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tables, own = own_runs(args.tables)
    out, notes = fit(load(tables))
    if not own:
        out["plain_measured"] = False      # runs of S3R hold no direct steps of the method
    out["own_runs_only"] = own
    notes.insert(0, f"fitted on the {len(tables)} earlier run(s) of adaptive draft length" if own
                 else f"no run of adaptive draft length yet: fitted on the {len(tables)} S3R run(s)")
    out["source"] = "fit_live_cost.py on " + ", ".join(Path(p).name for p in tables)
    out["notes"] = notes
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    m = out["model"]
    print(f"== step costs from {len(tables)} run(s), {out['check']['windows']} windows, {out['check']['seconds']:.0f} s: "
          f"forward pass {1e3 * m['forwards']:.3f} ms; per query token {1e3 * m['q']:.4f} ms; per KV token read "
          f"{1e6 * m['kv']:.4f} us + {1e6 * m['qkv']:.4f} us per query token; direct step "
          f"{1e3 * m['q']:.4f} ms + {1e6 * (m['kv'] + m['qkv']):.4f} us/KV token; predicted/measured {out['check']['predicted_over_measured']:.3f}")
    for n in notes:
        print("== " + n)


if __name__ == "__main__":
    main()
