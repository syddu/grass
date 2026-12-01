# Usage: python fit_live_cost.py --out cost.json <window table .csv> [more .csv ...]
"""Step costs of the engine from its own timings of earlier runs, for the adaptive draft length.

Input: the 64-iteration window tables that the engine's iteration log is reduced to (one .csv per
run, written by profile_engine.py). Nothing else is used: no stored numbers, no profiling batch. In
training this is the previous rollout on the same kind of GPU; the first rollout has no table, and
the engine then drafts 6 tokens per round as S3R does.

The seconds of a window are regressed (non-negative least squares) on what the engine did in it:

    forwards              forward passes: the cost that all running requests share
    n_draft, kv_draft     draft steps, and the KV tokens they read (sparse attention)
    n_verify, kv_verify   verifications, and the KV tokens they read (the whole context)
    n_normal, kv_normal   steps of direct decoding and the KV tokens they read; fitted only when the
                          runs contain at least MIN_PLAIN_STEPS of them (a run of S3R has none)

Without direct-decoding steps the file has no "plain" entry, and the engine takes the cost of a
direct step as that of a verification (an upper bound: the same pass with more query tokens). A
fitted direct step is kept between the draft step read over the whole context (one query token, the
cheapest way the engine reads KV) and that bound.

Windows with KV offloading or restoring, and windows in which a prompt is processed, are left out.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

SPEC = ["forwards", "n_draft", "n_verify", "kv_draft", "kv_verify"]
PLAIN = ["n_normal", "kv_normal"]
MIN_PLAIN_STEPS = 2000
MIN_WINDOWS = 30


def load(paths):
    t = pd.concat([pd.read_csv(p).assign(file=Path(p).name) for p in paths], ignore_index=True)
    keep = (t.offload_tokens + t.restore_tokens == 0) & (t.q_normal == t.n_normal) & (t.forwards > 0)
    return t[keep]


def nnls_fit(t, features):
    x = t[features].to_numpy(float)
    s = x.std(0) + 1e-12
    return nnls(x / s, t.seconds.to_numpy(float))[0] / s


def fit(t):
    """(cost dict for the engine, notes)."""
    notes = []
    if len(t) < MIN_WINDOWS:
        raise SystemExit(f"fit_live_cost: only {len(t)} usable windows (need {MIN_WINDOWS}); no cost file written")
    plain_steps = int(t.n_normal.sum())
    features = SPEC + PLAIN if plain_steps >= MIN_PLAIN_STEPS else SPEC
    spec_only = t[t.n_normal == 0] if plain_steps < MIN_PLAIN_STEPS else t
    c = dict(zip(features, map(float, nnls_fit(spec_only, features))))
    out = {"coef": {f: c[f] for f in SPEC}}
    if "kv_normal" in c:
        raw = (c["n_normal"], c["kv_normal"])
        lo, hi = c["kv_draft"], c["kv_verify"]
        kv = min(max(c["kv_normal"], lo), hi) if hi > 0 else c["kv_normal"]
        n0 = min(c["n_normal"], max(c["n_draft"], c["n_verify"])) if kv != c["kv_normal"] else c["n_normal"]
        out["plain"] = {"n_normal": n0, "kv_normal": kv}
        notes.append(f"direct step fitted on {plain_steps} steps: {raw[0]:.4g} s + {raw[1]:.4g} s per KV token"
                     + ("" if kv == raw[1] else f", kept within [{lo:.4g}, {hi:.4g}] per KV token: {kv:.4g}"))
    else:
        notes.append(f"{plain_steps} direct-decoding steps in these runs (fewer than {MIN_PLAIN_STEPS}): "
                     "no direct-step cost; the engine uses the verification cost as an upper bound")
    pred = spec_only[features].to_numpy(float) @ np.array([c[f] for f in features])
    out["check"] = {"windows": int(len(spec_only)), "seconds": float(spec_only.seconds.sum()),
                    "predicted_over_measured": float(pred.sum() / spec_only.seconds.sum()),
                    "median_abs_window_error": float(np.median(np.abs(pred / spec_only.seconds.to_numpy(float) - 1))),
                    "direct_steps": plain_steps, "active_mean_range": [float(spec_only.active_mean.min()), float(spec_only.active_mean.max())]}
    if out["coef"]["forwards"] <= 0 or out["coef"]["kv_verify"] <= 0:
        raise SystemExit(f"fit_live_cost: degenerate fit {out['coef']}; no cost file written")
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
    c = out["coef"]
    print(f"== step costs from {len(args.tables)} run(s), {out['check']['windows']} windows, {out['check']['seconds']:.0f} s: "
          f"forward pass {1e3 * c['forwards']:.3f} ms; draft step {1e3 * c['n_draft']:.4f} ms + {1e6 * c['kv_draft']:.4f} us/KV token; "
          f"verification {1e3 * c['n_verify']:.4f} ms + {1e6 * c['kv_verify']:.4f} us/KV token; "
          f"predicted/measured {out['check']['predicted_over_measured']:.3f}")
    for n in notes:
        print("== " + n)


if __name__ == "__main__":
    main()
