#!/usr/bin/env python
"""Task 7: fit the engine cost model on the window tables written by profile_engine.py.

    python fit_engine_cost.py results/engine_timing/l40s --gpu l40s --out results/engine_cost_l40s.json

Reads every ``<run>.csv`` in the given directories. The model and the fitting choices are described
in ``grass.engine_cost``. Two fits are made and both are written:

``grid``  on the synchronized grid runs only. Nothing is offloaded in those, so the cost of moving
          KV tokens is not identified and its coefficient is zero. The replay runs are then a test
          on iterations the fit has not seen: the table printed at the end compares measured and
          predicted time per run.
``all``   on every run, replays included. This is the fit that has a cost for moved KV tokens.
          It is also made when there are replays and no grid runs yet, and says so in its source.

Shakedown runs (``-t<tokens>`` in the name) are left out: they exist to show that the setup works.

Uses numpy and the standard library only, so it also runs in the engine's conda environment at the
end of a profiling job. A few seconds of CPU on small files.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
from grass.engine_cost import FEATURES, EngineCost, fit_engine_cost  # noqa: E402

TEXT_COLUMNS = ("run", "gpu", "kind", "mode")


def read_tables(dirs: list[Path]) -> dict[str, np.ndarray]:
    """All window tables below ``dirs`` as one table: column name -> array."""
    files = sorted(f for d in dirs for f in Path(d).glob("*.csv") if not re.search(r"-t\d+$", f.stem) and not f.stem.startswith("gpu-"))
    if not files:
        raise SystemExit(f"no window tables (*.csv) in {[str(d) for d in dirs]}")
    rows: list[dict] = []
    for f in files:
        with f.open() as fh:
            rows.extend(csv.DictReader(fh))
    names = list(rows[0])
    out: dict[str, np.ndarray] = {}
    for name in names:
        vals = [r[name] for r in rows]
        out[name] = np.array(vals) if name in TEXT_COLUMNS else np.array(vals, dtype=float)
    return out


def subset(t: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[mask] for k, v in t.items()}


def per_run(t: dict[str, np.ndarray], model: EngineCost) -> list[dict]:
    pred = model.predict(t)
    out = []
    for run in sorted(set(t["run"])):
        m = t["run"] == run
        meas = float(t[model.time_column][m].sum())
        out.append({"run": str(run), "kind": str(t["kind"][m][0]), "measured_s": meas,
                    "predicted_s": float(pred[m].sum()), "rel_error": float(pred[m].sum() / meas - 1.0),
                    "moved_tokens": float((t["offload_tokens"][m] + t["restore_tokens"][m]).sum())})
    return out


def show(model: EngineCost, label: str) -> None:
    units = {"forwards": "ms per forward pass", "idle": "ms per iteration without a forward pass",
             "q_exec": "us per executed query token", "kv_dense": "us per KV token (whole cache read)",
             "kv_draft": "us per KV token (sparse draft read)", "qkv_extra": "us per extra query token x KV token",
             "moved": "us per KV token offloaded or restored", "request_iters": "us per active request per iteration"}
    print(f"\n== fit '{label}' on {model.n_windows} windows, time column {model.time_column}")
    for f in FEATURES:
        scale = 1e3 if units[f].startswith("ms") else 1e6
        print(f"   {model.coef[f] * scale:12.4f}  {units[f]}")
    print(f"   held-out error: median {model.heldout_median_abs_rel_error:.2%}, "
          f"90th percentile {model.heldout_p90_abs_rel_error:.2%};  verify read factor {model.verify_read_factor:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t = read_tables(args.dirs)
    runs = sorted(set(t["run"]))
    asyncs = set(t["async_cpu"])
    if len(asyncs) != 1:
        raise SystemExit("runs with and without asynchronous CPU scheduling are mixed; fit them separately")
    time_column = "seconds_next" if asyncs.pop() == 1 else "seconds"
    other = "seconds" if time_column == "seconds_next" else "seconds_next"
    source = f"fit_engine_cost.py on {len(runs)} runs from {', '.join(str(d) for d in args.dirs)}"
    print(f"== {len(runs)} runs, {len(t['run'])} windows, gpu {args.gpu}")

    grid = t["kind"] == "grid"
    result: dict = {"gpu": args.gpu, "runs": runs}
    fits = {}
    if grid.sum():
        fits["grid"] = fit_engine_cost(subset(t, grid), time_column, args.gpu, source + " (grid runs)")
        alt = fit_engine_cost(subset(t, grid), other, args.gpu, source)
        result["grid_heldout_error_with_other_time_column"] = {other: alt.heldout_median_abs_rel_error}
        print(f"== held-out median error on grid runs: {fits['grid'].heldout_median_abs_rel_error:.2%} with "
              f"{time_column}, {alt.heldout_median_abs_rel_error:.2%} with {other}")
    if (~grid).sum():
        # Without grid runs this is a fit on replays alone: usable as a first look, but the
        # coefficients are less well separated than with the grid's range of batch sizes.
        fits["all"] = fit_engine_cost(t, time_column, args.gpu,
                                      source + (" (all runs)" if grid.sum() else " (replays only, no grid)"))
    for label, model in fits.items():
        show(model, label)
        d = {"coef": model.coef, "time_column": model.time_column, "n_windows": model.n_windows,
             "heldout_median_abs_rel_error": model.heldout_median_abs_rel_error,
             "heldout_p90_abs_rel_error": model.heldout_p90_abs_rel_error,
             "verify_read_factor": model.verify_read_factor, "source": model.source,
             "per_run": per_run(t, model)}
        result[label] = d
        print(f"   {'run':34s} {'measured s':>11s} {'predicted s':>12s} {'error':>8s}")
        for r in d["per_run"]:
            seen = "" if label == "all" or r["kind"] == "grid" else "  (not in this fit)"
            print(f"   {r['run']:34s} {r['measured_s']:11.1f} {r['predicted_s']:12.1f} {r['rel_error']:+8.1%}{seen}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
