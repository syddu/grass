#!/usr/bin/env python
"""Task 8: headroom table for gate G0. Every arm of the plan in the simulator, on profiling batches.

    python headroom.py --lengths results/lengths --cost results/cost_model_provisional_l40s.json \
        --regimes R1 R3 --out results/headroom.json

For each regime, cost scenario and profiling batch this runs arms A0 to A14, a lower bound and three
diagnostic arms, and writes one row per run plus a summary per regime and scenario. Only profiling
batches are accepted: no evaluation trace may be looked at before the hypotheses are frozen.

Definitions that change the numbers:

* **Cost scenarios.** With ``--engine-fit`` (the output of ``fit_engine_cost.py``) there is one
  scenario, ``measured``. Without it the provisional plain-decoding model is used and two unknowns
  are bracketed, as in ``predict_replay.py``: ``shared`` or ``per_token`` (a verify step of k + 1
  tokens costs one pass over the request's cache, or k + 1 passes) and, with ``+transfer``, 11.5
  microseconds per KV token moved between GPU and host (a guess) instead of nothing.
* **Concurrency.** R1 and R1-16K run S3R's AIMD controller with its range and step halved (80 to
  128, step 2.5), R2 with S3R's constants (160 to 256, step 5), both as in the authors' reference
  code: the limit starts at its upper end and backs off only when utilisation is high and more
  than 3 requests are paused. In R3 nothing binds and the limit is fixed at 32.
* **Tuned draft length (A2, A14).** The fixed draft length from {2, 4, 6, 8, 10} with the lowest
  mean completion time over the batches of that regime and scenario, group order. It is tuned on
  the same batches it is reported on.
* **Length predictors (A6, A7, A11, A12).** Fitted on the other profiling batches of the regime
  (leave one batch out). With a single batch they are fitted on the batch itself, and the output
  says so (``predictor_fit: in_sample``).
* **Lower bound.** For a fixed draft length k, the query and KV work is the same whatever the
  schedule (the simulator uses common random numbers), so a schedule can only change the number of
  iterations. ``variable`` is the completion time of an unconstrained run minus its iterations times
  the fixed cost per iteration. The iteration count is bounded below by the longest request, by
  total request-iterations over the slot limit, and by the KV area (the sum over requests of
  iterations per token times ``prompt x length + length^2 / 2``) over the KV budget. The bound is
  ``fixed cost x that count + variable``; transfers are counted as free. ``lower_bound_k6`` is the
  bound for schedules at draft length 6, ``lower_bound`` the smallest over the fixed draft lengths
  and plain decoding. It is not a bound for policies that mix draft lengths.
* **Diagnostic arms.** ``A11c`` is A11 with true lengths (clairvoyant scheduler next to the
  throughput controller), so A13 against A11c is what the shadow prices add at best. ``A12b`` and
  ``A13b`` are A12 and A13 with one draft length for the whole batch.
* **Waiting-order arms (not in the plan's list; candidates for gate G0).** The engine and S3R
  restore every paused request before they admit a new one, so the second half of a batch is
  admitted late and in bursts, and the run ends with a few late starters and a mostly empty pool.
  ``F1`` is A1 with queued requests admitted before paused ones are restored (paused requests come
  back in the order they were paused); it uses no predictor. ``F2`` keeps one order for everything
  that waits, queued or paused: longest predicted remaining work first, after stratified admission
  of 4 siblings per group, with the smallest-KV pause; its predictor is the censored model without
  sibling features. ``F2a`` uses the group-aware model, ``F2s`` Seer's estimate, ``F2c`` the true
  lengths. A trailing ``d`` adds the throughput draft controller of A10 (``F1d``, ``F2d``, ``F2cd``).
* **Reduction.** ``1 - T_arm / T_A1`` per batch, then the mean over batches (as in H1).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
from grass import policies as P  # noqa: E402
from grass.engine_cost import IterCost  # noqa: E402
from grass.predictors import CensoredPredictor, fit_length_model  # noqa: E402
from grass.schemas import CostModel  # noqa: E402
from grass.sim import AIMD, AcceptanceModel, SimConfig, simulate  # noqa: E402
from grass.workload import REGIMES, regime_batches  # noqa: E402

TRANSFER_GUESS = 11.5e-6
PROVISIONAL_SCENARIOS = {"shared": (0.0, 0.0), "per_token": (1.0, 0.0),
                         "shared+transfer": (0.0, TRANSFER_GUESS), "per_token+transfer": (1.0, TRANSFER_GUESS)}
# The baseline's controller as in the authors' reference code: the limit starts at its upper end and
# backs off only when utilisation is high and more than o_th requests are paused.
AIMD_BY_REGIME = {"R1": AIMD(80, 128, 2.5, c0=128, backoff="and"), "R1-16K": AIMD(80, 128, 2.5, c0=128, backoff="and"),
                  "R2": AIMD(160, 256, 5.0, c0=256, backoff="and"), "R3": None}
FIXED_K = (2, 4, 6, 8, 10)
ARMS = ("A0", "A1", "A3", "A4", "A5", "A6", "A7", "A8", "A9", "A10", "A11", "A11c", "A12", "A12b", "A13", "A13b",
        "F1", "F1d", "F2", "F2a", "F2s", "F2c", "F2d", "F2cd")
NEEDS_TUNED = ("A14",)

_STATE: dict = {}


def load_lengths(directory: Path) -> pd.DataFrame:
    files = sorted(Path(directory).glob("profiling-batch*.csv"))
    if not files:
        raise SystemExit(f"no profiling-batch*.csv in {directory}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if set(df["split"]) != {"profiling"}:
        raise SystemExit("only profiling batches may be used before the hypotheses are frozen")
    if df.duplicated(["batch_id", "prompt_id", "sample_id"]).any():
        raise SystemExit("duplicate responses in the length tables")
    return df


def scenarios(cost: CostModel, engine_fit: Path | None, names: list[str] | None) -> dict[str, IterCost]:
    if engine_fit is not None:
        return {"measured": IterCost.from_fit_json(engine_fit)}
    chosen = names or list(PROVISIONAL_SCENARIOS)
    return {n: IterCost.from_cost_model(cost, *PROVISIONAL_SCENARIOS[n]) for n in chosen}


def batch_arrays(batch: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prompt tokens, lengths and groups in the trainer's submission order."""
    b = batch.sort_values(["group", "sample_id"])
    return b["prompt_tokens"].to_numpy(), b["length"].to_numpy(), b["group"].to_numpy()


def sim_config(regime_name: str, engine: IterCost, cost: CostModel, acceptance: AcceptanceModel) -> SimConfig:
    r = REGIMES[regime_name]
    return SimConfig(limit=r.limit, kv_budget=r.kv_budget, cost=cost, acceptance=acceptance, token_cap=r.cap,
                     aimd=AIMD_BY_REGIME[regime_name], engine=engine)


def lower_bound(prompts: np.ndarray, lengths: np.ndarray, groups: np.ndarray, k: int, cfg: SimConfig) -> dict:
    """Lower bound on completion time over schedules at fixed draft length ``k`` (module docstring)."""
    free = SimConfig(limit=len(lengths), kv_budget=0, cost=cfg.cost, acceptance=cfg.acceptance,
                     token_cap=cfg.token_cap, engine=cfg.engine, seed=cfg.seed)
    r = simulate(prompts, lengths, groups, P.ComposedPolicy("free", P.admit_group_order, P.pause_smallest_kv,
                                                            P.make_fixed_k(k)), free)
    fixed = cfg.engine.coef["forwards"]
    variable = r.makespan_s - fixed * r.iterations
    n = (r.finish_iteration - r.admit_iteration + 1).astype(float)
    area = (n / lengths) * (prompts * lengths + lengths.astype(float) ** 2 / 2.0)
    bounds = {"critical": float(n.max()), "slots": float(n.sum() / cfg.limit),
              "memory": float(area.sum() / cfg.kv_budget) if cfg.kv_budget else 0.0}
    binding = max(bounds, key=bounds.get)
    return {"k": k, "seconds": fixed * bounds[binding] + variable, "iterations": bounds[binding],
            "binding": binding, "variable_seconds": variable, **{f"n_{b}": v for b, v in bounds.items()}}


@lru_cache(maxsize=None)
def _predictor_model(regime_name: str, batch: int):
    """Length model for one batch of a regime: fitted on the other batches, or in sample if alone."""
    regime = REGIMES[regime_name]
    mats = {j: b.sort_values(["group", "sample_id"])["length"].to_numpy().reshape(regime.prompts, regime.samples)
            for j, b in regime_batches(_STATE["df"], regime)}
    others = [m for j, m in mats.items() if j != batch]
    if others:
        return fit_length_model(np.concatenate(others), regime.cap, f"{regime_name}, all batches but {batch}"), "held_out"
    return fit_length_model(mats[batch], regime.cap, f"{regime_name}, batch {batch} itself"), "in_sample"


def build_policy(arm: str, regime_name: str, batch: int, lengths: np.ndarray, engine: IterCost,
                 acceptance: AcceptanceModel, tuned_k: int | None, fixed_k: int | None):
    n = len(lengths)
    if fixed_k is not None:
        return P.ComposedPolicy(f"k{fixed_k}", P.admit_group_order, P.pause_smallest_kv, P.make_fixed_k(fixed_k)), None
    kw: dict = dict(tuned_k=tuned_k, true_lengths=lengths, engine_cost=engine, survival=acceptance.survival)
    fit = None
    if arm.startswith("F"):
        from grass.draft_control import DraftController
        draft = DraftController(engine, acceptance.survival) if arm.endswith("d") else P.make_fixed_k(6)
        kind = arm.rstrip("d")
        if kind == "F1":
            return P.ComposedPolicy(arm, P.admit_group_order, P.pause_smallest_kv, draft, P.restore_first_paused,
                                    P.admit_first_always), None
        if kind == "F2c":
            pred, strat = P.Clairvoyant(lengths), 0
        elif kind == "F2s":
            pred, strat = P.SeerMax(), 4
        else:
            model, fit = _predictor_model(regime_name, batch)
            pred, strat = CensoredPredictor(model, group_aware=(kind == "F2a")), 4
        rem = P.remaining_tokens(pred)
        return P.ComposedPolicy(arm, P.make_admit_stratified(strat, pred), P.pause_smallest_kv, draft,
                                P.make_restore_longest(rem), P.make_admit_first_longest(rem)), fit
    base = arm.rstrip("bc")
    if arm == "A11c":
        kw["predictor"] = P.Clairvoyant(lengths)
    elif base in ("A6", "A7", "A11", "A12"):
        model, fit = _predictor_model(regime_name, batch)
        kw["predictor"] = CensoredPredictor(model, group_aware=(base != "A6"))
    if arm.endswith("b"):
        kw["per_batch"] = True
    return P.make_policy(base, n, **kw), fit


def run_one(task: tuple) -> dict:
    """One simulation. ``task`` is (regime, scenario, batch, arm, tuned_k, fixed_k, bound_k)."""
    regime_name, scenario, batch, arm, tuned_k, fixed_k, bound_k = task
    engine = _STATE["scenarios"][scenario]
    cfg = sim_config(regime_name, engine, _STATE["cost"], _STATE["acceptance"])
    frame = dict(regime_batches(_STATE["df"], REGIMES[regime_name]))[batch]
    prompts, lengths, groups = batch_arrays(frame)
    row = {"regime": regime_name, "scenario": scenario, "batch": batch, "arm": arm}
    t0 = time.time()
    if bound_k is not None:
        row.update(lower_bound(prompts, lengths, groups, bound_k, cfg))
        return row
    policy, fit = build_policy(arm, regime_name, batch, lengths, engine, _STATE["acceptance"], tuned_k, fixed_k)
    r = simulate(prompts, lengths, groups, policy, cfg)
    spec_tokens = int(r.accepted.sum() + r.cycles.sum())
    row.update({"seconds": r.makespan_s, "iterations": r.iterations, "kv_tokens_moved": r.kv_tokens_moved,
                "offloads": r.offloads, "peak_host_tokens": r.peak_host_used,
                "mean_draft_length": float(r.drafted.sum() / r.cycles.sum()) if r.cycles.sum() else 0.0,
                "plain_token_share": max(0.0, 1.0 - spec_tokens / r.tokens), "tokens": r.tokens,
                "sim_wall_s": round(time.time() - t0, 1)})
    if fit:
        row["predictor_fit"] = fit
    if fixed_k is not None:
        row["fixed_k"] = fixed_k
    if tuned_k is not None and arm in ("A2", "A14"):
        row["tuned_k"] = tuned_k
    return row


def _init(df, cost, scen, acceptance) -> None:
    _STATE.update(df=df, cost=cost, scenarios=scen, acceptance=acceptance)
    _predictor_model.cache_clear()


def summarise(rows: list[dict]) -> list[dict]:
    """One entry per regime and scenario: per-arm means and the numbers the G0 rules ask for."""
    out = []
    df = pd.DataFrame(rows)
    for (regime, scenario), g in df.groupby(["regime", "scenario"], sort=False):
        t = g[g["arm"] != "bound"].pivot(index="batch", columns="arm", values="seconds")
        lb_all = g[g["arm"] == "bound"].pivot(index="batch", columns="k", values="seconds")
        entry: dict = {"regime": regime, "scenario": scenario, "batches": int(len(t)), "arms": {}}
        for arm in t.columns:
            red = 1.0 - t[arm] / t["A1"]
            entry["arms"][arm] = {"mean_seconds": float(t[arm].mean()), "mean_reduction_vs_A1": float(red.mean()),
                                  "min_reduction": float(red.min()), "max_reduction": float(red.max())}
        if "tuned_k" in g:
            tk = g["tuned_k"].dropna()
            entry["tuned_k"] = int(tk.iloc[0]) if len(tk) else None
        fits = g["predictor_fit"].dropna().unique() if "predictor_fit" in g else []
        entry["predictor_fit"] = str(fits[0]) if len(fits) else None
        if len(lb_all.columns):
            lb, lb6 = lb_all.min(axis=1), lb_all[6]
            entry["lower_bound_mean_seconds"] = float(lb.mean())
            entry["lower_bound_k6_mean_seconds"] = float(lb6.mean())
            entry["A1_excess_over_lower_bound"] = float((t["A1"] / lb - 1.0).mean())
            entry["A1_excess_over_lower_bound_k6"] = float((t["A1"] / lb6 - 1.0).mean())
            gap = t["A1"] - lb
            if "A13" in t:
                entry["share_of_excess_closed_by_A13"] = float(((t["A1"] - t["A13"]) / gap).mean())
            entry["premise_P0"] = bool(entry["A1_excess_over_lower_bound"] >= 0.10
                                       and entry.get("share_of_excess_closed_by_A13", 0.0) >= 0.5)

        def versus(a: str, b: str):
            return float((1.0 - t[a] / t[b]).mean()) if a in t and b in t else None
        entry["g0"] = {"clairvoyant_scheduling_A8_vs_A1": versus("A8", "A1"),
                       "seer_A5_vs_clairvoyant_A8": versus("A5", "A8"),
                       "group_aware_A7_vs_group_blind_A6": versus("A7", "A6"),
                       "clairvoyant_draft_control_A13_vs_A8": versus("A13", "A8"),
                       "per_rollout_A10_vs_per_batch_A9": versus("A10", "A9"),
                       "per_rollout_A13_vs_per_batch_A13b": versus("A13", "A13b"),
                       "shadow_prices_A13_vs_A11c": versus("A13", "A11c"),
                       "grass_j_A12_vs_A1": versus("A12", "A1"),
                       "grass_j_A12_vs_strong_baseline_A14": versus("A12", "A14"),
                       "grass_j_A12_vs_independent_A11": versus("A12", "A11"),
                       "admit_before_restore_F1_vs_A1": versus("F1", "A1"),
                       "one_waiting_order_F2_vs_A1": versus("F2", "A1"),
                       "group_aware_F2a_vs_group_blind_F2": versus("F2a", "F2"),
                       "clairvoyant_waiting_order_F2c_vs_A1": versus("F2c", "A1"),
                       "waiting_order_with_draft_control_F2d_vs_A1": versus("F2d", "A1"),
                       "clairvoyant_waiting_order_with_draft_control_F2cd_vs_A1": versus("F2cd", "A1")}
        out.append(entry)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lengths", type=Path, required=True, help="directory with profiling-batch*.csv")
    ap.add_argument("--cost", type=Path, required=True, help="provisional cost model (JSON)")
    ap.add_argument("--engine-fit", type=Path, help="output of fit_engine_cost.py; replaces the provisional scenarios")
    ap.add_argument("--regimes", nargs="+", default=["R1"], choices=sorted(REGIMES))
    ap.add_argument("--scenarios", nargs="+", choices=sorted(PROVISIONAL_SCENARIOS))
    ap.add_argument("--arms", nargs="+", default=list(ARMS) + ["A2", "A14"])
    ap.add_argument("--max-batches", type=int, default=0, help="use only the first N batches of each regime")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    df = load_lengths(args.lengths)
    cost = CostModel.from_json(args.cost)
    scen = scenarios(cost, args.engine_fit, args.scenarios)
    acceptance = AcceptanceModel.s3r_qwen3_1p7b()
    batches = {r: [j for j, _ in regime_batches(df, REGIMES[r])] for r in args.regimes}
    if args.max_batches:
        batches = {r: js[: args.max_batches] for r, js in batches.items()}
    cells = [(r, s, j) for r in args.regimes for s in scen for j in batches[r]]
    print(f"{len(df)} responses, trace batches {sorted(df['batch_id'].unique())}; regimes {batches}; "
          f"scenarios {list(scen)}", flush=True)

    rows: list[dict] = []
    with Pool(args.workers, initializer=_init, initargs=(df, cost, scen, acceptance)) as pool:
        def run(tasks: list[tuple], label: str) -> list[dict]:
            t0, got = time.time(), []
            for i, row in enumerate(pool.imap_unordered(run_one, tasks), 1):
                got.append(row)
                if i % 20 == 0 or i == len(tasks):
                    print(f"  {label}: {i}/{len(tasks)} after {time.time() - t0:.0f} s", flush=True)
            return got

        # 1. fixed draft lengths in group order (6 is A1) and the lower bounds
        first = [(r, s, j, "A1" if k == 6 else f"k{k}", None, k, None) for r, s, j in cells for k in FIXED_K]
        first += [(r, s, j, "bound", None, None, k) for r, s, j in cells for k in (0,) + FIXED_K]
        got = run(first, "fixed draft lengths and bounds")
        rows += [g for g in got if g["arm"] in ("A1", "bound")]
        sweep = pd.DataFrame([g for g in got if g["arm"] != "bound"])
        tuned: dict = {}
        for (r, s), g in sweep.groupby(["regime", "scenario"]):
            means = g.groupby("fixed_k")["seconds"].mean()
            tuned[(r, s)] = int(means.idxmin())
            for _, x in g[g["fixed_k"] == tuned[(r, s)]].iterrows():      # A2 is that run, not a new one
                rows.append({**{k: v for k, v in x.items() if not pd.isna(v)}, "arm": "A2", "tuned_k": tuned[(r, s)]})
            rows += [{**{k: v for k, v in x.items() if not pd.isna(v)}} for _, x in g[g["fixed_k"] != 6].iterrows()]
        print(f"tuned draft lengths: { {f'{r}/{s}': k for (r, s), k in tuned.items()} }", flush=True)

        # 2. every other arm
        second = [(r, s, j, arm, tuned[(r, s)], None, None) for r, s, j in cells for arm in args.arms
                  if arm not in ("A1", "A2")]
        rows += run(second, "arms")

    rows = [{k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()} for row in rows]
    rows.sort(key=lambda x: (x["regime"], x["scenario"], x["batch"], x["arm"], x.get("k") or 0))
    summary = summarise([r for r in rows if not r["arm"].startswith("k")])
    out = {"lengths": str(args.lengths), "trace_batches": sorted(int(b) for b in df["batch_id"].unique()),
           "cost_model": cost.source, "engine_fit": str(args.engine_fit) if args.engine_fit else None,
           "acceptance": acceptance.source, "scenarios": {n: c.coef for n, c in scen.items()},
           "summary": summary, "runs": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    for e in summary:
        print(f"\n== {e['regime']} / {e['scenario']}: {e['batches']} batches, tuned k {e.get('tuned_k')}, "
              f"predictor {e['predictor_fit']}")
        if "lower_bound_mean_seconds" in e:
            print(f"   lower bound {e['lower_bound_mean_seconds']:.1f} s; A1 exceeds it by "
                  f"{e['A1_excess_over_lower_bound']:.1%} (at draft length 6: {e['A1_excess_over_lower_bound_k6']:.1%}); "
                  f"A13 closes {e.get('share_of_excess_closed_by_A13', float('nan')):.0%}; premise P0 {e['premise_P0']}")
        for arm, a in sorted(e["arms"].items(), key=lambda kv: (len(kv[0]), kv[0])):
            print(f"   {arm:5s} {a['mean_seconds']:8.1f} s  {a['mean_reduction_vs_A1']:+7.2%} vs A1 "
                  f"(batches {a['min_reduction']:+.2%} to {a['max_reduction']:+.2%})")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
