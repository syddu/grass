"""Workload statistics on dense traces (plan Task 5) and the regime definitions shared by the
statistics, the predictors and the simulator.

Everything here works on a table with one row per response and the columns
``batch_id, prompt_id, sample_id, length, finish_reason`` where ``length`` is the number of tokens
generated under the 16,384 cap. Shorter caps are applied here, the same way as
``grass.schemas.TraceRow.truncated``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd

TRACE_CAP = 16384


@dataclass(frozen=True)
class Regime:
    name: str
    prompts: int          # prompts per rollout batch
    samples: int          # responses per prompt
    limit: int            # at most this many requests active at once
    cap: int              # token cap
    merge: int = 1        # how many trace batches make one rollout batch
    kv_budget: int = 0    # live KV tokens that fit (0 = does not bind); used by the simulator


# The regimes of the plan (section 3). KV budgets are the plan's round numbers, not measurements.
REGIMES = {
    "R1": Regime("R1", prompts=32, samples=8, limit=128, cap=8192, kv_budget=300_000),
    "R2": Regime("R2", prompts=64, samples=8, limit=256, cap=8192, merge=2, kv_budget=1_000_000),
    "R3": Regime("R3", prompts=8, samples=4, limit=32, cap=8192),
    "R1-16K": Regime("R1-16K", prompts=32, samples=8, limit=128, cap=16384, kv_budget=300_000),
}


def apply_cap(df: pd.DataFrame, cap: int) -> pd.DataFrame:
    """Lengths and cap hits under ``cap`` (<= 16,384). A response that stopped by itself at exactly
    ``cap`` tokens is not a cap hit, as in ``TraceRow.truncated``."""
    if not 0 < cap <= TRACE_CAP:
        raise ValueError("cap must be in (0, 16384]")
    out = df.copy()
    out["cap_hit"] = (df["length"] > cap) | ((df["length"] == cap) & (df["finish_reason"] == "length"))
    out["length"] = np.minimum(df["length"], cap)
    return out


def regime_batches(df: pd.DataFrame, regime: Regime) -> Iterator[tuple[int, pd.DataFrame]]:
    """Rollout batches of a regime, built from trace batches of 32 prompts x 8 responses.

    R3 takes the first 8 prompts and first 4 responses of each trace batch; R2 merges consecutive
    pairs of trace batches (0 with 1, 2 with 3, ...) and gives the second batch's prompts ids 32-63.
    The returned frames have ``group`` (the GRPO group within the rollout batch), capped ``length``
    and ``cap_hit``.
    """
    capped = apply_cap(df, regime.cap)
    ids = sorted(capped["batch_id"].unique())
    per_trace_batch = regime.prompts // regime.merge
    for j in range(len(ids) // regime.merge):
        parts = []
        for m in range(regime.merge):
            part = capped[capped["batch_id"] == ids[j * regime.merge + m]]
            part = part[(part["prompt_id"] < per_trace_batch) & (part["sample_id"] < regime.samples)].copy()
            part["group"] = part["prompt_id"] + m * per_trace_batch
            parts.append(part)
        batch = pd.concat(parts, ignore_index=True)
        expected = regime.prompts * regime.samples
        if len(batch) != expected:
            raise ValueError(f"{regime.name} batch {j}: {len(batch)} responses, expected {expected}")
        yield j, batch


def length_summary(df: pd.DataFrame, cap: int) -> dict:
    d = apply_cap(df, cap)
    x = d["length"].to_numpy()
    return {
        "cap": cap, "responses": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)),
        "p90": float(np.percentile(x, 90)), "p99": float(np.percentile(x, 99)),
        "cap_hit_rate": float(d["cap_hit"].mean()),
    }


def icc1(values: np.ndarray) -> float:
    """One-way random-effects intraclass correlation, ICC(1), for a balanced groups-by-samples array.

    ``(MSB - MSW) / (MSB + (k - 1) * MSW)`` from the one-way ANOVA. It is the share of the variance
    that lies between groups, and unlike the plain between-group share of the sum of squares it is
    not inflated by small groups. It can come out slightly negative when there is no group effect.
    """
    v = np.asarray(values, dtype=float)
    if v.ndim != 2 or v.shape[0] < 2 or v.shape[1] < 2:
        raise ValueError("need a groups x samples array with at least 2 of each")
    k = v.shape[1]
    msb = k * v.mean(axis=1).var(ddof=1)
    msw = v.var(axis=1, ddof=1).mean()
    if msb + (k - 1) * msw == 0:
        return float("nan")   # no variance at all (for example no cap hits)
    return float((msb - msw) / (msb + (k - 1) * msw))


def icc1_bootstrap(values: np.ndarray, seed: int, n_boot: int = 2000) -> dict:
    """ICC(1) with a percentile interval from resampling whole groups (prompts) with replacement."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boots = np.array([icc1(v[rng.integers(0, len(v), len(v))]) for _ in range(n_boot)])
    boots = boots[~np.isnan(boots)]
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if len(boots) else (float("nan"), float("nan")))
    return {"icc": icc1(v), "ci95": [float(lo), float(hi)], "groups": int(v.shape[0]),
            "samples_per_group": int(v.shape[1]), "bootstrap_resamples": n_boot, "seed": seed}


def group_matrix(df: pd.DataFrame, column: str) -> np.ndarray:
    """Balanced (prompt x sample) array of ``column``; raises if any group is incomplete."""
    wide = df.pivot_table(index=["batch_id", "prompt_id"], columns="sample_id", values=column, aggfunc="first")
    if wide.isna().any().any():
        raise ValueError("groups are not balanced: some (batch, prompt) is missing samples")
    return wide.to_numpy(dtype=float)


def within_group_structure(df: pd.DataFrame, cap: int, seed: int) -> dict:
    """How much of the length and of the cap hits is a property of the prompt.

    The ICC of log length is computed on lengths censored at the cap, so it understates the spread
    of the long responses; the 16,384 column is the less censored one.
    """
    d = apply_cap(df, cap)
    d["log_length"] = np.log(d["length"].clip(lower=1))
    d["hit"] = d["cap_hit"].astype(float)
    hits = group_matrix(d, "hit")
    return {
        "cap": cap,
        "log_length": icc1_bootstrap(group_matrix(d, "log_length"), seed),
        "cap_hit": icc1_bootstrap(hits, seed + 1),
        "prompts_with_any_cap_hit": float((hits.sum(axis=1) > 0).mean()),
        "prompts_with_all_cap_hits": float((hits.sum(axis=1) == hits.shape[1]).mean()),
    }


def makespan_bounds(lengths: np.ndarray, limit: int) -> dict:
    """Two lower bounds on the number of engine iterations of a batch under plain decoding, where
    every active request gains one token per iteration: the longest request (critical path) and the
    total work spread over ``limit`` slots (load). Prefill and memory are ignored, so both are
    optimistic; a schedule cannot beat the larger of the two."""
    x = np.asarray(lengths)
    critical = int(x.max())
    load = int(math.ceil(int(x.sum()) / limit))
    return {"critical_path": critical, "load": load, "lower_bound": max(critical, load),
            "load_over_critical": load / critical, "binding": "load" if load > critical else "critical_path"}


def bounds_table(df: pd.DataFrame, regime: Regime) -> list[dict]:
    return [{"regime": regime.name, "batch": j, **makespan_bounds(b["length"].to_numpy(), regime.limit)}
            for j, b in regime_batches(df, regime)]
