"""Cost model: fit and evaluate the per-iteration time of the engine (plan Task 7).

The linear form is ``T_iter = theta0 + theta1 * query_tokens + theta2 * kv_tokens_read`` with all
three coefficients non-negative (``grass.schemas.CostModel``). For plain decoding of ``B`` requests
at context length ``L`` one iteration has ``query_tokens = B`` and ``kv_tokens_read = B * L``.

Fitting choices, stated because they change the numbers:

* The fit minimises *relative* squared error (each point is weighted by ``1 / seconds``), because the
  acceptance criterion in the plan is the median absolute relative error on held-out points.
* The split into fit and held-out points is random with a fixed seed, over grid points, not over
  repeated measurements of one point: repeats of a grid point stay on the same side of the split.
* If the held-out median absolute relative error is above ``max_rel_error`` the linear form is
  replaced by a lookup table over (batch size, context length) built from *all* points. The table is
  only meaningful for the kind of iteration it was measured on (plain decoding for the provisional
  model). The held-out error stored with a lookup model is still the linear model's error, labelled
  as such in ``source``.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np

from grass.schemas import CostModel


@dataclass(frozen=True)
class TimingPoint:
    """One measured grid point: an iteration with these token counts took ``seconds``."""

    query_tokens: float
    kv_tokens_read: float
    seconds: float
    group: int = 0   # points with the same group are repeats of one grid point


def nnls_small(a: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact non-negative least squares for a handful of columns.

    Tries every subset of columns as the set allowed to be non-zero, solves ordinary least squares
    on it, and keeps the feasible solution with the smallest residual. With 3 columns that is 7
    solves, and unlike an iterative solver it cannot stop early at a non-optimal point.
    """
    n_cols = a.shape[1]
    if n_cols > 8:
        raise ValueError("nnls_small enumerates subsets and is meant for at most 8 columns")
    best, best_res = np.zeros(n_cols), float(np.sum(y**2))
    for r in range(1, n_cols + 1):
        for cols in itertools.combinations(range(n_cols), r):
            sol, *_ = np.linalg.lstsq(a[:, cols], y, rcond=None)
            if np.any(sol < 0):
                continue
            x = np.zeros(n_cols)
            x[list(cols)] = sol
            res = float(np.sum((a @ x - y) ** 2))
            if res < best_res - 1e-18:
                best, best_res = x, res
    return best


def _design(points: Sequence[TimingPoint]) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([[1.0, p.query_tokens, p.kv_tokens_read] for p in points], dtype=float)
    y = np.array([p.seconds for p in points], dtype=float)
    return a, y


def fit_thetas(points: Sequence[TimingPoint]) -> tuple[float, float, float]:
    """Non-negative fit minimising relative squared error."""
    if len(points) < 3:
        raise ValueError("need at least 3 timing points to fit 3 coefficients")
    a, y = _design(points)
    if np.any(y <= 0):
        raise ValueError("iteration times must be positive")
    w = 1.0 / y
    theta = nnls_small(a * w[:, None], np.ones_like(y))
    return float(theta[0]), float(theta[1]), float(theta[2])


def rel_errors(thetas: tuple[float, float, float], points: Sequence[TimingPoint]) -> np.ndarray:
    a, y = _design(points)
    return np.abs(a @ np.array(thetas) - y) / y


def split_points(points: Sequence[TimingPoint], seed: int, train_frac: float = 0.8
                 ) -> tuple[list[TimingPoint], list[TimingPoint]]:
    """Random split over grid points (``group``), so repeats never straddle the split."""
    groups = sorted({p.group for p in points})
    if len(groups) < 5:
        raise ValueError("need at least 5 grid points for an 80/20 split")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(groups))
    n_train = min(len(groups) - 1, max(3, int(round(train_frac * len(groups)))))
    train_groups = {groups[i] for i in perm[:n_train]}
    train = [p for p in points if p.group in train_groups]
    held = [p for p in points if p.group not in train_groups]
    return train, held


def build_lookup(points: Sequence[TimingPoint]) -> dict:
    """Table of median seconds per (batch size, context length) cell, for plain decoding."""
    cells: dict[tuple[float, float], list[float]] = {}
    for p in points:
        if p.query_tokens <= 0:
            raise ValueError("lookup needs query_tokens > 0")
        cells.setdefault((float(p.query_tokens), float(p.kv_tokens_read / p.query_tokens)), []).append(p.seconds)
    return {
        "kind": "plain-decoding, nearest batch size then linear in context length",
        "batch": [k[0] for k in sorted(cells)],
        "context": [k[1] for k in sorted(cells)],
        "seconds": [float(np.median(cells[k])) for k in sorted(cells)],
    }


def lookup_iter_time(lookup: dict, query_tokens: float, kv_tokens_read: float) -> float:
    """Nearest measured batch size (in log space), then linear interpolation in context length.

    Outside the measured context range the nearest measured value is returned (no extrapolation).
    """
    batch = np.array(lookup["batch"], dtype=float)
    ctx = np.array(lookup["context"], dtype=float)
    sec = np.array(lookup["seconds"], dtype=float)
    if query_tokens <= 0:
        raise ValueError("query_tokens must be > 0")
    sizes = np.unique(batch)
    b = sizes[np.argmin(np.abs(np.log(sizes) - np.log(query_tokens)))]
    m = batch == b
    order = np.argsort(ctx[m])
    return float(np.interp(kv_tokens_read / query_tokens, ctx[m][order], sec[m][order]))


def iter_time(model: CostModel, query_tokens: float, kv_tokens_read: float) -> float:
    """Evaluate a cost model of either kind."""
    if model.lookup is not None:
        return lookup_iter_time(model.lookup, query_tokens, kv_tokens_read)
    return model.iter_time(query_tokens, kv_tokens_read)


def fit_cost_model(points: Sequence[TimingPoint], *, gpu: str, model: str, source: str,
                   provisional: bool, seed: int = 20261124, max_rel_error: float = 0.10) -> CostModel:
    """Fit on 80% of the grid points, report the error on the rest, fall back to a lookup table."""
    train, held = split_points(points, seed)
    thetas = fit_thetas(train)
    err = float(np.median(rel_errors(thetas, held)))
    lookup: Optional[dict] = None
    if err > max_rel_error:
        lookup = build_lookup(points)
        source = (f"{source}; linear form rejected (held-out median abs rel error {err:.3f} > "
                  f"{max_rel_error}), lookup table built from all points")
    return CostModel(theta0=thetas[0], theta1=thetas[1], theta2=thetas[2], provisional=provisional,
                     gpu=gpu, model=model, source=source, heldout_median_abs_rel_error=err, lookup=lookup)


# Per-iteration times from streamed token timestamps ------------------------------------------------

def iteration_times(events: Sequence[Sequence[tuple[float, int]]], prompt_tokens: int, bin_tokens: int = 256
                    ) -> list[dict]:
    """Per-iteration time by context-length bin, from streamed outputs of one synchronized batch.

    ``events[r]`` is, for request ``r``, the list of ``(wall_clock_seconds, cumulative_generated_tokens)``
    in arrival order. Only the window in which *every* request is decoding is used: from the latest
    first-token time to the earliest last-token time. Within it, for each request and each bin
    ``[c, c + bin_tokens)`` of generated tokens that the request crosses completely, the time per
    token is ``(t(c + bin) - t(c)) / (tokens between those two events)``; because every running
    request gets one token per engine iteration, that is the time per iteration. The value reported
    per bin is the median over requests.
    """
    if not events or any(len(e) < 2 for e in events):
        raise ValueError("every request needs at least two events")
    t_start = max(e[0][0] for e in events)
    t_end = min(e[-1][0] for e in events)
    per_bin: dict[int, list[float]] = {}
    for ev in events:
        t = np.array([x[0] for x in ev], dtype=float)
        c = np.array([x[1] for x in ev], dtype=float)
        if np.any(np.diff(c) <= 0) or np.any(np.diff(t) < 0):
            raise ValueError("events must have increasing token counts and non-decreasing times")
        keep = (t >= t_start) & (t <= t_end)
        t, c = t[keep], c[keep]
        if len(t) < 2:
            continue
        first_bin = int(np.ceil(c[0] / bin_tokens))
        last_bin = int(np.floor(c[-1] / bin_tokens))
        for b in range(first_bin, last_bin):
            lo = int(np.searchsorted(c, b * bin_tokens, side="left"))
            hi = int(np.searchsorted(c, (b + 1) * bin_tokens, side="left"))
            if hi >= len(c) or c[hi] <= c[lo]:
                continue
            per_bin.setdefault(b, []).append((t[hi] - t[lo]) / (c[hi] - c[lo]))
    rows = []
    for b in sorted(per_bin):
        vals = per_bin[b]
        rows.append({
            "context_lo": prompt_tokens + b * bin_tokens,
            "context_hi": prompt_tokens + (b + 1) * bin_tokens,
            "seconds_per_iteration": float(np.median(vals)),
            "requests": len(vals),
            "spread_iqr": float(np.percentile(vals, 75) - np.percentile(vals, 25)),
        })
    return rows


def points_from_rows(rows: Iterable[dict]) -> list[TimingPoint]:
    """Timing rows (as written by time_dense.py) to fit points; repeats of a cell share a group."""
    groups: dict[tuple[int, int], int] = {}
    pts = []
    for r in rows:
        key = (int(r["batch"]), int(r["context_lo"]))
        g = groups.setdefault(key, len(groups))
        mid = 0.5 * (r["context_lo"] + r["context_hi"])
        pts.append(TimingPoint(query_tokens=r["batch"], kv_tokens_read=r["batch"] * mid,
                               seconds=r["seconds_per_iteration"], group=g))
    return pts
