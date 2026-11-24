"""Reduce the engine's per-iteration log to a small table (plan Task 7, measured cost model).

The engine fork writes one row per scheduler iteration when ``GRASS_ITER_LOG`` is set
(``serve/scheduler/iter_log.py`` in the fork; its docstring defines every column). Those logs are
large and stay in scratch. This module turns one log into a table of *windows* of consecutive
iterations, small enough to commit, from which the cost model is fitted off-cluster.

Only numpy and the standard library are imported, because this also runs inside the engine's
conda environment, which has neither pandas nor the rest of this package's dependencies.

Definitions that change the numbers:

* **Which seconds belong to which iteration.** With ``--async_cpu`` the engine issues the forward
  pass of iteration ``j`` without waiting and waits for it at the start of the forward section of
  iteration ``j + 1``. Each window therefore carries two sums: ``seconds`` (the wall time of its
  own loop iterations) and ``seconds_next`` (the wall time of the loop iterations one later). The
  fit uses ``seconds_next`` for asynchronous runs and ``seconds`` otherwise; both are stored so
  that the choice can be checked against the data.
* **Query tokens as executed.** The engine replays CUDA graphs captured for fixed sizes and pads
  the query tokens of an iteration up to the next captured size when that is less than twice the
  actual number; otherwise it runs without a graph at the actual size. ``q_exec`` is the size
  that ran: taken from the engine's own counters for every iteration but the last of a run, and
  from the same rule for the last one. ``q_eager`` counts the tokens that ran without a graph.
* **KV tokens moved.** The change in the number of free host pages between two iterations is the
  number of KV tokens offloaded (pages taken) or restored (pages returned) during the admission
  step of the later iteration.
* The last iteration of a run is dropped: it has no following iteration to take ``seconds_next``
  from. A run with fewer than two iterations gives no windows.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np

STATES = ("normal", "draft", "verify", "stall")
MAX_PADDED_RATIO = 1.0   # serve/run.py passes max_padded_ratio=1 to eager_cuda_graph_mode

SUM_COLUMNS = (["seconds", "seconds_next", "s_admit", "s_prepare", "s_forward", "s_update", "s_tail", "forwards"]
               + [f"{kind}_{s}" for kind in ("n", "q", "kv", "qkv") for s in STATES]
               + ["q_total", "q_exec", "q_eager", "offload_tokens", "restore_tokens"])
STATE_COLUMNS = ["active_mean", "kv_full_mean", "offloaded_mean", "gpu_free_min", "pending_last",
                 "completed_last", "spec_proposed_last", "spec_accepted_last", "t_end_last"]
WINDOW_COLUMNS = ["window", "iter_lo", "iter_hi", "iterations"] + SUM_COLUMNS + STATE_COLUMNS


def load(path: str | Path) -> tuple[dict[str, np.ndarray], dict]:
    """Columns of one iteration log, by name, and the run's metadata."""
    with np.load(path, allow_pickle=False) as z:
        rows = np.asarray(z["rows"], dtype=float)
        names = [str(c) for c in z["columns"]]
        meta = json.loads(str(z["meta"]))
    if rows.ndim != 2 or rows.shape[1] != len(names):
        raise ValueError(f"{path}: {rows.shape} rows do not match {len(names)} column names")
    return {name: rows[:, i] for i, name in enumerate(names)}, meta


def padded_size(q: np.ndarray, captured: Sequence[int], max_padded_ratio: float = MAX_PADDED_RATIO) -> np.ndarray:
    """Query tokens as executed under the engine's graph rule; 0 where there is no forward pass.

    Mirrors ``CUDAGraphModelWrapper.forward``: the smallest captured size ``c >= q`` is used when
    ``(c - q) / q < max_padded_ratio``; otherwise the pass runs at size ``q`` without a graph.
    """
    q = np.asarray(q, dtype=float)
    cap = np.sort(np.asarray(captured, dtype=float))
    out = q.copy()
    if len(cap) == 0:
        return out
    idx = np.searchsorted(cap, q, side="left")
    ok = (idx < len(cap)) & (q > 0)
    c = cap[np.minimum(idx, len(cap) - 1)]
    use = ok & ((c - q) < max_padded_ratio * np.maximum(q, 1.0))
    out[use] = c[use]
    return out


def per_iteration(cols: dict[str, np.ndarray], meta: dict) -> dict[str, np.ndarray]:
    """Derived quantities for iterations ``0 .. n-2`` (the last iteration is dropped, see module doc)."""
    n = len(cols["t_end"])
    if n < 2:
        raise ValueError("an iteration log needs at least 2 iterations")
    t_end = cols["t_end"]
    out: dict[str, np.ndarray] = {}
    out["seconds"] = np.diff(np.concatenate([[cols["t_start"][0]], t_end]))[: n - 1]
    out["seconds_next"] = np.diff(t_end)                     # loop j + 1, attributed to iteration j
    for name, a, b in (("s_admit", "t_start", "t_admit"), ("s_prepare", "t_admit", "t_prepare"),
                       ("s_forward", "t_prepare", "t_forward"), ("s_update", "t_forward", "t_update"),
                       ("s_tail", "t_update", "t_end")):
        out[name] = (cols[b] - cols[a])[: n - 1]
    out["forwards"] = cols["forward"][: n - 1]
    for kind in ("n", "q", "kv", "qkv"):
        for s in STATES:
            out[f"{kind}_{s}"] = cols[f"{kind}_{s}"][: n - 1]
    q_total = sum(cols[f"q_{s}"] for s in STATES)
    # The counters in row j were read before the forward pass of iteration j, so the pass of
    # iteration j is the difference between rows j + 1 and j.
    captured = np.diff(cols["graph_captured"])
    padded = np.diff(cols["graph_padded"])
    counted = np.diff(cols["graph_total"])
    if not np.allclose(counted, q_total[: n - 1]):
        bad = int(np.argmax(~np.isclose(counted, q_total[: n - 1])))
        raise ValueError(f"query tokens in the log and in the engine's graph counter disagree at iteration {bad}: "
                         f"{q_total[bad]} against {counted[bad]}")
    out["q_total"] = q_total[: n - 1]
    out["q_exec"] = q_total[: n - 1] + padded
    out["q_eager"] = q_total[: n - 1] - captured
    d_cpu = np.diff(np.concatenate([[cols["cpu_free_pages"][0]], cols["cpu_free_pages"]]))[: n - 1]
    page = float(meta.get("page_size", 1))
    out["offload_tokens"] = np.maximum(-d_cpu, 0.0) * page
    out["restore_tokens"] = np.maximum(d_cpu, 0.0) * page
    return out


def padding_check(cols: dict[str, np.ndarray], meta: dict) -> dict:
    """Compare the graph rule as written here with what the engine's counters say it did."""
    n = len(cols["t_end"])
    q_total = sum(cols[f"q_{s}"] for s in STATES)[: n - 1]
    by_rule = padded_size(q_total, meta.get("captured_bsz", []))
    by_counter = q_total + np.diff(cols["graph_padded"])
    eager = q_total - np.diff(cols["graph_captured"])
    by_counter = np.where(eager > 0, q_total, by_counter)
    return {"iterations_compared": int(n - 1), "iterations_differing": int(np.sum(~np.isclose(by_rule, by_counter))),
            "executed_tokens_by_rule": float(by_rule.sum()), "executed_tokens_by_counter": float(by_counter.sum())}


def windows(cols: dict[str, np.ndarray], meta: dict, size: int = 64) -> np.ndarray:
    """Table with one row per window of ``size`` consecutive iterations; columns ``WINDOW_COLUMNS``.

    The last window of a run may be shorter; its ``iterations`` column says how long it is.
    """
    if size < 1:
        raise ValueError("window size must be at least 1")
    it = per_iteration(cols, meta)
    m = len(it["seconds"])
    starts = np.arange(0, m, size)
    table = np.zeros((len(starts), len(WINDOW_COLUMNS)))
    col = {name: i for i, name in enumerate(WINDOW_COLUMNS)}
    for w, lo in enumerate(starts):
        hi = min(lo + size, m)
        table[w, col["window"]] = w
        table[w, col["iter_lo"]] = lo
        table[w, col["iter_hi"]] = hi
        table[w, col["iterations"]] = hi - lo
        for name in SUM_COLUMNS:
            table[w, col[name]] = it[name][lo:hi].sum()
        table[w, col["active_mean"]] = cols["n_active"][lo:hi].mean()
        table[w, col["kv_full_mean"]] = cols["kv_full_active"][lo:hi].mean()
        table[w, col["offloaded_mean"]] = cols["n_offloaded"][lo:hi].mean()
        table[w, col["gpu_free_min"]] = cols["gpu_free_pages"][lo:hi].min()
        table[w, col["pending_last"]] = cols["n_pending"][hi - 1]
        table[w, col["completed_last"]] = cols["n_completed"][hi - 1]
        table[w, col["spec_proposed_last"]] = cols["spec_proposed"][hi - 1]
        table[w, col["spec_accepted_last"]] = cols["spec_accepted"][hi - 1]
        table[w, col["t_end_last"]] = cols["t_end"][hi - 1]
    return table


def write_csv(path: str | Path, table: np.ndarray, extra: dict | None = None) -> None:
    """Write a window table. ``extra`` adds constant columns (run name, batch size, ...) in front."""
    extra = extra or {}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(extra) + WINDOW_COLUMNS)
        for row in table:
            w.writerow(list(extra.values()) + [_fmt(v) for v in row])


def _fmt(v: float) -> str:
    """Integers without a decimal point, everything else with 7 significant digits."""
    return str(int(v)) if float(v).is_integer() else f"{v:.7g}"
