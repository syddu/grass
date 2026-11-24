"""Cost model of the engine, fitted on window tables of its iteration log (plan Task 7).

The time of a window of iterations is modelled as a non-negative combination of what the engine
did in it (``FEATURES``):

==================  ====================================================================
``forwards``        iterations with a forward pass (fixed cost per pass)
``idle``            iterations without one (every active request waits for verification)
``q_exec``          query tokens as executed, after padding to a captured CUDA-graph size
``kv_dense``        KV tokens loaded by requests that read their whole cache (plain
                    decoding, prefill and verification), counted once per request
``kv_draft``        KV tokens loaded by draft steps (the sparse selection)
``qkv_extra``       for requests that send more than one token through the model (prefill
                    chunks, verification of k drafts plus the bonus token): (query tokens
                    minus one) times KV tokens loaded
``moved``           KV tokens offloaded to or restored from host memory
``request_iters``   active requests summed over iterations (per-request bookkeeping)
==================  ====================================================================

``kv_dense`` and ``qkv_extra`` together say how verification scales: a verify step of ``k + 1``
tokens over a context of ``L`` tokens costs ``kv_dense * L + qkv_extra * k * L``. If attention
were limited by reading the cache, ``qkv_extra`` would be near zero; if by arithmetic per query,
near ``kv_dense``. ``verify_read_factor`` is their ratio, the quantity ``SimConfig`` takes.

Choices that change the numbers, as for the provisional model (``grass.cost_model``): the fit
minimises relative squared error over windows, coefficients are constrained to be non-negative,
and the held-out error is the median absolute relative error on a random fifth of the windows
(fixed seed), with the final coefficients refitted on all windows.
"""
from __future__ import annotations

import bisect
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from grass.cost_model import nnls_small
from grass.schemas import CostModel

FEATURES = ("forwards", "idle", "q_exec", "kv_dense", "kv_draft", "qkv_extra", "moved", "request_iters")
CAPTURED_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 640)   # serve/model/graph_model.py of the fork


@dataclass(frozen=True)
class IterCost:
    """Seconds of one engine iteration from what it does. This is what the simulator evaluates.

    ``captured`` are the CUDA-graph sizes query tokens are padded to (the engine's rule, see
    ``grass.engine_log.padded_size``); an empty tuple means no padding.
    """

    coef: dict[str, float]
    captured: tuple[int, ...] = CAPTURED_SIZES
    source: str = ""

    def __post_init__(self) -> None:
        if set(self.coef) != set(FEATURES) or any(v < 0 for v in self.coef.values()):
            raise ValueError(f"coef needs exactly the non-negative entries {FEATURES}")
        if list(self.captured) != sorted(set(self.captured)):
            raise ValueError("captured sizes must be increasing")

    def executed(self, query: float) -> float:
        """Query tokens as executed: padded to the next captured size when that is less than double."""
        if query <= 0 or not self.captured:
            return float(max(query, 0))
        i = bisect.bisect_left(self.captured, query)
        if i < len(self.captured) and self.captured[i] - query < query:
            return float(self.captured[i])
        return float(query)

    def seconds(self, query: float, kv_dense: float, kv_draft: float, qkv_extra: float, moved: float,
                n_active: float) -> float:
        c = self.coef
        base = c["forwards"] if query > 0 else c["idle"]
        return (base + c["q_exec"] * self.executed(query) + c["kv_dense"] * kv_dense + c["kv_draft"] * kv_draft
                + c["qkv_extra"] * qkv_extra + c["moved"] * moved + c["request_iters"] * n_active)

    @classmethod
    def from_cost_model(cls, cost: CostModel, verify_read_factor: float = 0.0,
                        transfer_s_per_token: float = 0.0) -> "IterCost":
        """The provisional linear model in this form: no padding, no per-request cost, one KV price."""
        if cost.lookup is not None:
            raise ValueError("a lookup-table cost model has no linear form")
        return cls(coef={"forwards": cost.theta0, "idle": cost.theta0, "q_exec": cost.theta1,
                         "kv_dense": cost.theta2, "kv_draft": cost.theta2,
                         "qkv_extra": cost.theta2 * verify_read_factor, "moved": transfer_s_per_token,
                         "request_iters": 0.0},
                   captured=(), source=f"linear form of: {cost.source}")

    @classmethod
    def from_fit_json(cls, path: str | Path, which: str = "all") -> "IterCost":
        """One of the fits written by ``fit_engine_cost.py`` (``"grid"`` or ``"all"``)."""
        d = json.loads(Path(path).read_text())
        if which not in d:
            raise ValueError(f"{path} has no fit named {which!r}")
        return cls(coef={f: float(d[which]["coef"][f]) for f in FEATURES}, source=d[which]["source"])


def design(t: Mapping[str, np.ndarray]) -> np.ndarray:
    """Windows x ``FEATURES`` matrix from the columns of a window table."""
    cols = {
        "forwards": t["forwards"],
        "idle": t["iterations"] - t["forwards"],
        "q_exec": t["q_exec"],
        "kv_dense": t["kv_normal"] + t["kv_verify"],
        "kv_draft": t["kv_draft"],
        "qkv_extra": (t["qkv_normal"] - t["kv_normal"]) + (t["qkv_verify"] - t["kv_verify"]),
        "moved": t["offload_tokens"] + t["restore_tokens"],
        "request_iters": t["n_normal"] + t["n_draft"] + t["n_verify"] + t["n_stall"],
    }
    a = np.column_stack([np.asarray(cols[f], dtype=float) for f in FEATURES])
    if np.any(a < -1e-9):
        raise ValueError("negative feature value: the window table is inconsistent")
    return np.maximum(a, 0.0)


@dataclass(frozen=True)
class EngineCost:
    coef: dict[str, float]                 # seconds per unit of each feature
    time_column: str                       # "seconds" or "seconds_next" (see grass.engine_log)
    heldout_median_abs_rel_error: float
    heldout_p90_abs_rel_error: float
    n_windows: int
    gpu: str
    source: str

    @property
    def verify_read_factor(self) -> float:
        d = self.coef["kv_dense"]
        return float("nan") if d <= 0 else self.coef["qkv_extra"] / d

    def predict(self, t: Mapping[str, np.ndarray]) -> np.ndarray:
        return design(t) @ np.array([self.coef[f] for f in FEATURES])

    def to_json(self, path: str | Path) -> None:
        d = asdict(self)
        d["verify_read_factor"] = self.verify_read_factor
        Path(path).write_text(json.dumps(d, indent=2) + "\n")


def _fit(a: np.ndarray, y: np.ndarray) -> np.ndarray:
    w = 1.0 / y
    # Columns differ by many orders of magnitude (iterations against KV tokens); scale them so that
    # the least-squares solves are well conditioned. The scaling does not change the solution.
    scale = np.maximum((a * w[:, None]).max(axis=0), 1e-300)
    return nnls_small(a * w[:, None] / scale, np.ones_like(y)) / scale


def fit_engine_cost(t: Mapping[str, np.ndarray], time_column: str, gpu: str, source: str,
                    seed: int = 20261124, heldout_frac: float = 0.2) -> EngineCost:
    """Fit on all windows of ``t``; the reported error comes from a fit without the held-out fifth."""
    a = design(t)
    y = np.asarray(t[time_column], dtype=float)
    keep = np.isfinite(y) & (y > 0)
    a, y = a[keep], y[keep]
    if len(y) < 5 * len(FEATURES):
        raise ValueError(f"only {len(y)} usable windows for {len(FEATURES)} coefficients")
    rng = np.random.default_rng(seed)
    held = rng.random(len(y)) < heldout_frac
    theta_train = _fit(a[~held], y[~held])
    err = np.abs(a[held] @ theta_train - y[held]) / y[held]
    theta = _fit(a, y)
    return EngineCost(coef={f: float(v) for f, v in zip(FEATURES, theta)}, time_column=time_column,
                      heldout_median_abs_rel_error=float(np.median(err)),
                      heldout_p90_abs_rel_error=float(np.quantile(err, 0.9)),
                      n_windows=int(len(y)), gpu=gpu, source=source)
