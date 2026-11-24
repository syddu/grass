"""Draft-length control for arms A9 to A13 (plan Tasks 8, 15 and 16; design "Gap 4 and Gap 3").

A request that starts a cycle chooses its draft length ``k`` from ``K_CHOICES`` (0 is plain
decoding) to minimise expected cost per token. With the engine cost form (``grass.engine_cost``)
one cycle of request ``i`` at context ``S_i`` costs

    iterations(k) * (c_forward * w_i + c_request)             the iterations it needs
    + queries(k) * c_query                                    k draft tokens and k + 1 verify tokens
    + S_i * (c_dense + k * c_qkv) + k * sparse_i * c_draft    KV read by verify and by draft steps

and yields ``tau_i(k) = 1 + (expected accepted drafts)`` tokens. ``iterations(k)`` is
``k + 1 + verify_wait`` for ``k >= 1`` (the engine verifies one iteration late, so ``k + 2``) and 1
for plain decoding; ``queries(k)`` is ``2k + 1`` and 1. Because ``tau(k) <= k + 1``, speculation in
this engine never gains tokens per iteration: it trades more iterations for cheaper ones.

``w_i`` is the share of the fixed cost of an iteration that is charged to request ``i``. It is the
only place where the arms differ:

``weights="equal"``   ``w_i = 1 / B`` with ``B`` the number of running requests. This is the rule
                      that maximises throughput (GRASS-D, A10; with ``per_batch`` GRASS-B, A9).
``weights="shadow"``  GRASS-J (A12, A13). An iteration is worth its whole fixed cost to the batch
                      only if it shortens the run. With ``n_i`` the predicted remaining iterations
                      of request ``i``, ``n_crit = max n_i`` and ``n_load = sum n_i / C`` (``C`` the
                      number of active requests), the mix is ``m = 1`` if ``n_load >= 1.1 n_crit``,
                      ``m = 0`` if ``n_load <= 0.9 n_crit`` and linear in between, and
                      ``w_i = m * load_i + (1 - m) * [i critical] / (running critical requests)``.
                      A request is critical if ``n_i >= (1 - crit_tol) * n_crit``.

``load_i`` is ``1 / B`` (``load_share="equal"``, the design's rule) or the request's share of the
KV held by running requests (``load_share="memory"``): when the KV pool and not the slot limit
decides how many requests run, an iteration of a long request displaces more work than one of a
short request. Which of the two is used is decided at gate G0.

Choices that change the numbers: the weights are recomputed every ``epoch`` iterations and whenever
the number of running or finished requests changes, not at every call; a request's context is the
one it has when its cycle starts; the shortening of the last cycle of a response is ignored.

Per-request acceptance. ``pseudo_cycles=None`` uses the profiling prior for everyone. Otherwise the
survival curve of request ``i`` is the prior raised to a power ``a_i``, chosen so that the expected
number of accepted drafts per cycle at the request's mean draft length equals what it has observed,
shrunk towards the prior with ``pseudo_cycles`` imaginary cycles.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from grass.engine_cost import IterCost
from grass.sim.simulator import FINISHED, PREFILL, RUNNING, View

K_CHOICES = (0, 2, 4, 6, 8, 10)


def tau_table(survival: Sequence[float], choices: Sequence[int], exponent: Optional[np.ndarray] = None) -> np.ndarray:
    """Expected tokens per cycle. Shape ``(len(choices),)``, or ``(n, len(choices))`` with one
    survival exponent per request."""
    s = np.asarray(survival, dtype=float)
    if max(choices) > len(s):
        raise ValueError("a draft length is beyond the acceptance curve")
    if exponent is None:
        cum = np.concatenate([[0.0], np.cumsum(s)])
        return 1.0 + cum[list(choices)]
    cum = np.concatenate([np.zeros((len(exponent), 1)), np.cumsum(s[None, :] ** np.asarray(exponent)[:, None], axis=1)],
                         axis=1)
    return 1.0 + cum[:, list(choices)]


def acceptance_exponent(survival: Sequence[float], cycles: np.ndarray, drafted: np.ndarray, accepted: np.ndarray,
                        pseudo_cycles: float, bounds: tuple[float, float] = (0.2, 5.0)) -> np.ndarray:
    """Per-request power ``a`` on the prior survival curve (see the module docstring). 1 for a
    request without a speculative cycle."""
    s = np.asarray(survival, dtype=float)
    cycles = np.asarray(cycles, dtype=float)
    has = cycles > 0
    out = np.ones(len(cycles))
    if not np.any(has):
        return out
    k_mean = np.asarray(drafted, dtype=float)[has] / cycles[has]
    # weight of draft position j (1-based) at a real-valued draft length: 1 below it, the fraction at it
    wts = np.clip(k_mean[:, None] - np.arange(len(s))[None, :], 0.0, 1.0)

    def expected(a: np.ndarray) -> np.ndarray:
        return (wts * s[None, :] ** a[:, None]).sum(axis=1)

    prior = expected(np.ones(len(k_mean)))
    target = (np.asarray(accepted, dtype=float)[has] + pseudo_cycles * prior) / (cycles[has] + pseudo_cycles)
    lo = np.full(len(k_mean), np.log(bounds[0]))
    hi = np.full(len(k_mean), np.log(bounds[1]))
    for _ in range(40):          # expected() falls as a grows
        mid = 0.5 * (lo + hi)
        above = expected(np.exp(mid)) > target
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    out[has] = np.exp(0.5 * (lo + hi))
    return out


def cost_per_token(coef: dict, choices: Sequence[int], context: np.ndarray, sparse: np.ndarray, w: np.ndarray,
                   tau: np.ndarray, verify_wait: int = 1) -> np.ndarray:
    """Expected seconds per token, shape ``(n, len(choices))``. ``tau`` broadcasts against it."""
    k = np.asarray(choices, dtype=float)[None, :]
    spec = k > 0
    iters = np.where(spec, k + 1 + verify_wait, 1.0)
    queries = np.where(spec, 2 * k + 1, 1.0)
    s = np.asarray(context, dtype=float)[:, None]
    cycle = (iters * (coef["forwards"] * np.asarray(w, dtype=float)[:, None] + coef["request_iters"])
             + queries * coef["q_exec"] + s * (coef["kv_dense"] + k * coef["qkv_extra"])
             + k * np.asarray(sparse, dtype=float)[:, None] * coef["kv_draft"])
    return cycle / tau


@dataclass
class DraftController:
    """Callable with the signature of ``ComposedPolicy.draft_fn``."""

    cost: IterCost
    survival: tuple[float, ...]
    weights: str = "equal"                 # "equal" or "shadow"
    per_batch: bool = False                # one draft length for every request that starts a cycle
    predictor: Optional[object] = None     # grass.policies.Predictor; needed for "shadow"
    load_share: str = "equal"              # "equal" or "memory"
    choices: tuple[int, ...] = K_CHOICES
    epoch: int = 32
    sparse_ratio: float = 0.05
    min_budget: int = 192
    verify_wait: int = 1
    pseudo_cycles: Optional[float] = None
    crit_tol: float = 0.1
    band: tuple[float, float] = (0.9, 1.1)
    # state of the current decision epoch
    _sig: Optional[tuple] = field(default=None, repr=False)
    _w: Optional[np.ndarray] = field(default=None, repr=False)
    _tau: Optional[np.ndarray] = field(default=None, repr=False)
    _k_batch: int = field(default=0, repr=False)
    mix: float = field(default=1.0, repr=False)        # m of the last refresh, for logs and tests
    refreshes: int = field(default=0, repr=False)

    def __post_init__(self) -> None:
        if self.weights not in ("equal", "shadow") or self.load_share not in ("equal", "memory"):
            raise ValueError("weights is 'equal' or 'shadow', load_share is 'equal' or 'memory'")
        if self.weights == "shadow" and self.predictor is None:
            raise ValueError("shadow-price weights need a length predictor")
        if list(self.choices) != sorted(set(self.choices)) or self.choices[0] < 0:
            raise ValueError("choices must be increasing and non-negative")
        if not 0 < self.band[0] < self.band[1]:
            raise ValueError("band must be increasing and positive")

    # ---- pieces -------------------------------------------------------------------------------
    def _sparse(self, context: np.ndarray) -> np.ndarray:
        return np.minimum(context, np.maximum(self.min_budget, (context * self.sparse_ratio).astype(np.int64)))

    def _exponent(self, view: View) -> Optional[np.ndarray]:
        if self.pseudo_cycles is None:
            return None
        return acceptance_exponent(self.survival, view.cycles, view.drafted, view.accepted, self.pseudo_cycles)

    def _tau_all(self, view: View) -> np.ndarray:
        a = self._exponent(view)
        if a is None:
            return np.broadcast_to(tau_table(self.survival, self.choices), (len(view.group), len(self.choices)))
        return tau_table(self.survival, self.choices, a)

    def iterations_per_token(self, view: View) -> np.ndarray:
        """Iterations a request needs per token at its current draft length. A request that is not
        running gets the mean over running requests (1 if nothing runs)."""
        k = np.minimum(view.draft_len, len(self.survival))
        a = self._exponent(view)
        s = np.asarray(self.survival, dtype=float)
        if a is None:
            tau_k = 1.0 + np.concatenate([[0.0], np.cumsum(s)])[k]
        else:
            cum = np.concatenate([np.zeros((len(k), 1)), np.cumsum(s[None, :] ** a[:, None], axis=1)], axis=1)
            tau_k = 1.0 + cum[np.arange(len(k)), k]
        rate = np.where(k > 0, (k + 1 + self.verify_wait) / tau_k, 1.0)
        running = view.status == RUNNING
        return np.where(running, rate, rate[running].mean() if np.any(running) else 1.0)

    def remaining_iterations(self, view: View) -> np.ndarray:
        """Predicted remaining iterations of every request (0 once finished). The scheduler of A12
        orders by this instead of by remaining tokens."""
        from grass.policies import predicted_remaining
        return predicted_remaining(view, self.predictor) * self.iterations_per_token(view)

    def _load(self, view: View, running: np.ndarray) -> np.ndarray:
        n_run = max(int(running.sum()), 1)
        if self.load_share == "equal":
            return np.where(running, 1.0 / n_run, 0.0)
        ctx = np.where(running, view.context, 0).astype(float)
        return ctx / max(ctx.sum(), 1.0)

    def _refresh(self, view: View) -> None:
        running = view.status == RUNNING
        self._tau = self._tau_all(view)
        load = self._load(view, running)
        rem = None
        if self.weights == "equal":
            self._w, self.mix = load, 1.0
        else:
            from grass.policies import predicted_remaining
            rem = predicted_remaining(view, self.predictor)
            n = rem * self.iterations_per_token(view)
            n_crit = float(n.max())
            active = int((running | (view.status == PREFILL)).sum())
            n_load = float(n.sum()) / max(active, 1)
            lo, hi = self.band
            self.mix = float(np.clip((n_load / n_crit - lo) / (hi - lo), 0.0, 1.0)) if n_crit > 0 else 1.0
            crit = running & (n >= (1.0 - self.crit_tol) * n_crit)
            self._w = self.mix * load + (1.0 - self.mix) * crit / max(int(crit.sum()), 1)
        if self.per_batch:
            idx = np.flatnonzero(running)
            if len(idx) == 0:
                self._k_batch = self.choices[0]
            else:
                ctx = view.context[idx]
                tau = self._tau[idx]
                if self.weights == "equal":
                    # time of one cycle of the whole batch over the tokens it yields
                    total = cost_per_token(self.cost.coef, self.choices, ctx, self._sparse(ctx), self._w[idx], tau,
                                           self.verify_wait) * tau
                    score = total.sum(axis=0) / tau.sum(axis=0)
                else:
                    # time to finish the predicted remaining work at each draft length
                    per_tok = cost_per_token(self.cost.coef, self.choices, ctx, self._sparse(ctx), self._w[idx], tau,
                                             self.verify_wait)
                    score = (rem[idx][:, None] * per_tok).sum(axis=0)
                self._k_batch = int(self.choices[int(np.argmin(score))])
        self.refreshes += 1

    # ---- the policy hook ----------------------------------------------------------------------------
    def __call__(self, view: View, starting: np.ndarray) -> np.ndarray:
        sig = (view.iteration // self.epoch, int((view.status == RUNNING).sum()), int((view.status == FINISHED).sum()))
        if sig != self._sig:
            self._refresh(view)
            self._sig = sig
        if self.per_batch:
            return np.full(len(starting), self._k_batch, dtype=np.int64)
        ctx = view.context[starting]
        per_tok = cost_per_token(self.cost.coef, self.choices, ctx, self._sparse(ctx), self._w[starting],
                                 self._tau[starting], self.verify_wait)
        return np.asarray(self.choices, dtype=np.int64)[np.argmin(per_tok, axis=1)]
