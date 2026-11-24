"""Scheduling and draft-length policies for the arms of the plan, as functions of a state view.

The same functions are meant to run inside the simulator and behind the engine hook, so they only
read ``grass.sim.View`` and never the true response lengths. The clairvoyant predictor is the one
deliberate exception: it is constructed with the true lengths and exists to measure ceilings.

Implemented here: admission orders, pause victims, the Seer-style and clairvoyant length
predictors, and fixed draft lengths (arms A0 to A5, A8 and A14). The censored predictors (A6:
``CensoredPredictor(model, group_aware=False)``, A7: ``group_aware=True``) come from
``grass.predictors`` and are passed to ``make_policy`` as ``predictor``; the adaptive draft-length
rules (A9 to A13) come from the draft controller and plug into ``ComposedPolicy`` the same way.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Protocol, Sequence

import numpy as np

from grass.sim.simulator import FINISHED, QUEUED, View


# ---- length predictors ------------------------------------------------------------------------------

class Predictor(Protocol):
    def predict(self, view: View) -> tuple[np.ndarray, np.ndarray]:
        """Predicted total length and cap-hit probability of every request."""


@dataclass
class Clairvoyant:
    """True lengths from the trace. A ceiling, not a deployable predictor."""

    lengths: np.ndarray

    def predict(self, view: View) -> tuple[np.ndarray, np.ndarray]:
        total = np.asarray(self.lengths, dtype=float)
        return total, (total >= view.token_cap).astype(float)


class SeerMax:
    """Seer's group-length estimate as its paper defines it: the token cap until a first sibling
    finishes, then the longest finished sibling. Only the estimator is taken from Seer, not its
    probe-first scheduler. The cap-hit probability is 1 where the estimate is the cap, else 0."""

    def predict(self, view: View) -> tuple[np.ndarray, np.ndarray]:
        total = np.full(len(view.group), float(view.token_cap))
        fin = view.status == FINISHED
        if np.any(fin):
            longest = np.zeros(int(view.group.max()) + 1)
            np.maximum.at(longest, view.group[fin], view.generated[fin])
            has = np.zeros(int(view.group.max()) + 1, dtype=bool)
            has[view.group[fin]] = True
            total = np.where(has[view.group], longest[view.group], total)
        return total, (total >= view.token_cap).astype(float)


def predicted_remaining(view: View, predictor: Predictor) -> np.ndarray:
    """Estimate minus own progress, at least 1 for a request that is not finished."""
    total, _ = predictor.predict(view)
    return np.where(view.status == FINISHED, 0.0, np.maximum(total - view.generated, 1.0))


# ---- admission orders ---------------------------------------------------------------------------------

def sibling_rank(view: View) -> np.ndarray:
    """Position of each request among its siblings, in submission order (0 for the first)."""
    order = np.lexsort((view.arrival, view.group))
    rank = np.empty(len(order), dtype=np.int64)
    g = view.group[order]
    starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    rank[order] = np.arange(len(order)) - np.repeat(starts, np.diff(np.r_[starts, len(order)]))
    return rank


def admit_group_order(view: View, queued: np.ndarray) -> int:
    """The trainer's order: prompt by prompt, siblings adjacent, first come first served."""
    return int(queued[np.argmin(view.arrival[queued])])


def make_admit_random(n: int, seed: int) -> Callable[[View, np.ndarray], int]:
    rank = np.random.default_rng(seed).permutation(n)
    return lambda view, queued: int(queued[np.argmin(rank[queued])])


def make_admit_stratified(stratify: int, predictor: Optional[Predictor] = None
                          ) -> Callable[[View, np.ndarray], int]:
    """First the stratified set: the first ``stratify`` siblings of every group, one group after
    another (round-robin), so every group produces information early. Then, without a predictor, the
    rest in submission order; with one, the request with the longest predicted remaining work."""
    def admit(view: View, queued: np.ndarray) -> int:
        rank = sibling_rank(view)[queued]
        early = rank < stratify
        if np.any(early):
            cand = queued[early]
            key = np.lexsort((view.group[cand], rank[early]))   # by sibling rank, then group
            return int(cand[key[0]])
        if predictor is None:
            return int(queued[np.argmin(view.arrival[queued])])
        rem = predicted_remaining(view, predictor)[queued]
        best = np.flatnonzero(rem == rem.max())
        return int(queued[best[np.argmin(view.arrival[queued][best])]])   # ties: submission order
    return admit


# ---- pause victims -------------------------------------------------------------------------------------

def pause_smallest_kv(view: View, running: np.ndarray) -> int:
    """S3R and the public engine: the running request with the smallest KV. Ties: latest arrival."""
    ctx = view.context[running]
    best = np.flatnonzero(ctx == ctx.min())
    return int(running[best[np.argmax(view.arrival[running][best])]])


def make_pause_slack(predictor: Predictor, protect_cap_prob: float = 0.5, hysteresis: int = 256
                     ) -> Callable[[View, np.ndarray], int]:
    """Most slack per KV token moved. Slack is the longest predicted remaining work among unfinished
    requests minus the request's own. A request whose cap-hit probability is above
    ``protect_cap_prob`` is not paused while another candidate exists, and a request restored fewer
    than ``hysteresis`` iterations ago is not paused again while another candidate exists."""
    def pause(view: View, running: np.ndarray) -> int:
        total, p_cap = predictor.predict(view)
        rem = np.where(view.status == FINISHED, 0.0, np.maximum(total - view.generated, 1.0))
        slack = rem.max() - rem[running]
        score = slack / np.maximum(view.context[running], 1)
        recently = (view.last_restored[running] >= 0) & (view.iteration - view.last_restored[running] < hysteresis)
        protected = p_cap[running] > protect_cap_prob
        for mask in (~recently & ~protected, ~protected, ~recently, np.ones(len(running), dtype=bool)):
            if np.any(mask):
                cand = np.flatnonzero(mask)
                return int(running[cand[np.argmax(score[cand])]])
        raise AssertionError("unreachable")
    return pause


# ---- restore order and draft length --------------------------------------------------------------------

def restore_last_paused(view: View, paused_in_order: Sequence[int]) -> int:
    """The public engine restores the most recently paused request first."""
    return int(paused_in_order[-1])


def make_fixed_k(k: int) -> Callable[[View, np.ndarray], np.ndarray]:
    return lambda view, starting: np.full(len(starting), k, dtype=np.int64)


@dataclass
class ComposedPolicy:
    name: str
    admit_fn: Callable[[View, np.ndarray], int]
    pause_fn: Callable[[View, np.ndarray], int]
    draft_fn: Callable[[View, np.ndarray], np.ndarray]
    restore_fn: Callable[[View, Sequence[int]], int] = restore_last_paused

    def admit(self, view: View, queued: np.ndarray) -> int:
        return self.admit_fn(view, queued)

    def pause(self, view: View, running: np.ndarray) -> int:
        return self.pause_fn(view, running)

    def restore(self, view: View, paused_in_order: Sequence[int]) -> int:
        return self.restore_fn(view, paused_in_order)

    def draft_len(self, view: View, starting: np.ndarray) -> np.ndarray:
        return self.draft_fn(view, starting)


def make_policy(arm: str, n_requests: int, *, fixed_k: int = 6, tuned_k: Optional[int] = None,
                stratify: int = 4, seed: int = 0, true_lengths: Optional[np.ndarray] = None,
                predictor: Optional[Predictor] = None) -> ComposedPolicy:
    """The arms that need no trained predictor and no adaptive draft length.

    ``tuned_k`` is the best fixed draft length found on profiling batches (A2, A14); it has to be
    passed, there is no default. A8 needs ``true_lengths``. A6 and A7 take their ``predictor``.
    """
    def need(value, what):
        if value is None:
            raise ValueError(f"arm {arm} needs {what}")
        return value

    if arm == "A0":
        return ComposedPolicy(arm, admit_group_order, pause_smallest_kv, make_fixed_k(0))
    if arm == "A1":
        return ComposedPolicy(arm, admit_group_order, pause_smallest_kv, make_fixed_k(fixed_k))
    if arm == "A2":
        return ComposedPolicy(arm, admit_group_order, pause_smallest_kv, make_fixed_k(need(tuned_k, "tuned_k")))
    if arm == "A3":
        return ComposedPolicy(arm, make_admit_random(n_requests, seed), pause_smallest_kv, make_fixed_k(fixed_k))
    if arm == "A4":
        return ComposedPolicy(arm, make_admit_stratified(stratify), pause_smallest_kv, make_fixed_k(fixed_k))
    if arm == "A14":
        return ComposedPolicy(arm, make_admit_stratified(stratify), pause_smallest_kv,
                              make_fixed_k(need(tuned_k, "tuned_k")))
    if arm in ("A5", "A6", "A7", "A8"):
        if arm == "A5":
            pred: Predictor = SeerMax()
        elif arm == "A8":
            pred = Clairvoyant(need(true_lengths, "true_lengths"))
        else:
            pred = need(predictor, "a predictor from grass.predictors")
        return ComposedPolicy(arm, make_admit_stratified(stratify, pred), make_pause_slack(pred), make_fixed_k(fixed_k))
    raise ValueError(f"arm {arm} is not built here (adaptive draft-length arms come from the draft controller)")
