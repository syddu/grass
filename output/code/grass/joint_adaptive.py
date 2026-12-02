"""GRASS (joint): each answer's GPU from the finishing times predicted with adaptive draft length running.

Adaptive draft length (engine fork, ``serve/scheduler/adaptive_draft.py``) picks, before every round of an
answer, the draft length k in 2..8, or one step of direct decoding (k = 0), with the lowest expected GPU
time per token:

    time(k) = fixed / n * passes(k) + work(k, context)        tokens(k) = 1 + a + ... + a^k

``choose`` below is the same rule on the same step costs (the cost file fit_live_cost.py writes from the
engine's own timings of earlier rollouts on the GPU). ``predict`` walks every answer through its expected
length with that rule and adds up the forward passes it needs and the GPU work it causes. All answers of a
GPU share its forward passes, so a GPU with the answers S needs

    fixed * max over S of passes  +  sum over S of work

seconds. ``place`` puts the answers on the GPUs so that the slowest GPU ends as early as possible: most
demanding first onto the GPU that ends earliest with it, the same number of answers on every GPU, then
swaps of two answers between the slowest GPU and another one while the predicted rollout time falls.

What it needs per answer is known before the rollout from an earlier rollout of the same prompts: an
expected length and the chance ``a`` that a drafted token is accepted (``acceptance_from_tokens_per_round``).
Nothing in the engine changes; adaptive draft length runs on every GPU as it does without this module.
Numpy only, so the cluster scripts can use it.
"""
from __future__ import annotations

import numpy as np

KS = (0, 2, 3, 4, 5, 6, 7, 8)     # 0 = direct decoding; the engine's setting "2-8+plain"
DEFAULT_K = 6
STEP = 64                         # forward passes between two looks at the context and the running count


def acceptance_from_tokens_per_round(tokens_per_round, k: int = DEFAULT_K) -> np.ndarray:
    """a with 1 + a + ... + a^k = the measured tokens per round at draft length k."""
    t = np.asarray(tokens_per_round, dtype=float)
    lo, hi = np.zeros(len(t)), np.ones(len(t))
    for _ in range(60):
        mid = (lo + hi) / 2
        big = sum(mid ** j for j in range(k + 1)) > t
        lo, hi = np.where(big, lo, mid), np.where(big, mid, hi)
    return ((lo + hi) / 2).clip(0.05, 0.999)


class StepCost:
    """Seconds of the engine's steps, read from a cost file of fit_live_cost.py (its ``model`` entry)."""

    def __init__(self, cost: dict, min_budget: float = 192.0, budget_ratio: float = 0.05, default_k: int = DEFAULT_K):
        m = cost.get("model")
        if not m:
            raise ValueError("the cost file has no 'model' entry (fit_live_cost.py writes one)")
        self.fixed = float(m["forwards"])
        self.cq, self.ckv, self.cqkv = float(m["q"]), float(m["kv"]), float(m["qkv"])
        self.plain_measured = bool(cost.get("plain_measured", False))
        self.min_budget, self.budget_ratio, self.default_k = float(min_budget), float(budget_ratio), int(default_k)

    def work(self, k: int, ctx) -> np.ndarray:
        """GPU seconds of one round at draft length k (k drafts and the verification), or of one direct step."""
        ctx = np.asarray(ctx, dtype=float)
        # as the controller: while no direct step has been timed every full read of the context costs
        # what it costs in a verification of default_k drafts
        full = None if self.plain_measured else self.ckv + (self.default_k + 1) * self.cqkv
        if k == 0:
            return self.cq + (self.ckv + self.cqkv if full is None else full) * ctx
        sparse = np.minimum(ctx, np.maximum(self.min_budget, self.budget_ratio * ctx))
        draft = self.cq + (self.ckv + self.cqkv) * sparse
        verify = (k + 1) * self.cq + (self.ckv + (k + 1) * self.cqkv if full is None else full) * ctx
        return k * draft + verify


def passes(k: int, alone: bool) -> int:
    """Forward passes of one round: k drafts, the verification and the waiting step, which an answer alone
    on its GPU spends without a pass. A direct step is one pass."""
    return 1 if k == 0 else (k + 1 if alone else k + 2)


def choose(cost: StepCost, a, ctx, running: float, ks=KS):
    """Per answer: index into ``ks`` of the draft length adaptive draft length picks, and the tokens, passes
    and work of that round."""
    a, ctx = np.asarray(a, dtype=float), np.asarray(ctx, dtype=float)
    alone = running <= 1
    share = cost.fixed / max(running, 1.0)
    tok = np.stack([sum(a ** j for j in range(k + 1)) for k in ks], 1)
    ps = np.array([passes(k, alone) for k in ks], dtype=float)
    wk = np.stack([np.broadcast_to(cost.work(k, ctx), a.shape) for k in ks], 1)
    j = ((share * ps[None, :] + wk) / tok).argmin(1)
    r = np.arange(len(a))
    return j, tok[r, j], ps[j], wk[r, j]


def predict(cost: StepCost, prompt_tokens, length, a, per_gpu: float, ks=KS, step: int = STEP):
    """Forward passes and seconds of GPU work of every answer up to its expected ``length``, with adaptive
    draft length on a GPU that starts with ``per_gpu`` answers and thins out as the whole batch does."""
    p, L, a = (np.asarray(x, dtype=float) for x in (prompt_tokens, length, a))
    if not (len(p) == len(L) == len(a)) or np.any(L <= 0):
        raise ValueError("prompt tokens, length and acceptance need one entry per answer, lengths above 0")
    n = len(L)
    gen, P, W = np.zeros(n), np.zeros(n), np.zeros(n)
    alive = np.ones(n, dtype=bool)
    while alive.any():
        running = max(1.0, per_gpu * alive.sum() / n)
        _, tok, ps, wk = choose(cost, a, p + gen, running, ks)
        rounds = np.where(alive, np.minimum(step / ps, (L - gen) / tok), 0.0)
        gen += rounds * tok; P += rounds * ps; W += rounds * wk
        alive = gen < L - 1e-6
    return P, W


def seconds(fixed: float, P, W, idx) -> float:
    idx = np.asarray(idx, dtype=np.int64)
    return float(fixed * P[idx].max() + W[idx].sum()) if len(idx) else 0.0


def place(fixed: float, P, W, n: int, rounds: int = 200):
    """Index arrays per GPU and the predicted seconds of each GPU."""
    P, W = np.asarray(P, dtype=float), np.asarray(W, dtype=float)
    if n < 1:
        raise ValueError("need at least one GPU")
    cap = -(-len(P) // n)
    parts: list[list[int]] = [[] for _ in range(n)]
    pmax, wsum = np.zeros(n), np.zeros(n)
    for i in np.argsort(-(fixed * P + W), kind="stable"):
        t = np.where([len(x) < cap for x in parts], fixed * np.maximum(pmax, P[i]) + wsum + W[i], np.inf)
        g = int(np.argmin(t))
        parts[g].append(int(i)); pmax[g] = max(pmax[g], P[i]); wsum[g] += W[i]
    t = np.array([seconds(fixed, P, W, x) for x in parts])
    for _ in range(rounds):
        g = int(np.argmax(t))
        best = (t[g] - 1e-9, None)
        for a_ in parts[g]:
            ga = [x for x in parts[g] if x != a_]
            for h in range(n):
                if h == g:
                    continue
                for b_ in parts[h]:
                    t1 = seconds(fixed, P, W, ga + [b_])
                    t2 = seconds(fixed, P, W, [x for x in parts[h] if x != b_] + [a_])
                    if max(t1, t2) < best[0]:
                        best = (max(t1, t2), (a_, b_, h, t1, t2))
        if best[1] is None:
            break
        a_, b_, h, t1, t2 = best[1]
        parts[g].remove(a_); parts[h].remove(b_); parts[g].append(b_); parts[h].append(a_)
        t[g], t[h] = t1, t2
    return [np.sort(np.asarray(x, dtype=np.int64)) for x in parts], [float(x) for x in t]


def plan(cost: dict, n: int, prompt_tokens, length, acceptance, min_budget: float = 192.0,
         budget_ratio: float = 0.05):
    """Shares of the batch for ``n`` GPUs: index arrays, predicted seconds per GPU."""
    sc = StepCost(cost, min_budget, budget_ratio)
    P, W = predict(sc, prompt_tokens, length, acceptance, per_gpu=len(np.asarray(length)) / n)
    return place(sc.fixed, P, W, n)
