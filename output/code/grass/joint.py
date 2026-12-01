"""GRASS-J: one cost model that chooses each answer's GPU and each GPU's tail draft length.

Cost model of one GPU (``Planner.seconds``): a request with length L and tokens per cycle tau(k) needs
L / tau(k) cycles of k + 2 iterations. The GPU needs as many iterations as its slowest request, or as
its memory forces (KV area / pool); every iteration costs the fixed forward time, every cycle its
query and KV work. While more than ``TAIL`` requests run the draft length is ``K_BULK``, below that the
GPU's own. ``plan`` places requests longest first, then swaps requests off the slowest GPU while the
predicted rollout time falls, and returns the placement with each GPU's tail draft length.

What it needs per request: a length and an acceptance power (``power_from_tpc`` turns tokens per cycle
into one). In practice both are per-prompt estimates from an earlier run of the same prompts.
Numpy only, so the cluster scripts can use it.
"""
from __future__ import annotations

import numpy as np

TAIL = 12                 # the GPU's own draft length applies while at most this many requests run
K_BULK = 6
K_TAIL = (2, 4, 6)        # a cycle can only be shortened below the engine's spec_stride
# Probability that the first j draft tokens are all accepted: S3R v2 Figure 9, Qwen3-1.7B, positions 7 to
# 10 extrapolated (the same curve as the simulator's AcceptanceModel.s3r_qwen3_1p7b; a test checks it).
_S3R = [0.950, 0.887, 0.820, 0.753, 0.689, 0.629]
while len(_S3R) < 10:
    _S3R.append(_S3R[-1] * 0.629 / 0.689)
SURVIVAL = np.asarray(_S3R)
# Extra seconds per iteration at short tail drafts, so that the model reproduces the L40S grid at 1 to
# 32 requests (the engine cost, fitted on draft length 6 and plain decoding, is 2 to 12% too fast at
# draft length 4 and 5 to 14% at 2). Rough: five single runs per draft length.
SHORT_DRAFT_S = ((2, 0.00075), (4, 0.00045), (8, 0.00015))
# The fixed rule 12:4,4:6 measured on the L40S on Dec 1 (profiling batches, 8 and 16 GPUs) lost 1 to 3% where
# even this corrected cost predicts about 0, so a change of draft length must promise more than that.
DRAFT_MARGIN = 0.03


def set_survival(survival) -> None:
    global SURVIVAL
    SURVIVAL = np.asarray(survival, dtype=float)


def tau(power, k):
    """Expected tokens per cycle at draft length k for acceptance powers ``power``."""
    power = np.asarray(power, dtype=float)
    return 1.0 + (SURVIVAL[None, :k] ** power[:, None]).sum(axis=1) if k else np.ones(len(power))


def power_from_tpc(tpc, k=K_BULK):
    lo, hi = np.full(len(tpc), 0.02), np.full(len(tpc), 20.0)
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        big = tau(mid, k) > tpc
        lo, hi = np.where(big, mid, lo), np.where(big, hi, mid)
    return np.sqrt(lo * hi)


class Planner:
    """Seconds one GPU needs for a set of requests (docstring of the module)."""

    short = {}                # extra seconds per iteration at a short tail draft length (SHORT_DRAFT_S)
    margin = 0.0              # share of a GPU's time a change of draft length must save to be chosen

    def __init__(self, engine, kv_budget, prompt, length, power, short=None, margin=None):
        """``engine``: a ``grass.engine_cost.IterCost`` or its coefficient dict. ``short``: extra seconds
        per iteration by tail draft length (``SHORT_DRAFT_S``); None keeps the class default."""
        self.c, self.budget = getattr(engine, "coef", engine), float(kv_budget)
        self.p, self.L = np.asarray(prompt, float), np.asarray(length, float)
        self.power = np.asarray(power, float)
        if not (len(self.p) == len(self.L) == len(self.power)) or np.any(self.L <= 0) or np.any(self.power <= 0):
            raise ValueError("prompt, length and power need one positive entry per request")
        if short is not None:
            self.short = dict(short)
        if margin is not None:
            self.margin = float(margin)
        self.ctx = self.p + self.L / 2
        self._tau = {}
        self.steps6 = self.L / self.tau(K_BULK) * (K_BULK + 2)

    def tau(self, k):
        if k not in self._tau:
            self._tau[k] = tau(self.power, k)
        return self._tau[k]

    def _work(self, idx, tokens, k):
        """Variable seconds and iterations per request for ``tokens`` at draft length k."""
        c, ctx = self.c, self.ctx[idx]
        cyc = tokens / self.tau(k)[idx]
        sparse = np.maximum(192.0, 0.05 * ctx)
        per_cycle = (c["q_exec"] * (2 * k + 1) + c["kv_draft"] * sparse * k + c["kv_dense"] * ctx
                     + c["qkv_extra"] * k * ctx + c["request_iters"] * (k + 2))
        return cyc * per_cycle, cyc * (k + 2)

    def seconds(self, idx, k_tail):
        idx = np.asarray(idx)
        if len(idx) == 0:
            return 0.0
        L = self.L[idx]
        if len(idx) > TAIL:      # bulk at K_BULK until only TAIL requests are left
            s6 = self.steps6[idx]
            cut = np.sort(s6)[-TAIL - 1]
            bulk = L * np.minimum(1.0, cut / s6)
            v1, it1 = self._work(idx, bulk, K_BULK)
            iters = max(it1.max(), float((it1 * self.ctx[idx]).sum()) / self.budget)
            var = v1.sum()
            rest = L - bulk
        else:
            iters, var, rest = 0.0, 0.0, L
        v2, it2 = self._work(idx, rest, k_tail)
        return (self.c["forwards"] * (iters + it2.max()) + self.short.get(k_tail, 0.0) * it2.max()
                + var + v2.sum())

    def best(self, idx, ks=K_TAIL):
        """Predicted seconds and tail draft length. A length other than ``K_BULK`` is chosen only if it
        is predicted to save more than ``margin`` of the GPU's time."""
        t = [self.seconds(idx, k) for k in ks]
        j = int(np.argmin(t))
        if self.margin and K_BULK in ks and ks[j] != K_BULK:
            b = ks.index(K_BULK)
            if t[j] > (1.0 - self.margin) * t[b]:
                j = b
        return t[j], ks[j]


def _room(part, i, groups, limit):
    """May request i join ``part`` without more than ``limit`` requests of its group there?"""
    return groups is None or sum(1 for x in part if groups[x] == groups[i]) < limit


def lpt(plan, n, order, ks, cap=None, groups=None, limit=1):
    """Longest first; ``cap`` limits the requests per GPU (equal counts when it is len / n), and with
    ``groups`` a GPU takes at most ``limit`` requests of one group."""
    parts = [[] for _ in range(n)]
    t = np.zeros(n)
    for i in order:
        ok = [(cap is None or len(parts[g]) < cap) and _room(parts[g], i, groups, limit) for g in range(n)]
        if not any(ok):          # the group limit cannot be kept: fall back to the count limit alone
            ok = [cap is None or len(parts[g]) < cap for g in range(n)]
        cand = [plan.best(parts[g] + [i], ks)[0] if ok[g] else np.inf for g in range(n)]
        g = int(np.argmin(cand))          # the GPU that ends earliest with this request added
        parts[g].append(int(i)); t[g] = cand[g]
    return parts, t


def improve(plan, parts, t, ks, rounds=60, moves=True, groups=None, limit=1):
    """Moves and swaps off the slowest GPU while the predicted rollout time falls."""
    n = len(parts)
    for _ in range(rounds):
        g = int(np.argmax(t))
        best = (t[g] - 1e-6, None)
        for a in parts[g]:
            ga = [x for x in parts[g] if x != a]
            ta = plan.best(ga, ks)[0] if ga else 0.0
            for h in range(n):
                if h == g:
                    continue
                if moves and _room(parts[h], a, groups, limit):
                    th = plan.best(parts[h] + [a], ks)[0]
                    if max(ta, th) < best[0]:
                        best = (max(ta, th), (a, None, h, ta, th))
                for b in set(parts[h]):
                    if plan.steps6[b] >= plan.steps6[a]:
                        continue
                    hb = [x for x in parts[h] if x != b]
                    if not (_room(hb, a, groups, limit) and _room(ga, b, groups, limit)):
                        continue
                    t1, t2 = plan.best(ga + [b], ks)[0], plan.best(hb + [a], ks)[0]
                    if max(t1, t2) < best[0]:
                        best = (max(t1, t2), (a, b, h, t1, t2))
        if best[1] is None:
            break
        a, b, h, t1, t2 = best[1]
        parts[g].remove(a); parts[h].append(a)
        if b is not None:
            parts[h].remove(b); parts[g].append(b)
        t[g], t[h] = t1, t2
    return parts, t


def plan(planner: "Planner", n: int, ks=K_TAIL, equal_counts: bool = True, groups=None):
    """Index arrays per GPU, each GPU's tail draft length and its predicted seconds. With ``groups``
    (the prompt of each request) a prompt's answers are spread: no GPU gets more of them than round
    robin would give it, since answers to one prompt run long or short together."""
    m = len(planner.L)
    cap = -(-m // n) if equal_counts else None
    limit = 1
    if groups is not None:
        groups = np.asarray(groups)
        limit = -(-int(np.unique(groups, return_counts=True)[1].max()) // n)
    parts, t = lpt(planner, n, np.argsort(-planner.steps6, kind="stable"), ks, cap, groups, limit)
    parts, t = improve(planner, parts, t, ks, moves=cap is None, groups=groups, limit=limit)
    k = [planner.best(x, ks)[1] if x else K_BULK for x in parts]
    return [np.sort(np.asarray(x, dtype=np.int64)) for x in parts], k, [float(x) for x in t]
