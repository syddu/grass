"""Which request goes to which GPU when one rollout batch is split over several engines.

Each GPU runs its own engine on its share; the training step waits for the slowest. Requests are
given in submission order (siblings of a prompt adjacent). Every function returns one sorted index
array per GPU. Numpy only, so the cluster scripts can use it.

``contig``  contiguous chunks in submission order, so a prompt's answers stay on one GPU: verl's
            synchronous rollout (``DataProto.chunk`` over the data-parallel ranks)
``rr``      round robin in submission order, siblings spread over the GPUs: verl's asynchronous
            agent loop, which S3R's reference recipe uses (each worker's AsyncLLMServerManager picks
            the server with the fewest requests sent so far, a count that only grows)
``groups``  all answers of a prompt on one GPU, prompts dealt out in order
``groups_bal`` all answers of a prompt on one GPU, whole prompts balanced longest-first on the
            prompt's typical length
``prompt``  longest-first balancing on the prompt's typical length (one number per prompt, the same
            for all its answers: what a per-prompt length estimate, e.g. from earlier epochs, gives)
``true``    longest-first balancing on each answer's own length (a ceiling; not available in practice)

Balancing uses each request's KV-token-iterations, ``prompt * L + L**2 / 2``.
"""
from __future__ import annotations

import numpy as np

KINDS = ("contig", "rr", "groups", "groups_bal", "prompt", "true")


def _lpt(work: np.ndarray, n: int) -> list[np.ndarray]:
    load = np.zeros(n)
    out: list[list[int]] = [[] for _ in range(n)]
    for i in np.argsort(-work, kind="stable"):
        g = int(np.argmin(load))
        out[g].append(int(i))
        load[g] += work[i]
    return [np.sort(np.asarray(o, dtype=np.int64)) for o in out]


def place(kind: str, n: int, prompt_tokens, lengths, groups, prompt_estimate=None) -> list[np.ndarray]:
    """Split requests 0..len-1 over ``n`` GPUs. ``prompt_estimate`` maps a group to its typical
    length for ``prompt``; without it the group's mean length is used (an ideal per-prompt estimate)."""
    p = np.asarray(prompt_tokens, dtype=float)
    L = np.asarray(lengths, dtype=float)
    g = np.asarray(groups)
    idx = np.arange(len(L))
    if n < 1:
        raise ValueError("need at least one GPU")
    if kind == "contig":
        return [x for x in np.array_split(idx, n)]
    if kind == "rr":
        return [idx[k::n] for k in range(n)]
    if kind == "groups":
        ug = np.unique(g)
        return [idx[np.isin(g, ug[k::n])] for k in range(n)]
    if kind == "groups_bal":
        ug = np.unique(g)
        est = prompt_estimate or {x: float(L[g == x].mean()) for x in ug}
        gw = np.array([sum(p[g == x] * est[x] + est[x] ** 2 / 2) for x in ug])
        parts = _lpt(gw, n)
        return [idx[np.isin(g, ug[part])] for part in parts]
    if kind == "prompt":
        est = prompt_estimate or {x: float(L[g == x].mean()) for x in np.unique(g)}
        e = np.array([est[x] for x in g], dtype=float)
        return _lpt(p * e + e ** 2 / 2, n)
    if kind == "true":
        return _lpt(p * L + L ** 2 / 2, n)
    raise ValueError(f"unknown placement {kind!r}; one of {KINDS}")
