# Usage: python acceptance_memory.py   (writes results/acceptance_memory.txt)
"""How long should the controller remember an answer's acceptance?

The adaptive draft length controller estimates each answer's per-token acceptance rate from its own
finished cycles with exponentially decaying weights. This script scores half-lives on the real
per-cycle records of the profiling batches (1-GPU replays at draft length 6, `l40s-mg`): for every
cycle after the first 20 of an answer, the log-likelihood of its outcome (accepted tokens, and whether
a token was rejected) under the estimate made from the cycles before it. Higher is better. The prior
is the pooled rate with the weight of PRIOR_TOKENS tokens, as in `adaptive_sim.py`.
"""
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
PRIOR_TOKENS = 30.0
SKIP = 20


def records(batches=(0, 1, 2, 3)):
    seqs = []
    for b in batches:
        z = np.load(D / f"results/engine_timing/l40s-mg/replay-b{b:02d}-forced-k06-spec.npz")
        ip, d, a = z["indptr"], z["drafted"].astype(int), z["accepted"].astype(int)
        seqs += [a[ip[i]:ip[i + 1]][d[ip[i]:ip[i + 1]] == 6] for i in range(len(ip) - 1)]
    t = max(map(len, seqs))
    acc = np.full((len(seqs), t), -1)
    for i, s in enumerate(seqs):
        acc[i, :len(s)] = s
    valid = acc >= 0
    return np.where(valid, acc, 0).astype(float), ((acc < 6) & valid).astype(float), valid


def score(acc, rej, valid, half_life, q0):
    rho = 0.5 ** (1.0 / half_life) if np.isfinite(half_life) else 1.0
    sa = np.zeros(len(acc)); sr = np.zeros(len(acc)); ll = 0.0; n = 0
    for t in range(acc.shape[1]):
        q = (sa + PRIOR_TOKENS * q0) / (sa + sr + PRIOR_TOKENS)
        v = valid[:, t]
        if t >= SKIP:
            ll += (acc[v, t] * np.log(q[v]) + rej[v, t] * np.log(1 - q[v])).sum(); n += v.sum()
        sa = np.where(v, rho * sa + acc[:, t], sa); sr = np.where(v, rho * sr + rej[:, t], sr)
    return ll / n


if __name__ == "__main__":
    acc, rej, valid = records()
    q0 = acc.sum() / (acc.sum() + rej.sum())
    out = [f"Acceptance memory (acceptance_memory.py): {len(acc)} answers, {int(valid.sum())} cycles, pooled rate {q0:.4f}.",
           "Mean log-likelihood of a cycle's outcome under the estimate from the cycles before it:"]
    for h in (4, 8, 16, 32, 64, 128, 256, 512, np.inf):
        out.append(f"  half-life {h:>5} cycles: {score(acc, rej, valid, h, q0):.5f}")
    v = valid[:, SKIP:]
    fixed = (acc[:, SKIP:][v] * np.log(q0) + rej[:, SKIP:][v] * np.log(1 - q0)).sum() / v.sum()
    out.append(f"  no adaptation (pooled rate for every answer): {fixed:.5f}")
    (D / "results/acceptance_memory.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))
