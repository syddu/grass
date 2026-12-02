# Usage: PYTHONPATH=../code python joint_adaptive_sim.py 8,16,32 0,1,2,3 results/joint_adaptive_sim.json
"""Candidate joint algorithms on top of adaptive draft length with direct decoding, simulated (Dec 1).

Uses adaptive_sim.py (measured per-answer acceptance, cycle costs of results/cycle_cost_l40s.json) and adds
placements by the finishing time predicted with adaptive draft length running: the method of
grass/joint_adaptive.py, here with the simulator's cost coefficients. Arms: the proposal's five methods,
joint with other length estimates, a variant in which the answers predicted to finish last pay every pass
in full ("critical answers"), and joint with the true lengths and acceptance as a ceiling.
Output: results/joint_adaptive_sim.txt (the printed table) and the json named on the command line.
"""
import sys
import numpy as np
import pandas as pd

from pathlib import Path

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D)); sys.path.insert(0, str(D.parent / "code"))
import adaptive_sim as A  # noqa: E402
from grass.joint import tau as tau_power  # noqa: E402

J = A.J
KS = np.array([0, 2, 3, 4, 5, 6, 7, 8])
STEP = 64


def a_from_tpc(tpc):
    lo, hi = np.full(len(tpc), 0.3), np.full(len(tpc), 0.999)
    for _ in range(50):
        mid = (lo + hi) / 2
        big = 1 + sum(mid ** j for j in range(1, 7)) > tpc
        lo, hi = np.where(big, lo, mid), np.where(big, mid, hi)
    return (lo + hi) / 2


def predict(p, L, a, m, total=None):
    """Per answer: passes and seconds of work until its (estimated) end, when it runs with adaptive draft
    length on a GPU that starts with m answers and thins out as the whole batch does."""
    n = len(L)
    total = n if total is None else total
    cum = np.arange(1.0, A.KMAX + 1)
    gen = np.zeros(n); P = np.zeros(n); W = np.zeros(n)
    alive = gen < L
    while alive.any():
        run = max(1.0, m * alive.sum() / total)
        ctx = p + gen
        cost = np.stack([(A.FIXED / run * A.passes(k, run <= 1) + A.work(k, ctx)) / A.expected_tokens(k, a, cum) for k in KS], 1)
        j = cost.argmin(1)
        k = KS[j]
        ps = A.passes(k, run <= 1).astype(float)
        tok = np.stack([A.expected_tokens(kk, a, cum) for kk in KS], 1)[np.arange(n), j]
        wk = np.stack([A.work(kk, ctx) for kk in KS], 1)[np.arange(n), j]
        rounds = np.minimum(STEP / ps, (L - gen) / tok)
        rounds = np.where(alive, rounds, 0.0)
        gen += rounds * tok; P += rounds * ps; W += rounds * wk
        alive = gen < L - 1e-6
    return P, W


def balance(P, W, n, cap):
    """Longest (in passes) first onto the GPU that ends earliest, equal counts, then swaps off the slowest."""
    parts = [[] for _ in range(n)]
    def t(x):
        return A.FIXED * P[x].max() + W[x].sum() if len(x) else 0.0
    for i in np.argsort(-(A.FIXED * P + W), kind="stable"):
        cand = [t(parts[g] + [i]) if len(parts[g]) < cap else np.inf for g in range(n)]
        parts[int(np.argmin(cand))].append(int(i))
    tt = np.array([t(x) for x in parts])
    for _ in range(200):
        g = int(np.argmax(tt)); best = (tt[g] - 1e-9, None)
        for a_ in parts[g]:
            ga = [x for x in parts[g] if x != a_]
            for h in range(n):
                if h == g:
                    continue
                for b_ in parts[h]:
                    hb = [x for x in parts[h] if x != b_]
                    t1, t2 = t(ga + [b_]), t(hb + [a_])
                    if max(t1, t2) < best[0]:
                        best = (max(t1, t2), (a_, b_, h, t1, t2))
        if best[1] is None:
            break
        a_, b_, h, t1, t2 = best[1]
        parts[g].remove(a_); parts[h].remove(b_); parts[g].append(b_); parts[h].append(a_)
        tt[g], tt[h] = t1, t2
    return [np.sort(np.asarray(x, dtype=np.int64)) for x in parts], tt


def main(gpus, batches):
    J.init()
    e, cum, a0 = A.position_shape(batches)
    rows = []
    for b in batches:
        p, l, g, est_len, power, est_power, risk = J.load(b)
        p = np.asarray(p, float); l = np.asarray(l)
        acc, start, _, _ = A.measured_acceptance(b)
        uni = np.random.default_rng(b).random((len(l), A.CAP + A.KMAX + 2), dtype=np.float32)
        a_est = a_from_tpc(tau_power(est_power, 6))
        a_true = a_from_tpc(tau_power(power, 6))
        for n in gpus:
            m = len(l) // n
            cap = -(-len(l) // n)
            pl = {"rr": J.assign("rr", n, None, p, l, g, est_len),
                  "prompt_est": J.assign("prompt_est", n, None, p, l, g, est_len)}
            for name, L_, a_ in (("joint_mean", est_len, a_est), ("joint_q75", risk["q75"], a_est),
                                 ("joint_noacc", est_len, np.full(len(l), float(a_est.mean()))),
                                 ("joint_true", l.astype(float), a_true)):
                P, W = predict(p, np.asarray(L_, float), a_, m)
                pl[name], _ = balance(P, W, n, cap)
            arms = {"S3R": ("rr", "fixed", (6,)),
                    "group-aware scheduling": ("prompt_est", "fixed", (6,)),
                    "adaptive draft length": ("rr", "adaptive_run", KS),
                    "both independently": ("prompt_est", "adaptive_run", KS),
                    "joint placement (mean length)": ("joint_mean", "adaptive_run", KS),
                    "joint placement (q75 length)": ("joint_q75", "adaptive_run", KS),
                    "joint placement, no acceptance": ("joint_noacc", "adaptive_run", KS),
                    "both indep. + critical answers": ("prompt_est", "adaptive_crit", KS),
                    "joint placement + critical answers": ("joint_mean", "adaptive_crit", KS),
                    "joint placement, true values (ceiling)": ("joint_true", "adaptive_run", KS)}
            for arm, (placement, policy, ks) in arms.items():
                sec, used = A.simulate(pl[placement], policy, ks, p, l, acc, start, uni, cum, a0, risk["q75"])
                rows.append(dict(batch=b, gpus=n, arm=arm, seconds=float(sec.max()), gpu_seconds=float(sec.sum())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    gpus = [int(x) for x in sys.argv[1].split(",")]
    batches = [int(x) for x in sys.argv[2].split(",")]
    res = main(gpus, batches)
    res.to_json(sys.argv[3], orient="records")
    for n in gpus:
        t = res[res.gpus == n].pivot(index="batch", columns="arm", values="seconds")
        s = res[res.gpus == n].pivot(index="batch", columns="arm", values="gpu_seconds")
        print(f"\n{n} GPUs: S3R {t['S3R'].mean():.1f} s   (rollout time change vs S3R; per batch; GPU seconds change)")
        for a in res.arm.unique():
            r = 100 * (1 - t[a] / t["S3R"]); q = 100 * (1 - s[a] / s["S3R"])
            print(f"  {a:40s} {r.mean():+6.2f}%  (" + ", ".join(f"{x:+.1f}" for x in r) + f")   GPU s {q.mean():+5.1f}%")
