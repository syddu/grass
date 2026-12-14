# Usage: PYTHONPATH=../code python adaptive_sim.py 8,16,32 0,1,2,3 results/adaptive_sim_r1.txt
"""Adaptive draft length as in section 2.2 of the proposal, simulated from measured quantities.

One batch (32 prompts x 8 answers) is split over N GPUs; the batch is done when the slowest GPU is.
Only N >= 8 is simulated: with at most 32 answers on an L40S every answer runs from the start and the
KV pool never fills, so a GPU's time is

    fixed * (iterations of its slowest answer) + sum over all cycles of the cycle's work.

A cycle of one answer with draft length k takes k + 2 iterations (k draft steps, one verification,
one waiting step) and its work is k draft steps plus one verification over the answer's context
(`fit_cycle_cost.py`, coefficients in `results/cycle_cost_l40s.json`).

Acceptance is the answer's own, measured: the 1-GPU replay of the batch at draft length 6 recorded
the accepted tokens of every cycle (`l40s-mg/replay-bNN-forced-k06-spec.npz`). Per block of 64
cycles the answer's per-token acceptance rate is a = accepted / (accepted + rejections), so it
changes along the answer as it did on the GPU. A draft token at position j of a cycle is accepted
with probability a ** SHAPE[j] given that the ones before it were; SHAPE is the measured pattern over
positions (the first draft token is accepted more often than the later ones; positions 7 to 10 are
taken as position 6, which the grid runs at draft lengths 8 and 10 support). The same random numbers
are used for every method.

What a method knows: nothing of the above. The controller sees only the outcome of the answer's own
finished cycles (an exponentially weighted count of accepted and rejected tokens, half-life HALF_LIFE
cycles, started from the profiling average), the context length, and the cost coefficients.

Draft policies (the draft length of an answer is chosen at the start of each cycle):
  fixed      6 always: S3R.
  schedule   4 while 5 to 12 answers run on the GPU, otherwise 6: the earlier shortcut, as a check
             against its measured result.
  adaptive_oneway  as adaptive_run, but an answer that chose plain decoding (draft length 0) never drafts again.
  adaptive_run  as "adaptive" below, but an answer starts from the acceptance of all rounds finished so far
             on its GPU in the same rollout instead of the profiling average, and drafts 6 while there are none.
  adaptive   argmin over k of [share * fixed * (k + 2) + work(k, context)] / expected tokens(k, a),
             the expected GPU time per generated token. share = 1 / (answers running on the GPU): the
             fixed cost of an iteration is split evenly, no knowledge of who finishes last.
  selfish    the same with share = 1: every answer minimises its own time per token.
  joint      share from a plan made again every EPOCH iterations: with the predicted remaining tokens
             of every running answer, choose all draft lengths to minimise
             fixed * max_i iterations_i + sum_i work_i (exact, by trying every candidate for the
             largest iteration count). Remaining tokens: the prompt's upper-quartile length in an
             independent trace minus what is generated; past that, up to the token cap.
  joint_true the same with the true remaining tokens: a ceiling.
  critical   adaptive, with share = 1 for the answers predicted to finish last on their GPU (predicted
             remaining iterations at draft length 6 within CRITICAL of the largest, again every EPOCH
             iterations) and 1 / running for the others. An answer wrongly thought to finish early is
             treated as under "adaptive", so a wrong length estimate cannot slow it down.
  critical_true  the same with the true remaining tokens.
  goodput    one draft length for all answers of a GPU, chosen again every EPOCH iterations as the k
             with the most expected tokens per second, sum_i tokens_i(k) / (fixed * (k + 2) +
             sum_i work_i(k)): the per-batch rule of TurboSpec with our cost model, for comparison.

Placements: rr (S3R), prompt_est (group-aware scheduling at the GPU level: longest first on a
per-prompt length estimate), steps (the joint planner's placement, `grass/joint.py`).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D)); sys.path.insert(0, str(D.parent / "code"))
import joint_sim as J  # noqa: E402
from grass.joint import Planner  # noqa: E402

_FIT = json.load(open(D / "results/cycle_cost_l40s.json"))
COST, PLAIN = _FIT["coef"], _FIT["plain"]
FIXED = COST["forwards"]
CAP = 8192
EPOCH = 128          # iterations between two plans of the joint policy
HALF_LIFE = 32       # cycles; chosen on the profiling batches (design decision, 2026-12-01): one-step-ahead prediction of the next cycle is best at 16 to 32, the simulated gain is flat from 16 to 128
PLAIN_FORMULA = True  # the controller expects 1 + a + ... + a^k tokens per cycle (design decision, 2026-12-01); False: exponents by position
PRIOR_TOKENS = 32    # weight of the starting value in the estimate, in guesses (design decision, 2026-12-01; next-round prediction on the profiling records is best near 30, flat from 10 to 100)
BLOCK = 64           # cycles per block of the measured acceptance
KMAX = 10
CRITICAL = 0.9       # "critical": predicted remaining iterations at least this share of the GPU's largest
ARMS = {  # name: (placement, draft policy, candidate draft lengths)
    "S3R (dealt in turn, draft 6)":                         ("rr", "fixed", (6,)),
    "schedule 12:4 (the earlier shortcut)":                 ("rr", "schedule", (4, 6)),
    "adaptive draft length, each answer for itself":        ("rr", "selfish", (2, 3, 4, 5, 6)),
    "adaptive draft length alone, k <= 6":                  ("rr", "adaptive", (2, 3, 4, 5, 6)),
    "adaptive draft length alone, k <= 8":                  ("rr", "adaptive", (2, 3, 4, 5, 6, 7, 8)),
    "adaptive alone, k <= 8, start from the run's average":  ("rr", "adaptive_run", (2, 3, 4, 5, 6, 7, 8)),
    "adaptive alone, 1 to 8":                               ("rr", "adaptive_run", (1, 2, 3, 4, 5, 6, 7, 8)),
    "adaptive alone, plain decoding or 2 to 8":             ("rr", "adaptive_run", (0, 2, 3, 4, 5, 6, 7, 8)),
    "adaptive alone, plain decoding or 2 to 8, no way back": ("rr", "adaptive_oneway", (0, 2, 3, 4, 5, 6, 7, 8)),
    "plain decoding always":                                ("rr", "plain", (0,)),
    "group-aware scheduling alone (draft 6)":               ("prompt_est", "fixed", (6,)),
    "both independently, k <= 6":                           ("prompt_est", "adaptive", (2, 3, 4, 5, 6)),
    "both independently, k <= 8":                           ("prompt_est", "adaptive", (2, 3, 4, 5, 6, 7, 8)),
    "both independently, k <= 8, start from the run's average": ("prompt_est", "adaptive_run", (2, 3, 4, 5, 6, 7, 8)),
    "both independently, plain decoding or 2 to 8":         ("prompt_est", "adaptive_run", (0, 2, 3, 4, 5, 6, 7, 8)),
    "adaptive alone, plain or 2 to 8, plain costed as a verification": ("rr", "adaptive_bound", (0, 2, 3, 4, 5, 6, 7, 8)),
    "both independently, plain decoding or 2 to 8, no way back": ("prompt_est", "adaptive_oneway", (0, 2, 3, 4, 5, 6, 7, 8)),
    "joint draft on S3R placement, k <= 8":                 ("rr", "joint", (2, 3, 4, 5, 6, 7, 8)),
    "GRASS (joint), k <= 6":                                ("prompt_est", "joint", (2, 3, 4, 5, 6)),
    "GRASS (joint), k <= 8":                                ("prompt_est", "joint", (2, 3, 4, 5, 6, 7, 8)),
    "GRASS (joint), steps placement, k <= 8":               ("steps", "joint", (2, 3, 4, 5, 6, 7, 8)),
    "GRASS with true remaining lengths (ceiling), k <= 8":  ("prompt_est", "joint_true", (2, 3, 4, 5, 6, 7, 8)),
    "one draft length per GPU (as TurboSpec), k <= 6":      ("rr", "goodput", (2, 3, 4, 5, 6)),
    "critical-path draft on S3R placement, k <= 6":         ("rr", "critical", (2, 3, 4, 5, 6)),
    "GRASS (critical path), k <= 6":                        ("prompt_est", "critical", (2, 3, 4, 5, 6)),
    "GRASS (critical path), k <= 8":                        ("prompt_est", "critical", (2, 3, 4, 5, 6, 7, 8)),
    "GRASS (critical path), true lengths, k <= 8":          ("prompt_est", "critical_true", (2, 3, 4, 5, 6, 7, 8)),
}


def work(k, ctx):
    """Seconds of GPU work of one cycle: k draft steps and one verification. k = 0 is one step of plain
    decoding (no draft, one token, full attention)."""
    sparse = np.maximum(192.0, 0.05 * ctx)
    spec = k * (COST["n_draft"] + COST["kv_draft"] * sparse) + COST["n_verify"] + COST["kv_verify"] * ctx
    return np.where(np.asarray(k) == 0, PLAIN["n_normal"] + PLAIN["kv_normal"] * ctx, spec)


def passes(k, alone):
    """Forward passes that one cycle keeps the GPU busy for: k draft steps, the verification and the
    waiting step. An answer alone on its GPU waits without a forward pass (measured: grid runs with one
    request), and a plain step (k = 0) is one pass."""
    k = np.asarray(k)
    return np.where(k == 0, 1, k + 2 - np.asarray(alone))


def expected_tokens(k, a, cum):
    """1 + sum_{j<=k} a ** cum[j]: the bonus token plus the accepted draft tokens."""
    return 1.0 + (a[..., None] ** cum[: int(k)]).sum(-1)


def measured_acceptance(b):
    """Per answer: block values of a, and the pooled position pattern of the batch's replay."""
    z = np.load(J.MG / f"replay-b{b:02d}-forced-k06-spec.npz")
    ip, dr, ac = z["indptr"], z["drafted"].astype(int), z["accepted"].astype(int)
    n = len(ip) - 1
    nblock = int(np.ceil(np.diff(ip).max() / BLOCK))
    a = np.full((n, nblock), np.nan)
    start = np.zeros((n, nblock))            # token position at which each block starts
    for i in range(n):
        d, x = dr[ip[i]:ip[i + 1]], ac[ip[i]:ip[i + 1]]
        pos = np.r_[0, np.cumsum(x + 1)]
        for j in range(0, len(x), BLOCK):
            m = slice(j, j + BLOCK)
            full = d[m] == 6
            acc, rej = x[m][full].sum(), (x[m][full] < 6).sum()
            a[i, j // BLOCK] = (acc + 1) / (acc + rej + 1) if full.sum() >= 8 else np.nan
            start[i, j // BLOCK] = pos[j]
        last = np.flatnonzero(~np.isnan(a[i]))
        fill = a[i, last[-1]] if len(last) else 0.93
        a[i] = np.where(np.isnan(a[i]), fill, a[i])
        start[i, len(range(0, len(x), BLOCK)):] = np.inf
    full = dr == 6
    surv = np.array([(ac[full] >= j).mean() for j in range(1, 7)])
    return a.clip(0.5, 0.995), start, surv, ac[full].sum() / (ac[full].sum() + (ac[full] < 6).sum())


def position_shape(batches):
    """Exponents e_j with P(draft j accepted | earlier ones accepted) = a ** e_j, pooled over batches."""
    surv, a = [], []
    for b in batches:
        _, _, s, q = measured_acceptance(b)
        surv.append(s); a.append(q)
    surv, a = np.mean(surv, 0), float(np.mean(a))
    cond = surv / np.r_[1.0, surv[:-1]]
    e = np.log(cond) / np.log(a)
    e = np.r_[e, np.full(KMAX - 6, e[-1])]
    return e, np.cumsum(e), a


def joint_plan(rem, a, ctx, ks, cum):
    """Draft length per answer minimising FIXED * max iterations + total work for the remaining tokens."""
    ks = np.asarray(ks)
    tok = np.stack([expected_tokens(k, a, cum) for k in ks], 1)          # answers x k
    it = rem[:, None] * (ks + 2) / tok
    wk = rem[:, None] * np.stack([work(k, ctx + rem / 2) for k in ks], 1) / tok
    best, pick = np.inf, None
    for limit in np.unique(it[it >= it.min(1).max() - 1e-9]):
        w = np.where(it <= limit + 1e-9, wk, np.inf)
        j = w.argmin(1)
        r = np.arange(len(rem))
        total = FIXED * it[r, j].max() + w[r, j].sum()
        if total < best:
            best, pick = total, ks[j]
    return pick


def simulate(parts, policy, ks, prompt, length, acc, start, uniforms, cum, a0, est):
    """Seconds per GPU. ``parts``: index arrays; ``acc``/``start``: measured acceptance blocks."""
    n = len(length)
    gpu = np.empty(n, dtype=int)
    for s, idx in enumerate(parts):
        gpu[idx] = s
    ks = np.asarray(ks)
    gen = np.zeros(n, dtype=int); it = np.zeros(n, dtype=int); wsum = np.zeros(n)
    acc_s = np.zeros(n); rej_s = np.zeros(n)
    g_acc = np.zeros(len(parts)); g_rej = np.zeros(len(parts))   # per GPU, all rounds of this rollout so far
    idle = np.zeros(len(parts))
    locked = np.zeros(n, dtype=bool)
    decay = 0.5 ** (1.0 / HALF_LIFE)
    truth_cum = cum                     # the simulated acceptance keeps the measured pattern by position
    if PLAIN_FORMULA:
        cum = np.arange(1.0, KMAX + 1)  # what the controllers assume
    k_plan = np.full(n, 6)
    crit = np.zeros(n, dtype=bool)
    used = np.zeros(KMAX + 1)
    clock = 0
    rows = np.arange(n)
    while (gen < length).any():
        alive = gen < length
        running = np.bincount(gpu[alive], minlength=len(parts))
        a_hat = (acc_s + PRIOR_TOKENS * a0) / (acc_s + rej_s + PRIOR_TOKENS)
        if policy in ("joint", "joint_true"):
            for s, idx in enumerate(parts):
                i = idx[alive[idx]]
                if len(i) == 0:
                    continue
                if policy == "joint_true":
                    rem = (length[i] - gen[i]).astype(float)
                else:
                    rem = np.where(gen[i] < est[i], est[i] - gen[i], CAP - gen[i]).clip(min=1).astype(float)
                k_plan[i] = joint_plan(rem, a_hat[i], prompt[i] + gen[i], ks, cum)
        if policy == "goodput":
            for s, idx in enumerate(parts):
                i = idx[alive[idx]]
                if len(i) == 0:
                    continue
                ctx_i = (prompt[i] + gen[i]).astype(float)
                rate = [expected_tokens(kk, a_hat[i], cum).sum() / (FIXED * (kk + 2) + work(kk, ctx_i).sum()) for kk in ks]
                k_plan[i] = ks[int(np.argmax(rate))]
        if policy in ("critical", "critical_true", "adaptive_crit"):
            for s, idx in enumerate(parts):
                i = idx[alive[idx]]
                if len(i) == 0:
                    continue
                if policy == "critical_true":
                    rem = (length[i] - gen[i]).astype(float)
                else:
                    rem = np.where(gen[i] < est[i], est[i] - gen[i], CAP - gen[i]).clip(min=1).astype(float)
                left = rem * 8 / expected_tokens(6, a_hat[i], cum)
                crit[i] = left >= CRITICAL * left.max()
        clock += EPOCH
        while True:
            m = np.flatnonzero((gen < length) & (it < clock))
            if len(m) == 0:
                break
            ctx = (prompt[m] + gen[m]).astype(float)
            if policy == "fixed":
                k = np.full(len(m), 6)
            elif policy == "plain":
                k = np.zeros(len(m), dtype=int)
            elif policy == "schedule":
                k = np.where((running[gpu[m]] >= 5) & (running[gpu[m]] <= 12), 4, 6)
            elif policy in ("adaptive_run", "adaptive_oneway", "adaptive_bound", "adaptive_crit"):
                # no number from other batches: an answer starts from the acceptance of all rounds finished so
                # far on its GPU in this rollout; while there are none, draft 6 as S3R does
                seen = g_acc[gpu[m]] + g_rej[gpu[m]]
                a_run = g_acc[gpu[m]] / np.maximum(seen, 1e-9)
                a_m = (acc_s[m] + PRIOR_TOKENS * a_run) / (acc_s[m] + rej_s[m] + PRIOR_TOKENS)
                share = 1.0 / np.maximum(running[gpu[m]], 1)
                alone = running[gpu[m]] <= 1
                if policy == "adaptive_crit":     # the answers predicted to finish last on their GPU pay every pass in full
                    share = np.where(crit[m], 1.0, share)
                # adaptive_bound: no direct step has been timed yet, so the controller costs one as a
                # verification (an upper bound); the simulated truth keeps the measured cost
                bound = COST["n_verify"] + COST["kv_verify"] * ctx
                cost = np.stack([(share * FIXED * passes(kk, alone)
                                  + (bound if policy == "adaptive_bound" and kk == 0 else work(kk, ctx)))
                                 / expected_tokens(kk, a_m, cum) for kk in ks], 1)
                k = np.where(seen > 0, ks[cost.argmin(1)], 6)
                if policy == "adaptive_oneway":      # an answer that went to plain decoding stays there
                    k = np.where(locked[m], 0, k)
                    locked[m] |= k == 0
            elif policy in ("adaptive", "selfish", "critical", "critical_true"):
                share = 1.0 if policy == "selfish" else 1.0 / np.maximum(running[gpu[m]], 1)
                if policy.startswith("critical"):
                    share = np.where(crit[m], 1.0, share)
                share = np.broadcast_to(share, (len(m),))
                a_m = (acc_s[m] + PRIOR_TOKENS * a0) / (acc_s[m] + rej_s[m] + PRIOR_TOKENS)
                cost = np.stack([(share * FIXED * (kk + 2) + work(kk, ctx)) / expected_tokens(kk, a_m, cum)
                                 for kk in ks], 1)
                k = ks[cost.argmin(1)]
            else:
                k = k_plan[m]
            # the answer's true acceptance where it is now
            blk = (start[m] <= gen[m][:, None]).sum(1) - 1
            a_true = acc[m, blk]
            j = np.arange(1, KMAX + 1)
            p = a_true[:, None] ** (truth_cum[None, :] - np.r_[0.0, truth_cum[:-1]][None, :])   # conditional per position
            u = uniforms[m[:, None], gen[m][:, None] + j[None, :]]
            ok = (u < p) & (j[None, :] <= k[:, None])
            accepted = np.cumprod(ok, 1).sum(1)
            gen[m] = np.minimum(gen[m] + accepted + 1, length[m])
            it[m] += np.where(k == 0, 1, k + 2)
            wsum[m] += work(k, ctx)
            np.add.at(idle, gpu[m], (k > 0) & (running[gpu[m]] <= 1))   # waiting steps without a forward pass
            spec = k > 0                                               # a plain step is no evidence on acceptance
            acc_s[m] = np.where(spec, decay * acc_s[m] + accepted, acc_s[m])
            rej_s[m] = np.where(spec, decay * rej_s[m] + (accepted < k), rej_s[m])
            np.add.at(g_acc, gpu[m], accepted)
            np.add.at(g_rej, gpu[m], accepted < k)
            np.add.at(used, k, 1)
    seconds = np.array([FIXED * (it[idx].max() - idle[s]) + wsum[idx].sum() for s, idx in enumerate(parts) if len(idx)])
    return seconds, used


def run(batches, gpus, arms):
    J.init()
    e, cum, a0 = position_shape(batches)
    res = []
    for b in batches:
        p, l, g, est_len, power, est_power, risk = J.load(b)
        acc, start, _, _ = measured_acceptance(b)
        uniforms = np.random.default_rng(b).random((len(l), CAP + KMAX + 2), dtype=np.float32)
        eng = J.H._STATE["scenarios"]["measured"]
        cfg = J.H.sim_config("R1", eng, J.H._STATE["cost"], J.ACC)
        plans = {"q75": Planner(eng, cfg.kv_budget, p, risk["q75"], est_power)}
        for n in gpus:
            for arm in arms:
                placement, policy, ks = ARMS[arm]
                kind = "q75_eq" if placement == "steps" else placement
                parts = J.assign(kind, n, plans, p, l, g, est_len)
                sec, used = simulate(parts, policy, ks, np.asarray(p), np.asarray(l), acc, start, uniforms, cum,
                                     a0, risk["q75"])
                res.append(dict(batch=b, gpus=n, arm=arm, seconds=float(sec.max()), mean_gpu=float(sec.mean()),
                                used={int(k): int(c) for k, c in enumerate(used) if c}))
    return pd.DataFrame(res), (e, a0)


if __name__ == "__main__":
    gpus = [int(x) for x in sys.argv[1].split(",")]
    batches = [int(x) for x in sys.argv[2].split(",")]
    arms = sys.argv[4].split(";") if len(sys.argv) > 4 and sys.argv[4] else list(ARMS)
    res, (e, a0) = run(batches, gpus, arms)
    res.to_json(Path(sys.argv[3]).with_suffix(".json"), orient="records", indent=1)
    out = [f"Adaptive draft length, simulated from measured acceptance and cycle costs (adaptive_sim.py), batches {batches}.",
           f"Profiling average acceptance per token {a0:.3f}; position exponents " + ", ".join(f"{x:.2f}" for x in e[:6]),
           "Change against S3R at the same number of GPUs, positive = faster. Not measured on a GPU."]
    for n in gpus:
        t = res[res.gpus == n].pivot(index="batch", columns="arm", values="seconds")
        base = t[list(ARMS)[0]]
        out.append(f"\n{n} GPUs, {256 // n} answers each: S3R {base.mean():.1f} s")
        for a in arms:
            r = 100 * (1 - t[a] / base)
            u = pd.DataFrame(res[(res.gpus == n) & (res.arm == a)].used.to_list()).fillna(0).sum()
            share = ", ".join(f"{int(k)}: {100 * c / u.sum():.0f}%" for k, c in u.items() if c / u.sum() >= 0.005)
            out.append(f"  {a:52s} {t[a].mean():7.1f} s  {r.mean():+5.2f}%  (batches " + ", ".join(f"{x:+.1f}" for x in r)
                       + f")  cycles by draft length {share}")
    Path(sys.argv[3]).write_text("\n".join(out) + "\n")
    print("\n".join(out))
