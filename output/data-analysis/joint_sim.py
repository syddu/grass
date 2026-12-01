# Usage: PYTHONPATH=../code python joint_sim.py 1,2,4,8,16,32 0,1,2,3 results/joint_sim_r1.txt [arms] [corrected]
"""Candidate joint algorithms: which GPU an answer goes to and each GPU's draft length, from one cost
model. Simulator, measured engine costs. One R1 batch (32 prompts x 8) over N engines; rollout time is
the slowest engine.

Acceptance per answer is the one measured on the L40S (tokens per cycle of that answer in the 1-GPU
replay at draft length 6, `results/engine_timing/l40s-mg`), so only batches with such a replay can be
used. What a method may know before the rollout, one number pair per prompt: the mean length of the
prompt's answers in an independent trace (`results/lengths-est`) and their mean tokens per cycle in an
independent replay (the 4-GPU round-robin replay of the same batch).

Cost model of one GPU (`plan_seconds`): a request with length L and tokens per cycle tau(k) needs
L / tau(k) cycles of k + 2 iterations. The GPU needs as many iterations as its slowest request, or as
its memory forces (KV area / pool); every iteration costs the fixed forward time, every cycle its
query and KV work. While more than TAIL requests run the draft length is 6, below that the GPU's own.

Placements: rr (round robin, the baseline), prompt_est (longest-first on the estimated KV work, PR 6),
and placements that balance the cost model, longest-first and then swaps off the slowest GPU (`assign`):
q75_eq (the prompt's upper-quartile length in the independent trace, the same number of answers on
every GPU, draft length 6 in the model), q75_eq_k (the model with each GPU's best tail draft length),
true_k (every answer's true length and acceptance, free counts: a ceiling).
Draft: k6, rule (12:4,4:6, the common rule of the GPU runs), gpu (one tail draft length per GPU from
the cost model on the estimates), gpu_true (from the true values), online (the GPU's tail draft length
chosen again whenever a request finishes, from the running requests' own tokens per cycle so far).
"""
import dataclasses
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D)); sys.path.insert(0, str(D.parent / 'code'))
import headroom as H  # noqa: E402
from grass import joint  # noqa: E402
from grass import policies as P  # noqa: E402
from grass.joint import K_BULK, TAIL, Planner, improve, lpt, power_from_tpc  # noqa: E402
from grass.placement import place  # noqa: E402
from grass.schemas import CostModel  # noqa: E402
from grass.sim import simulate  # noqa: E402
from grass.sim.simulator import PREFILL, RUNNING  # noqa: E402

MG = D / 'results/engine_timing/l40s-mg'
ACC = H.AcceptanceModel.s3r_qwen3_1p7b()
joint.set_survival(ACC.survival)
K_TAIL = (2, 4, 6, 8)     # 8 needs spec_stride 8 in the engine (a cycle can only be shortened)
# With "corrected" as fifth argument the simulator and the cost model use joint.SHORT_DRAFT_S.
SHORT_DRAFT_S = joint.SHORT_DRAFT_S
ARMS = {  # name: (placement, draft)
    "A1 baseline":                  ("rr", "k6"),
    "draft rule alone":             ("rr", "rule"),
    "placement alone (PR 6)":       ("prompt_est", "k6"),
    "stacked (PR 6 + rule)":        ("prompt_est", "rule"),
    "steps placement alone":        ("q75_eq", "k6"),
    "J1 steps placement + rule":    ("q75_eq", "rule"),
    "planned per-GPU draft alone":  ("rr", "gpu"),
    "J2 planned joint":             ("q75_eq_k", "gpu"),
    "online draft alone":           ("rr", "online"),
    "J3 placement + online draft":  ("q75_eq_k", "online"),
    "ceiling (true values)":        ("true_k", "gpu_true"),
}


def assign(kind, n, plans, p, l, g, est_len):
    """Index arrays per GPU. Kinds: rr, prompt_est, or <estimate>[_eq][_k]: estimate one of est, q75,
    max, true (which Planner), _eq = the same number of answers on every GPU, _k = plan with each GPU's
    best tail draft length instead of 6."""
    if kind == "rr":
        return place("rr", n, p, l, g)
    if kind == "prompt_est":
        return place("prompt", n, p, l, g, prompt_estimate=dict(zip(g, est_len)))
    opts = kind.split("_")
    plan = plans[opts[0]]
    ks = K_TAIL if "k" in opts else (K_BULK,)
    cap = -(-len(l) // n) if "eq" in opts else None
    parts, t = lpt(plan, n, np.argsort(-plan.steps6, kind="stable"), ks, cap)
    parts, t = improve(plan, parts, t, ks, moves=cap is None)
    return [np.sort(np.asarray(x, dtype=np.int64)) for x in parts]


def draft_fn(kind, k_gpu, online=None):
    """``online`` = (engine, kv_budget, estimated lengths of this GPU's requests, token cap) for the
    kind "online": the GPU's tail draft length is chosen again whenever a request finishes, by the same
    cost model on what is left, with each request's own tokens per cycle so far."""
    state = {"active": -1, "k": k_gpu}

    def fn(view, starting):
        running = (view.status == RUNNING) | (view.status == PREFILL)
        active = int(running.sum())
        if kind == "k6":
            k = K_BULK
        elif kind == "rule":
            k = 4 if 4 < active <= 12 else K_BULK
        elif kind == "online" and active <= TAIL:
            if active != state["active"]:
                eng, budget, est, cap = online
                i = np.flatnonzero(running)
                gen = view.generated[i]
                left = np.where(gen < est[i], est[i] - gen, cap - gen).clip(min=1)   # past the estimate: to the cap
                tpc = np.where(view.cycles[i] > 20, gen / np.maximum(view.cycles[i], 1), np.nan)
                power = np.where(np.isnan(tpc), 1.0, power_from_tpc(np.nan_to_num(tpc, nan=5.0)))
                plan = Planner(eng, budget, view.prompt_tokens[i] + gen, left, power)
                state["k"], state["active"] = plan.best(np.arange(len(i)))[1], active
            k = state["k"]
        else:
            k = k_gpu if active <= TAIL else K_BULK
        return np.full(len(starting), k, dtype=np.int64)
    return fn


def load(b):
    fr = dict(H.regime_batches(H._STATE["df"], H.REGIMES["R1"]))[b].sort_values(["group", "sample_id"])
    p, l, g = H.batch_arrays(fr)
    est = pd.read_csv(D / f'results/lengths-est/profiling-batch{b:02d}.csv').groupby('prompt_id').length.mean()
    est_len = np.array([est[x] for x in fr['prompt_id']])
    d = json.load(open(MG / f'replay-b{b:02d}-forced-k06.json'))
    if d['requested_output_tokens'] != list(l):
        raise SystemExit(f"batch {b}: the 1-GPU replay does not match the length table")
    tpc = np.array(d['output_tokens']) / np.array(d['per_request_cycles'])
    tpc2 = np.zeros(len(l))
    for s in range(4):
        d2 = json.load(open(MG / f'replay-b{b:02d}-forced-k06-n4rr-g{s}.json'))
        tpc2[s::4] = np.array(d2['output_tokens']) / np.array(d2['per_request_cycles'])
    est_tpc = pd.Series(tpc2).groupby(g).transform("mean").to_numpy()
    e = pd.read_csv(D / f'results/lengths-est/profiling-batch{b:02d}.csv').groupby('prompt_id').length
    quant = {"q75": e.quantile(0.75), "max": e.max()}
    risk = {k: np.array([v[x] for x in fr['prompt_id']]) for k, v in quant.items()}
    return p, l, g, est_len, power_from_tpc(tpc), power_from_tpc(est_tpc), risk


def init():
    df = H.load_lengths(D / 'results/lengths')
    cost = CostModel.from_json(D / 'results/cost_model_provisional_l40s.json')
    H._init(df, cost, H.scenarios(cost, D / 'results/engine_cost_l40s.json', None), ACC)


def run(task):
    b, n, arm = task
    placement, draft = ARMS[arm]
    eng = H._STATE["scenarios"]["measured"]
    cfg = dataclasses.replace(H.sim_config("R1", eng, H._STATE["cost"], ACC), seed=b,
                              short_draft_s=SHORT_DRAFT_S if CORRECTED else ())
    Planner.short = dict(cfg.short_draft_s)
    p, l, g, est_len, power, est_power, risk = load(b)
    uniforms = np.random.default_rng(b).random((len(l), int(l.max()) + 1), dtype=np.float32)
    plan_est = Planner(eng, cfg.kv_budget, p, est_len, est_power)
    plan_true = Planner(eng, cfg.kv_budget, p, l, power)
    plans = {"est": plan_est, "true": plan_true,
             **{k: Planner(eng, cfg.kv_budget, p, v, est_power) for k, v in risk.items()}}
    times, ks, predicted = [], [], []
    for idx in assign(placement, n, plans, p, l, g, est_len):
        if len(idx) == 0:
            continue
        k_gpu = K_BULK
        if draft in ("gpu", "gpu_true", "online"):
            k_gpu = (plan_true if draft == "gpu_true" else plans["q75"]).best(idx)[1]
        base = P.make_policy("A1", len(idx))
        est_i = (risk["q75"] if draft == "online" else est_len)[idx]
        pol = P.ComposedPolicy(arm, base.admit_fn, base.pause_fn,
                               draft_fn(draft, k_gpu, (eng, cfg.kv_budget, est_i, cfg.token_cap)))
        r = simulate(p[idx], l[idx], g[idx], pol, cfg, acc_power=power[idx], uniforms=uniforms[idx])
        times.append(r.makespan_s); ks.append(k_gpu)
        predicted.append(plan_true.seconds(idx, k_gpu))
    return dict(batch=b, gpus=n, arm=arm, seconds=max(times), mean_gpu=float(np.mean(times)),
                k_tail=ks, planned_true=max(predicted), sizes=None)


CORRECTED = len(sys.argv) > 5 and sys.argv[5] == "corrected"

if __name__ == "__main__":
    gpus = [int(x) for x in sys.argv[1].split(",")]
    batches = [int(x) for x in sys.argv[2].split(",")]
    arms = sys.argv[4].split(";") if len(sys.argv) > 4 and sys.argv[4] else list(ARMS)
    tasks = [(b, n, a) for n in gpus for b in batches for a in arms]
    with ProcessPoolExecutor(4, initializer=init) as ex:
        res = pd.DataFrame(list(ex.map(run, tasks)))
    res.to_json(Path(sys.argv[3]).with_suffix(".json"), orient="records", indent=1)
    out = []
    for n in gpus:
        t = res[res.gpus == n].pivot(index="batch", columns="arm", values="seconds")
        base = t["A1 baseline"] if "A1 baseline" in t else t.iloc[:, 0]
        out.append(f"\n{n} GPU(s), {256 / n:.0f} answers each: baseline {base.mean():.1f} s")
        for a in arms:
            r = 100 * (1 - t[a] / base)
            kk = np.concatenate(res[(res.gpus == n) & (res.arm == a)].k_tail.to_list())
            out.append(f"  {a:28s} {t[a].mean():7.1f} s  {r.mean():+5.2f}%  (batches "
                       + ", ".join(f"{x:+.1f}" for x in r) + f")  tail k: " + ", ".join(f"{int(k)} on {int(c)}" for k, c in zip(*np.unique(kk, return_counts=True))))
    Path(sys.argv[3]).write_text("\n".join(out) + "\n")
    print("\n".join(out))
