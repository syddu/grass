# Usage: python placement_sim.py 2,4 10 results/placement_r1.txt [A1,A9]  (GPU counts, batches, output file, arms)
"""Which request goes to which GPU. One R1 batch (32 prompts x 8) over N engines, each one L40S pool
running the baseline scheduler (A1). Rollout time = slowest engine. Assignments:
  round robin     submission order dealt out (what verl's least-requests balancer does, about)
  groups whole    all 8 answers of a prompt on one engine, prompts dealt out in order
  prompt estimate longest-first balancing on the prompt's mean length (an ideal per-prompt predictor,
                  e.g. from earlier epochs: it knows the prompt, not the individual answer)
  true lengths    longest-first balancing on each answer's own length (ceiling)
Work of a request for balancing: KV-token-iterations, prompt*L + L^2/2, plus L/8 so the longest
answers are spread when memory does not bind."""
import sys, dataclasses
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
D = Path(__file__).resolve().parent; sys.path.insert(0, str(D)); sys.path.insert(0, str(D.parent / 'code'))
import headroom as H
from grass.sim import simulate
from grass.schemas import CostModel

from grass.placement import place

def assignment(kind, prompts, lengths, groups, n, batch=0):
    if kind == "groups_est2":
        # whole prompts balanced on a noisy per-prompt estimate: the mean of 2 of its 8 answers, drawn
        # at random (seeded per batch), as a small sample from an earlier epoch would give
        rng = np.random.default_rng(1000 + batch)
        est = {g: float(rng.choice(lengths[groups == g], 2, replace=False).mean()) for g in np.unique(groups)}
        return place("groups_bal", n, prompts, lengths, groups, prompt_estimate=est)
    return place(kind, n, prompts, lengths, groups)

KINDS = ["contig", "rr", "groups", "groups_bal", "groups_est2", "prompt", "true"]
ARMS = sys.argv[4].split(",") if len(sys.argv) > 4 else ["A1"]

def run(task):
    batch, n, kind, arm = task
    engine = H._STATE["scenarios"]["measured"]
    cfg = H.sim_config("R1", engine, H._STATE["cost"], H._STATE["acceptance"])
    frame = dict(H.regime_batches(H._STATE["df"], H.REGIMES["R1"]))[batch]
    prompts, lengths, groups = H.batch_arrays(frame)
    times = []
    for idx in assignment(kind, prompts, lengths, groups, n, batch):
        pol, _ = H.build_policy(arm, "R1", batch, lengths[idx], engine, H._STATE["acceptance"], 6, None)
        times.append(simulate(prompts[idx], lengths[idx], groups[idx], pol, cfg).makespan_s)
    return batch, n, kind, arm, max(times), min(times)

def init():
    df = H.load_lengths(D / 'results/lengths')
    cost = CostModel.from_json(D / 'results/cost_model_provisional_l40s.json')
    H._init(df, cost, H.scenarios(cost, D / 'results/engine_cost_l40s.json', None), H.AcceptanceModel.s3r_qwen3_1p7b())

if __name__ == "__main__":
    gpus = [int(x) for x in sys.argv[1].split(",")]
    batches = range(int(sys.argv[2]))
    tasks = [(b, n, k, a) for n in gpus for b in batches for k in KINDS for a in ARMS]
    with ProcessPoolExecutor(4, initializer=init) as ex:
        res = list(ex.map(run, tasks))
    t = {(b, n, k, a): (mx, mn) for b, n, k, a, mx, mn in res}

    out = []
    for n in gpus:
        base = [t[(b, n, "rr", "A1")][0] for b in batches]
        out.append(f"\n{n} GPUs: rr + baseline {np.mean(base):.1f} s (fastest GPU done at {np.mean([t[(b, n, 'rr', 'A1')][1] for b in batches]):.1f} s)")
        for a in ARMS:
            for k in KINDS:
                red = [1 - t[(b, n, k, a)][0] / t[(b, n, "rr", "A1")][0] for b in batches]   # always against rr + A1
                out.append(f"  {a:4s} {k:16s} {np.mean([t[(b, n, k, a)][0] for b in batches]):7.1f} s  {100*np.mean(red):+5.2f}%  (batches {100*min(red):+.2f} to {100*max(red):+.2f}); fastest GPU {np.mean([t[(b, n, k, a)][1] for b in batches]):.1f} s")
    print("\n".join(out))
    Path(sys.argv[3]).write_text("\n".join(out) + "\n")
