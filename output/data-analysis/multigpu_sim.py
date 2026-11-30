# Usage: python multigpu_sim.py 1,2,4 10 results/multigpu_r1.txt   (GPU counts, batches, output file)
"""One R1 rollout batch (32 prompts x 8) split over N GPUs, each one engine with an L40S pool.
Requests go round-robin in submission order (siblings adjacent, as verl submits them; its least-
requests balancer spreads them about evenly). Rollout time = slowest GPU. Simulator, measured costs."""
import sys, dataclasses, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
D = Path(__file__).resolve().parent; sys.path.insert(0, str(D)); sys.path.insert(0, str(D.parent / 'code'))
import headroom as H
from grass.sim import simulate
from grass.schemas import CostModel

ARMS = {  # name: (headroom arm, sim options)
    "A1 baseline":               ("A1", {}),
    "A1 + in step below 16":     ("A1", {"align_below": 16}),
    "A1 + in step always":       ("A1", {"align_cycles": True}),
    "A9 draft length per batch": ("A9", {}),
    "A10 draft length per req":  ("A10", {}),
    "A10 + in step below 16":    ("A10", {"align_below": 16}),
    "F2 shared queue":           ("F2", {}),
    "F2d + in step below 16":    ("F2d", {"align_below": 16}),
}

def run(task):
    batch, n_gpu, name = task
    arm, opts = ARMS[name]
    engine = H._STATE["scenarios"]["measured"]
    cfg = H.sim_config("R1", engine, H._STATE["cost"], H._STATE["acceptance"])
    cfg = dataclasses.replace(cfg, **opts)
    frame = dict(H.regime_batches(H._STATE["df"], H.REGIMES["R1"]))[batch]
    prompts, lengths, groups = H.batch_arrays(frame)
    times = []
    for g in range(n_gpu):
        idx = np.arange(len(lengths))[g::n_gpu]
        pol, _ = H.build_policy(arm, "R1", batch, lengths[idx], engine, H._STATE["acceptance"], 6, None)
        r = simulate(prompts[idx], lengths[idx], groups[idx], pol, cfg)
        times.append(r.makespan_s)
    return batch, n_gpu, name, max(times), float(np.mean(times))

def init():
    df = H.load_lengths(D / 'results/lengths')
    cost = CostModel.from_json(D / 'results/cost_model_provisional_l40s.json')
    H._init(df, cost, H.scenarios(cost, D / 'results/engine_cost_l40s.json', None), H.AcceptanceModel.s3r_qwen3_1p7b())

if __name__ == "__main__":
    gpus = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1, 2, 4, 8]
    batches = range(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    tasks = [(b, n, a) for n in gpus for b in batches for a in ARMS]
    with ProcessPoolExecutor(4, initializer=init) as ex:
        res = list(ex.map(run, tasks))
    t = {(b, n, a): (mx, mean) for b, n, a, mx, mean in res}
    out = []
    for n in gpus:
        base = [t[(b, n, "A1 baseline")][0] for b in batches]
        bal = [t[(b, n, "A1 baseline")][1] / t[(b, n, "A1 baseline")][0] for b in batches]
        out.append(f"\n{n} GPU(s): baseline {np.mean(base):.1f} s; average GPU busy {100*np.mean(bal):.0f}% of the rollout")
        for a in ARMS:
            red = [1 - t[(b, n, a)][0] / t[(b, n, "A1 baseline")][0] for b in batches]
            out.append(f"  {a:28s} {np.mean([t[(b, n, a)][0] for b in batches]):7.1f} s  {100*np.mean(red):+5.2f}%  (batches {100*min(red):+.2f} to {100*max(red):+.2f})")
    print("\n".join(out))
    Path(sys.argv[3] if len(sys.argv) > 3 else 'multigpu.txt').write_text("\n".join(out) + "\n")
