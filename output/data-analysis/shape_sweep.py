#!/usr/bin/env python
"""How much a scheduler can gain as the shape of the workload changes (simulator, regime R1).

    python shape_sweep.py 0,1,2,3,4 s100,s75,s50,s37,s25,thin2,thin4 > results/shape_sweep_r1.txt

The lengths are those of the profiling batches under the 16,384-token cap, reshaped and then capped
at 8,192, with the engine, pool and limit of R1 (128 active, 300K KV tokens, measured L40S costs):
  sNN    every length multiplied by NN/100. s100 is R1 itself; s50 has the 16K tail at the 8K cap.
  thinN  every length divided by 4, except the N longest prompt groups, which keep their length.
Per shape: share of rollouts at the cap, mean length, baseline A1 (seconds, pauses, which lower
bound binds, excess over it), and the reduction against A1 (mean and range over the batches) of
  F2, F2a   one waiting order for queued and paused requests, group-blind and group-aware length
            model fitted on the other batches of the same shape
  F2s       the same with Seer's estimate
  F2c       the same with the true lengths, longest first
  A1+step, F2c+step   with all speculation cycles in step (SimConfig.align_cycles)
"""
import collections
import dataclasses
import sys
import numpy as np
from pathlib import Path
from multiprocessing import Pool
import headroom as H
from grass import policies as P
from grass.engine_cost import IterCost
from grass.schemas import CostModel
from grass.sim import AcceptanceModel, simulate
from grass.workload import REGIMES, regime_batches

R = str(Path(__file__).resolve().parent / 'results') + '/'
CAP = 8192
def init():
    H._STATE.update(df=H.load_lengths(Path(R + 'lengths')), cost=CostModel.from_json(R + 'cost_model_provisional_l40s.json'),
                    acceptance=AcceptanceModel.s3r_qwen3_1p7b(),
                    scenarios={'measured': IterCost.from_fit_json(R + 'engine_cost_l40s.json')})
def shaped(b, shape):
    frame = dict(regime_batches(H._STATE['df'], REGIMES['R1-16K']))[b]
    prompts, l16, groups = H.batch_arrays(frame)
    if shape.startswith('s'):
        s = float(shape[1:]) / 100
        lengths = np.minimum(np.maximum((l16 * s).astype(np.int64), 16), CAP)
    else:   # thinN: everything at a quarter length, the N longest groups at full length
        n = int(shape[4:])
        lengths = np.maximum((l16 * 0.25).astype(np.int64), 16)
        order = np.argsort([-l16[groups == g].mean() for g in np.unique(groups)])[:n]
        keep = np.isin(groups, np.unique(groups)[order])
        lengths[keep] = np.minimum(l16[keep], CAP)
    return prompts, lengths, groups
def one(task):
    b, shape, arm = task
    eng = H._STATE['scenarios']['measured']; acc = H._STATE['acceptance']
    cfg = H.sim_config('R1', eng, H._STATE['cost'], acc)
    prompts, lengths, groups = shaped(b, shape)
    if arm == 'LB':
        lb = H.lower_bound(prompts, lengths, groups, 6, cfg)
        return (b, shape, arm, lb['seconds'], lb['binding'], float((lengths >= CAP).mean()), float(lengths.mean()))
    al = arm.endswith('+step'); kind = arm.replace('+step', '')
    cfg = dataclasses.replace(cfg, align_cycles=al)
    if kind in ('F2', 'F2a'):
        from grass.predictors import CensoredPredictor, fit_length_model
        mats = [shaped(j, shape)[1].reshape(32, 8) for j in range(10) if j != b]
        model = fit_length_model(np.concatenate(mats), CAP, f'{shape} without {b}')
        pred = CensoredPredictor(model, group_aware=(kind == 'F2a'))
        rem = P.remaining_tokens(pred)
        pol = P.ComposedPolicy(arm, P.make_admit_stratified(4, pred), P.pause_smallest_kv, P.make_fixed_k(6),
                               P.make_restore_longest(rem), P.make_admit_first_longest(rem))
    elif kind == 'A1':
        pol = P.make_policy('A1', len(lengths), tuned_k=6, true_lengths=lengths, engine_cost=eng, survival=acc.survival)
    else:
        pred, strat = (P.Clairvoyant(lengths), 0) if kind == 'F2c' else (P.SeerMax(), 4)
        rem = P.remaining_tokens(pred)
        pol = P.ComposedPolicy(arm, P.make_admit_stratified(strat, pred), P.pause_smallest_kv, P.make_fixed_k(6),
                               P.make_restore_longest(rem), P.make_admit_first_longest(rem))
    r = simulate(prompts, lengths, groups, pol, cfg)
    return (b, shape, arm, r.makespan_s, r.offloads, 0.0, 0.0)
if __name__ == '__main__':
    batches = [int(b) for b in sys.argv[1].split(',')]; shapes = sys.argv[2].split(','); arms = ['LB', 'A1', 'F2', 'F2a', 'F2s', 'F2c', 'A1+step', 'F2c+step']
    with Pool(4, initializer=init) as p:
        res = p.map(one, [(b, s, a) for s in shapes for b in batches for a in arms], chunksize=1)
    agg = collections.defaultdict(dict)
    for b, s, a, t, x, capshare, mean in res: agg[(s, a)][b] = (t, x, capshare, mean)
    for s in shapes:
        a1 = agg[(s, 'A1')]; lb = agg[(s, 'LB')]
        line = f"{s:7s} at cap {100*np.mean([v[2] for v in lb.values()]):4.1f}%  mean len {np.mean([v[3] for v in lb.values()]):6.0f}  A1 {np.mean([v[0] for v in a1.values()]):6.1f} s  offloads {np.mean([v[1] for v in a1.values()]):5.0f}  bound {collections.Counter(v[1] for v in lb.values()).most_common(1)[0][0]:8s}  A1 above LB {100*np.mean([a1[b][0]/lb[b][0]-1 for b in batches]):+5.1f}%"
        for a in arms[2:]:
            red = [1 - agg[(s, a)][b][0] / a1[b][0] for b in batches]
            line += f"  {a} {100*np.mean(red):+5.1f}% ({100*min(red):+.1f} to {100*max(red):+.1f})"
        print(line, flush=True)
