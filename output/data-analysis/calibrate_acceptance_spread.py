#!/usr/bin/env python
"""Which per-request acceptance spread (SimConfig.acceptance_spread) reproduces the L40S grid runs.

    PYTHONPATH=../code python calibrate_acceptance_spread.py > results/acceptance_spread_calibration.txt

Simulates the greedy grid runs at draft length 6 (16, 64, 128 requests, as in predict_step.py) for a
few spreads, three seeds each, and prints time, iterations and last-over-median finish iteration next
to the measured values (measured finish ratios are at 64-iteration resolution, from
acceptance_spread.py). Then the replay of profiling batch 0 with and without the spread, mixed and in
step. Group share 0 throughout: it is not measured yet.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from grass import policies as P
from grass.engine_cost import IterCost
from grass.schemas import CostModel
from grass.sim import AcceptanceModel, SimConfig, simulate
from profile_engine import grid_tokens

HERE = Path(__file__).resolve().parent
MEASURED = {16: (105.6, 12208, 1.132), 64: (71.4, 6025, 1.230), 128: (39.2, 2633, 1.175)}
SPREADS = (0.0, 0.2, 0.25, 0.3)


def main() -> None:
    df = pd.read_csv(HERE / "results/lengths/profiling-batch00.csv")
    df = df[df.batch_id == 0].sort_values(["prompt_id", "sample_id"])
    per_prompt = df.groupby("prompt_id")["prompt_tokens"].first().to_numpy()
    base = dict(cost=CostModel.from_json(HERE / "results/cost_model_provisional_l40s.json"),
                acceptance=AcceptanceModel.s3r_qwen3_1p7b(), token_cap=8192,
                engine=IterCost.from_fit_json(HERE / "results/engine_cost_l40s.json"))
    pol = lambda: P.ComposedPolicy("engine-k6", P.admit_group_order, P.pause_smallest_kv, P.make_fixed_k(6))
    print("Grid, greedy phases, k=6: simulated (measured); mean of 3 seeds")
    for b in (16, 64, 128):
        prompts = np.array([per_prompt[r % 32] for r in range(b)])
        T = grid_tokens(b, int(prompts.max()), 250_000)
        for sig in SPREADS:
            rs = []
            for seed in range(3):
                r = simulate(prompts, np.full(b, T), np.arange(b) % 32, pol(),
                             SimConfig(limit=b, kv_budget=0, acceptance_spread=sig, seed=seed, **base))
                f = r.finish_iteration.astype(float)
                rs.append((r.makespan_s, r.iterations, f.max() / np.median(f)))
            m = np.mean(rs, axis=0)
            t, it, fr = MEASURED[b]
            print(f"  {b:3d} requests, spread {sig:.2f}: {m[0]:6.1f} s ({t}), {m[1]:6.0f} it ({it}), "
                  f"last/median finish {m[2]:.3f} ({fr})", flush=True)
    print("Replay of batch 0, forced lengths, limit 128, L40S KV pool, k=6, seed 0")
    for sig in (0.0, 0.25):
        for label, kw in (("mixed", {}), ("in step", {"align_cycles": True})):
            r = simulate(df.prompt_tokens.to_numpy(), df.length.clip(upper=8192).to_numpy(), df.prompt_id.to_numpy(),
                         pol(), SimConfig(limit=128, kv_budget=295 * 1024, acceptance_spread=sig, **base, **kw))
            print(f"  spread {sig:.2f}, {label:7s}: {r.makespan_s:6.1f} s, {r.iterations} it", flush=True)


if __name__ == "__main__":
    main()
