import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from grass import policies as P
from grass.engine_cost import IterCost
from grass.schemas import CostModel
from grass.sim import AcceptanceModel, SimConfig, simulate

DA = Path(__file__).resolve().parents[1] / "output" / "data-analysis"
spec = importlib.util.spec_from_file_location("headroom", DA / "headroom.py")
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)

COST = CostModel(6.2e-3, 24.4e-6, 0.159e-6, True, "test", "test", "provisional L40S numbers, rounded")


def write_batches(path: Path, n_batches: int, seed: int = 0, split: str = "profiling") -> None:
    rng = np.random.default_rng(seed)
    for b in range(n_batches):
        rows = []
        for p in range(32):
            u = rng.normal(0, 0.6)
            for s in range(8):
                n = int(np.exp(5.6 + u + rng.normal(0, 0.3)))
                rows.append({"split": split, "batch_id": b, "prompt_id": p, "sample_id": s, "dataset_index": p,
                             "prompt_tokens": 60 + p, "length": min(max(n, 1), 16384),
                             "finish_reason": "length" if n >= 16384 else "stop"})
        pd.DataFrame(rows).to_csv(path / f"profiling-batch{b:02d}.csv", index=False)


def test_lower_bound_is_below_every_fixed_schedule_and_names_what_binds():
    rng = np.random.default_rng(1)
    lengths = rng.integers(50, 1500, size=40)
    prompts, groups = np.full(40, 50), np.repeat(np.arange(10), 4)
    acc = AcceptanceModel.s3r_qwen3_1p7b()
    engine = IterCost.from_cost_model(COST)
    for limit, budget, expect in ((40, 0, "critical"), (4, 0, "slots"), (40, 6000, "memory")):
        cfg = SimConfig(limit=limit, kv_budget=budget, cost=COST, acceptance=acc, token_cap=2048, engine=engine)
        for k in (0, 6):
            lb = H.lower_bound(prompts, lengths, groups, k, cfg)
            for arm in ("A3", "A4"):       # two orders at this draft length
                pol = P.make_policy(arm, 40, fixed_k=k)
                assert lb["seconds"] <= simulate(prompts, lengths, groups, pol, cfg).makespan_s * (1 + 1e-9)
            assert lb["binding"] == expect
            assert lb["variable_seconds"] > 0 and lb["iterations"] == max(lb["n_critical"], lb["n_slots"], lb["n_memory"])


def test_summary_reductions_and_g0_numbers():
    rows = []
    for batch, (a1, a8, a13, a9, a10) in enumerate([(100.0, 98.0, 90.0, 99.0, 97.0), (200.0, 190.0, 180.0, 198.0, 190.0)]):
        for arm, t in (("A1", a1), ("A8", a8), ("A13", a13), ("A9", a9), ("A10", a10)):
            rows.append({"regime": "R1", "scenario": "shared", "batch": batch, "arm": arm, "seconds": t})
        for k, t in ((0, a1 * 2), (6, a1 * 0.8), (8, a1 * 0.85)):
            rows.append({"regime": "R1", "scenario": "shared", "batch": batch, "arm": "bound", "k": k, "seconds": t})
    (e,) = H.summarise(rows)
    assert e["batches"] == 2
    assert e["arms"]["A8"]["mean_reduction_vs_A1"] == pytest.approx((0.02 + 0.05) / 2)
    assert e["arms"]["A1"]["mean_reduction_vs_A1"] == 0.0
    assert e["lower_bound_mean_seconds"] == pytest.approx(120.0)
    assert e["A1_excess_over_lower_bound"] == pytest.approx(0.25)
    assert e["share_of_excess_closed_by_A13"] == pytest.approx((10 / 20 + 20 / 40) / 2)
    assert e["premise_P0"] is True
    assert e["g0"]["per_rollout_A10_vs_per_batch_A9"] == pytest.approx((1 - 97 / 99 + 1 - 190 / 198) / 2)
    assert e["g0"]["grass_j_A12_vs_A1"] is None                 # arm not run


def test_only_profiling_batches_are_accepted(tmp_path):
    write_batches(tmp_path, 1, split="evaluation")
    with pytest.raises(SystemExit, match="profiling"):
        H.load_lengths(tmp_path)


def test_headroom_runs_end_to_end_on_a_small_regime(tmp_path):
    write_batches(tmp_path, 2)
    cost = tmp_path / "cost.json"
    cost.write_text(json.dumps({"theta0": 6.2e-3, "theta1": 24.4e-6, "theta2": 0.159e-6, "provisional": True,
                                "gpu": "test", "model": "test", "source": "test", "heldout_median_abs_rel_error": 0.0,
                                "lookup": None, "schema_version": 1}))
    out = tmp_path / "headroom.json"
    done = subprocess.run([sys.executable, str(DA / "headroom.py"), "--lengths", str(tmp_path), "--cost", str(cost),
                           "--regimes", "R3", "--scenarios", "shared", "--workers", "2", "--out", str(out)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    d = json.loads(out.read_text())
    (e,) = d["summary"]
    assert e["regime"] == "R3" and e["batches"] == 2 and e["predictor_fit"] == "held_out"
    assert set(e["arms"]) >= {"A0", "A1", "A2", "A7", "A10", "A12", "A13", "A14", "A11c", "A13b", "F1", "F2", "F2cd"}
    assert e["tuned_k"] in (2, 4, 6, 8, 10)
    a2 = [r for r in d["runs"] if r["arm"] == "A2"]
    assert len(a2) == 2 and all(r["fixed_k"] == e["tuned_k"] for r in a2)
    assert e["lower_bound_mean_seconds"] <= min(a["mean_seconds"] for name, a in e["arms"].items()
                                                if name in ("A0", "A1", "A2", "A3", "A4")) * (1 + 1e-9)
