import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from grass import joint_adaptive as ja
from grass.placement import place

DA = Path(__file__).resolve().parents[1] / "output" / "data-analysis"
COST = {"model": {"forwards": 6.18e-3, "q": 1.33e-5, "kv": 1.487e-7, "qkv": 1.2e-8}, "plain_measured": True}
UNMEASURED = {**COST, "plain_measured": False}


def batch(seed=0, prompts=32, answers=8):
    rng = np.random.default_rng(seed)
    length = np.repeat(rng.integers(800, 8193, prompts), answers).astype(float)
    a = np.repeat(rng.uniform(0.86, 0.97, prompts), answers)
    return np.full(prompts * answers, 150.0), length, a


def test_acceptance_round_trip():
    a = np.array([0.5, 0.8, 0.93, 0.99])
    tpr = sum(a ** j for j in range(7))
    assert np.allclose(ja.acceptance_from_tokens_per_round(tpr), a, atol=1e-6)


def engine_controller():
    """The engine's controller, when a checkout with it is at hand (GRASS_ENGINE_SRC or the submodule)."""
    for root in (os.environ.get("GRASS_ENGINE_SRC", ""), str(Path(__file__).resolve().parents[1] / "output/code/SparseSpec")):
        f = Path(root) / "serve" / "scheduler" / "adaptive_draft.py" if root else None
        if f and f.exists() and "explore_rate" in f.read_text():
            spec = importlib.util.spec_from_file_location("adaptive_draft", f)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    return None


@pytest.mark.parametrize("cost", [COST, UNMEASURED])
def test_choice_is_the_engine_controllers(cost):
    mod = engine_controller()
    if mod is None:
        pytest.skip("no engine checkout with adaptive draft length")
    rng = np.random.default_rng(1)
    sc = ja.StepCost(cost, min_budget=192, budget_ratio=0.05)
    for _ in range(2000):
        n, ctx, a = int(rng.integers(1, 130)), float(rng.integers(50, 8400)), float(rng.uniform(0.6, 0.995))
        c = mod.Controller(8, k_min=2, k_max=8, plain=True, cost=cost, min_budget=192, budget_ratio=0.05,
                           explore_rate=0)
        c.run_accepted, c.run_rejected = a, 1 - a           # the GPU's average acceptance is a
        req = SimpleNamespace(grass_acc=0.0, grass_rej=0.0)
        j, tok, ps, wk = ja.choose(sc, np.array([a]), np.array([ctx]), n)
        assert ja.KS[int(j[0])] == c.choose(req, n, ctx), (n, ctx, a)


def test_prediction_follows_acceptance_and_load():
    sc = ja.StepCost(COST)
    p, L = np.full(2, 150.0), np.full(2, 6000.0)
    P, W = ja.predict(sc, p, L, np.array([0.97, 0.85]), per_gpu=64)
    assert P[1] > P[0]                                       # lower acceptance: more passes for the same length
    P1, _ = ja.predict(sc, p, L, np.array([0.93, 0.93]), per_gpu=1)
    assert np.allclose(P1, L, rtol=0.02)                     # alone on a GPU: almost all direct decoding, one token per pass
    with pytest.raises(ValueError):
        ja.predict(sc, p, np.array([0.0, 10.0]), np.array([0.9, 0.9]), per_gpu=2)


@pytest.mark.parametrize("n", [2, 8, 16, 32])
def test_plan_splits_the_batch_evenly_and_beats_dealing_in_turn(n):
    p, L, a = batch()
    parts, secs = ja.plan(COST, n, p, L, a)
    assert sorted(int(i) for x in parts for i in x) == list(range(len(L)))
    assert {len(x) for x in parts} == {len(L) // n}
    sc = ja.StepCost(COST)
    P, W = ja.predict(sc, p, L, a, per_gpu=len(L) / n)
    assert np.allclose(secs, [ja.seconds(sc.fixed, P, W, x) for x in parts])
    rr = place("rr", n, p, L, np.repeat(np.arange(32), 8))
    assert max(secs) <= max(ja.seconds(sc.fixed, P, W, x) for x in rr) + 1e-9


def load_pe():
    spec = importlib.util.spec_from_file_location("profile_engine", DA / "profile_engine.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pe_args(tmp_path, **kw):
    base = dict(kind="replay", mode="pillar", stride=8, batch=128, tokens=0, batch_id=0, lengths="forced",
                kv_token_budget=250_000, prompts=DA / "prompts", placement="joint_adapt", shards=16, shard=0,
                length_table=DA / "results" / "lengths" / "profiling-batch00.csv", results=tmp_path,
                estimate_table=str(DA / "results" / "lengths-est" / "profiling-batch00.csv"),
                acceptance_table=str(DA / "results" / "acceptance-est" / "profiling-batch00.csv"),
                adaptive_cost="", draft_rule="")
    return SimpleNamespace(**{**base, **kw})


def test_replay_shares_come_from_one_plan(tmp_path):
    PE = load_pe()
    rows = PE.load_lengths(pe_args(tmp_path).length_table, 0)
    by_prompt = {int(r["prompt_id"]): int(r["prompt_tokens"]) for r in rows}
    text_to_pid = {p["prompt_text"]: p["prompt_id"] for p in PE.load_prompts(DA / "prompts" / "profiling.jsonl", 0)}
    render = lambda text: [0] * by_prompt[text_to_pid[text]]
    c1, c2 = tmp_path / "c1.json", tmp_path / "c2.json"
    c1.write_text(json.dumps(UNMEASURED)); c2.write_text(json.dumps(COST))
    # the first run makes the plan with the costs it has; later runs with other cost files keep it
    shares = [PE.build_requests(pe_args(tmp_path, shard=g, adaptive_cost=str(c1 if g == 0 else c2)), render)
              for g in range(16)]
    assert sum(len(s) for s, _ in shares) == 256
    assert sorted(x[1] for s, _ in shares for x in s) == sorted(min(int(r["length"]), 8192) for r in rows)
    info = shares[5][1]
    assert info["joint_fallback"] == "" and info["joint_plan_cost_measured"] is False
    assert info["joint_predicted_rollout_seconds"] >= info["joint_predicted_seconds"] > 0
    plan = json.loads((tmp_path / "plan-b00-n16-joint_adapt.json").read_text())
    assert plan["cost_file"] == str(c1) and len(plan["parts"]) == 16
    assert len({PE.run_name(pe_args(tmp_path, shard=g, adaptive="2-8+plain", run_tag="x", subset="")) for g in range(16)}) == 16


def test_fallbacks(tmp_path):
    PE = load_pe()
    rows = PE.load_lengths(pe_args(tmp_path).length_table, 0)
    by_prompt = {int(r["prompt_id"]): int(r["prompt_tokens"]) for r in rows}
    text_to_pid = {p["prompt_text"]: p["prompt_id"] for p in PE.load_prompts(DA / "prompts" / "profiling.jsonl", 0)}
    render = lambda text: [0] * by_prompt[text_to_pid[text]]
    # no step costs: the placement of group-aware scheduling
    a = tmp_path / "a"
    got = [PE.build_requests(pe_args(a, shard=g), render) for g in range(16)]
    want = [PE.build_requests(pe_args(a, shard=g, placement="prompt_est"), render) for g in range(16)]
    assert [x[0] for x in got] == [x[0] for x in want] and "no step costs" in got[0][1]["joint_fallback"]
    # no acceptance estimate, 4 GPUs: whole prompts as group-aware scheduling does below 8 GPUs
    b = tmp_path / "b"; b.mkdir()
    (b / "c.json").write_text(json.dumps(COST))
    got = [PE.build_requests(pe_args(b, shards=4, shard=g, adaptive_cost=str(b / "c.json"), acceptance_table=""), render)
           for g in range(4)]
    want = [PE.build_requests(pe_args(b, shards=4, shard=g, placement="groups_est"), render) for g in range(4)]
    assert [x[0] for x in got] == [x[0] for x in want] and "no acceptance" in got[0][1]["joint_fallback"]
    # no length estimate: dealt in turn
    c = tmp_path / "c"
    got = [PE.build_requests(pe_args(c, shards=4, shard=g, estimate_table=""), render) for g in range(4)]
    want = [PE.build_requests(pe_args(c, shards=4, shard=g, placement="rr"), render) for g in range(4)]
    assert [x[0] for x in got] == [x[0] for x in want] and "S3R" in got[0][1]["joint_fallback"]
