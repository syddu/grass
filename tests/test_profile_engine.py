"""The parts of profile_engine.py and fit_engine_cost.py that run without a GPU or the engine."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from grass import engine_log as EL
from test_engine_log import synthetic_log

DA = Path(__file__).resolve().parents[1] / "output" / "data-analysis"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, DA / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PE = load("profile_engine")


def args(**kw):
    base = dict(kind="grid", mode="pillar", stride=6, batch=32, tokens=0, batch_id=0, lengths="forced",
                kv_token_budget=250_000, prompts=DA / "prompts",
                length_table=DA / "results" / "lengths" / "profiling-batch00.csv")
    return SimpleNamespace(**{**base, **kw})


def fake_render(text: str) -> list[int]:
    return list(range(100 + len(text) % 7))


def test_run_names_are_distinct_and_sortable():
    assert PE.run_name(args()) == "grid-b032-k06"
    assert PE.run_name(args(mode="full", stride=0, batch=1)) == "grid-b001-full"
    assert PE.run_name(args(tokens=512, batch=16)) == "grid-b016-k06-t512"
    assert PE.run_name(args(kind="replay", batch=128)) == "replay-b00-forced-k06"
    assert PE.run_name(args(kind="replay", mode="full", lengths="natural")) == "replay-b00-natural-full"
    # the engine's default phase assignment keeps the old names; another one is part of the name,
    # except for plain decoding, which has no phases
    assert PE.run_name(args(batch_policy="greedy")) == "grid-b032-k06"
    assert PE.run_name(args(batch_policy="naive", batch=128)) == "grid-b128-k06-naive"
    assert PE.run_name(args(kind="replay", batch_policy="naive")) == "replay-b00-forced-k06-naive"
    assert PE.run_name(args(kind="replay", batch_policy="step")) == "replay-b00-forced-k06-step"
    assert PE.run_name(args(mode="full", stride=0, batch_policy="naive")) == "grid-b032-full"


def test_grid_tokens_keep_all_contexts_inside_the_budget():
    assert PE.grid_tokens(1, 300, 250_000) == 8192
    for b in (32, 48, 64, 96, 128):
        n = PE.grid_tokens(b, 300, 250_000)
        assert 0 < n <= 8192 and b * (300 + n + 16) <= 250_000 < b * (300 + n + 16) + b
    assert PE.grid_tokens(128, 300, 950_000) == 950_000 // 128 - 316


def test_grid_requests_cycle_through_the_batch_prompts():
    reqs, info = PE.build_requests(args(batch=48), fake_render)
    assert len(reqs) == 48 and reqs[32][0] == reqs[0][0]
    assert {n for _, n in reqs} == {info["tokens_per_request"]}
    assert 48 * (max(len(i) for i, _ in reqs) + info["tokens_per_request"] + 16) <= 250_000
    reqs, info = PE.build_requests(args(batch=16, tokens=512), fake_render)
    assert info["tokens_per_request"] == 512
    with pytest.raises(ValueError, match="fit at batch size"):
        PE.build_requests(args(batch=128, kv_token_budget=40_000), fake_render)


def test_replay_requests_follow_the_length_table():
    rows = PE.load_lengths(args().length_table, 0)
    assert len(rows) == 256 and (rows[9]["prompt_id"], rows[9]["sample_id"]) == ("1", "1")
    by_prompt = {int(r["prompt_id"]): int(r["prompt_tokens"]) for r in rows}

    prompts = PE.load_prompts(DA / "prompts" / "profiling.jsonl", 0)
    text_to_pid = {p["prompt_text"]: p["prompt_id"] for p in prompts}

    def render(text):   # a renderer that agrees with the prompt lengths recorded in the trace
        return [0] * by_prompt[text_to_pid[text]]

    forced, info = PE.build_requests(args(kind="replay", batch=128), render)
    lengths = [min(int(r["length"]), 8192) for r in rows]
    assert [n for _, n in forced] == lengths == info["trace_lengths_under_cap"]
    assert max(lengths) == 8192 and [len(i) for i, _ in forced] == [by_prompt[int(r["prompt_id"])] for r in rows]
    natural, _ = PE.build_requests(args(kind="replay", batch=128, lengths="natural"), render)
    assert {n for _, n in natural} == {8192}
    with pytest.raises(ValueError, match="different length"):
        PE.build_requests(args(kind="replay", batch=128), fake_render)
    with pytest.raises(ValueError):
        PE.load_lengths(args().length_table, 3)   # only batch 0 is in this table


def test_first_stop():
    assert PE.first_stop([5, 6, 9, 7, 9], {9}) == 3
    assert PE.first_stop([5, 6], {9}) is None


def write_log(path: Path, cols: dict, meta: dict) -> None:
    names = list(cols)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, rows=np.column_stack([cols[n] for n in names]), columns=np.array(names),
                        meta=np.array(json.dumps(meta)))


def test_reduce_only_rebuilds_the_table(tmp_path):
    cols, meta = synthetic_log(n_req=16, iters=400, k=6, move_every=60)
    write_log(tmp_path / "scratch" / "grid-b016-k06" / "iter_log.npz", cols, meta)
    cmd = [sys.executable, str(DA / "profile_engine.py"), "grid", "--mode", "pillar", "--stride", "6", "--batch", "16",
           "--scratch", str(tmp_path / "scratch"), "--results", str(tmp_path / "res"), "--gpu", "toy", "--reduce-only"]
    out = subprocess.run(cmd, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    summary = json.loads((tmp_path / "res" / "grid-b016-k06.json").read_text())
    assert summary["iterations"] == 400 and summary["windows"] == 7
    assert summary["padding_check"]["iterations_differing"] == 0 and summary["kv_capacity_tokens"] == 1_000_000
    head = (tmp_path / "res" / "grid-b016-k06.csv").read_text().splitlines()[0].split(",")
    assert head[:7] == ["run", "gpu", "kind", "mode", "stride", "batch", "async_cpu"] and head[7:] == EL.WINDOW_COLUMNS


def test_fit_script_end_to_end(tmp_path):
    res = tmp_path / "res"
    for b in (1, 4, 16, 32, 48, 96, 128):
        for k in (0, 2, 6, 10):
            cols, meta = synthetic_log(n_req=b, iters=700, k=k, seed=b + k)
            name = f"grid-b{b:03d}-" + ("full" if k == 0 else f"k{k:02d}")
            EL.write_csv(res / f"{name}.csv", EL.windows(cols, meta), {
                "run": name, "gpu": "toy", "kind": "grid", "mode": "full" if k == 0 else "pillar", "stride": k,
                "batch": b, "async_cpu": 1})
    cols, meta = synthetic_log(n_req=100, iters=900, k=6, move_every=30, seed=3)
    EL.write_csv(res / "replay-b00-forced-k06.csv", EL.windows(cols, meta), {
        "run": "replay-b00-forced-k06", "gpu": "toy", "kind": "replay", "mode": "pillar", "stride": 6, "batch": 128,
        "async_cpu": 1})
    cols, meta = synthetic_log(n_req=16, iters=300, k=6)    # a shakedown run: must be ignored
    EL.write_csv(res / "grid-b016-k06-t512.csv", EL.windows(cols, meta), {
        "run": "grid-b016-k06-t512", "gpu": "toy", "kind": "grid", "mode": "pillar", "stride": 6, "batch": 16,
        "async_cpu": 1})
    out = subprocess.run([sys.executable, str(DA / "fit_engine_cost.py"), str(res), "--gpu", "toy",
                          "--out", str(tmp_path / "cost.json")], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    d = json.loads((tmp_path / "cost.json").read_text())
    assert len(d["runs"]) == 29 and "grid-b016-k06-t512" not in d["runs"]
    assert d["grid"]["coef"]["moved"] == 0                       # nothing is moved in the grid runs
    assert d["all"]["coef"]["moved"] == pytest.approx(9e-6, rel=0.02)
    replay = [r for r in d["grid"]["per_run"] if r["kind"] == "replay"][0]
    assert replay["rel_error"] < -0.001                          # the grid fit misses the cost of moving KV
    replay_all = [r for r in d["all"]["per_run"] if r["kind"] == "replay"][0]
    assert abs(replay_all["rel_error"]) < 1e-3
    assert "not in this fit" in out.stdout and "held-out median error on grid runs" in out.stdout


def test_spec_record_per_request_arrays():
    outs = [
        {"spec_drafted": [6, 6, 3], "spec_accepted": [6, 2, 3], "spec_verify_iter": [8, 16, 24], "done_iter": 26},
        {"spec_drafted": [6], "spec_accepted": [0], "spec_verify_iter": [10], "done_iter": 12},
    ]
    summary, arrays = PE.spec_record(outs)
    assert summary["per_request_cycles"] == [3, 1]
    assert summary["per_request_drafted"] == [15, 6]
    assert summary["per_request_accepted"] == [11, 0]
    assert summary["per_request_first_verify_iter"] == [8, 10]
    assert summary["per_request_done_iter"] == [26, 12]
    assert arrays["indptr"].tolist() == [0, 3, 4]
    assert arrays["accepted"].tolist() == [6, 2, 3, 0]
    assert arrays["verify_gap"].tolist() == [8, 8, 8, 10]


def test_spec_record_absent_without_engine_counters():
    assert PE.spec_record([{"len_output": 5}]) == ({}, {})
    assert PE.spec_record([{"spec_drafted": [], "spec_accepted": [], "spec_verify_iter": []}]) == ({}, {})


def test_step_graph_sizes_cover_the_verify_pass_in_step():
    assert PE.step_graph_sizes(128, 6) == "704,768,832,896"
    assert PE.step_graph_sizes(64, 6) == ""          # 448 tokens, captured already
    assert PE.step_graph_sizes(100, 6) == "704"


def test_replay_shares_cover_the_batch_once():
    rows = PE.load_lengths(args().length_table, 0)
    by_prompt = {int(r["prompt_id"]): int(r["prompt_tokens"]) for r in rows}
    text_to_pid = {p["prompt_text"]: p["prompt_id"] for p in PE.load_prompts(DA / "prompts" / "profiling.jsonl", 0)}
    render = lambda text: [0] * by_prompt[text_to_pid[text]]
    full, _ = PE.build_requests(args(kind="replay", batch=128), render)
    for placement in ("rr", "groups", "prompt", "true"):
        for n in (2, 4):
            shares = [PE.build_requests(args(kind="replay", batch=128, shards=n, shard=g, placement=placement), render)[0]
                      for g in range(n)]
            assert sum(len(s) for s in shares) == 256
            assert sorted(x[1] for s in shares for x in s) == sorted(x[1] for x in full)
            names = {PE.run_name(args(kind="replay", shards=n, shard=g, placement=placement, subset="")) for g in range(n)}
            assert len(names) == n
    with pytest.raises(ValueError):
        PE.build_requests(args(kind="replay", batch=128, shards=2, shard=2, placement="rr"), render)
    # groups_est: whole prompts, balanced on an estimate table (here the same table, so it equals groups_bal)
    est = [PE.build_requests(args(kind="replay", batch=128, shards=4, shard=g, placement="groups_est",
                                  estimate_table=str(args().length_table)), render) for g in range(4)]
    bal = [PE.build_requests(args(kind="replay", batch=128, shards=4, shard=g, placement="groups_bal"), render)
           for g in range(4)]
    assert [x[0] for x in est] == [x[0] for x in bal] and "placement_seconds" in est[0][1]
    with pytest.raises(ValueError, match="estimate-table"):
        PE.build_requests(args(kind="replay", batch=128, shards=2, shard=0, placement="groups_est"), render)
    # prompt_est: single answers spread longest-first on the estimate table (same table: equals prompt)
    pe = [PE.build_requests(args(kind="replay", batch=128, shards=16, shard=g, placement="prompt_est",
                                 estimate_table=str(args().length_table)), render) for g in range(16)]
    pr = [PE.build_requests(args(kind="replay", batch=128, shards=16, shard=g, placement="prompt"), render)
          for g in range(16)]
    assert [x[0] for x in pe] == [x[0] for x in pr]


def joint_args(**kw):
    base = dict(kind="replay", batch=128, placement="joint_est", draft_rule="joint",
                estimate_table=str(DA / "results" / "lengths-est" / "profiling-batch00.csv"),
                acceptance_table=str(DA / "results" / "acceptance-est" / "profiling-batch00.csv"),
                engine_cost=str(DA / "results" / "engine_cost_l40s.json"), plan_kv_budget=295_000,
                plan_short_draft="cautious")
    return args(**{**base, **kw})


def test_joint_placement_splits_the_batch_and_names_each_share_a_draft_rule():
    rows = PE.load_lengths(args().length_table, 0)
    by_prompt = {int(r["prompt_id"]): int(r["prompt_tokens"]) for r in rows}
    text_to_pid = {p["prompt_text"]: p["prompt_id"] for p in PE.load_prompts(DA / "prompts" / "profiling.jsonl", 0)}
    render = lambda text: [0] * by_prompt[text_to_pid[text]]
    full, _ = PE.build_requests(args(kind="replay", batch=128), render)
    n = 16
    shares = [PE.build_requests(joint_args(shards=n, shard=g), render) for g in range(n)]
    assert [len(s[0]) for s in shares] == [256 // n] * n
    assert sorted(x[1] for s in shares for x in s[0]) == sorted(x[1] for x in full)
    drafts = shares[0][1]["joint_tail_drafts_all_shares"]
    for g, (_, info) in enumerate(shares):
        assert info["joint_tail_drafts_all_shares"] == drafts          # every share computes the same plan
        assert info["joint_draft_rule"] == f"12:{drafts[g]}" and drafts[g] in (2, 4, 6)
        assert info["joint_predicted_seconds"] <= info["joint_predicted_rollout_seconds"]
    assert PE.run_name(joint_args(shards=n, shard=3)) == "replay-b00-forced-k06-n16joint_est-g3-djoint"
    with pytest.raises(ValueError, match="acceptance-table"):
        PE.build_requests(joint_args(shards=n, shard=0, acceptance_table=""), render)
    with pytest.raises(ValueError, match="joint_est"):
        PE.build_requests(joint_args(shards=n, shard=0, placement="rr"), render)


def test_acceptance_table_is_the_prompt_mean_of_tokens_per_cycle():
    AT = load("acceptance_table")
    summary = {"name": "replay-b03-forced-k06", "kind": "replay", "mode": "pillar", "shards": 1, "subset": "",
               "draft_rule": "", "num_requests": 256, "output_tokens": [600] * 256,
               "per_request_cycles": [100 if i < 8 else 120 for i in range(256)]}
    rows = AT.table(summary)
    assert len(rows) == 32 and rows[0]["tokens_per_cycle"] == 6.0 and rows[1]["tokens_per_cycle"] == 5.0
    assert rows[5]["batch_id"] == 3 and rows[5]["prompt_id"] == 5
    with pytest.raises(ValueError):
        AT.table({**summary, "shards": 4})
    with pytest.raises(ValueError):
        AT.table({**summary, "draft_rule": "12:4"})
