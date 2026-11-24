import dataclasses

import pytest

from grass import schemas as S


def test_examples_round_trip():
    row = S.TraceRow(**S.example("trace_row"))
    assert row.length == 3
    cm = S.CostModel(**S.example("cost_model"))
    assert cm.provisional
    snap = S.example("state_snapshot")
    reqs = tuple(S.RequestState(**r) for r in snap.pop("requests"))
    state = S.StateSnapshot(requests=reqs, **snap)
    assert len(state.by_status("running")) == 1
    assert len(state.group(0)) == 2
    log = S.IterLogRow(**S.example("iterlog_row"))
    assert set(dataclasses.asdict(log)) == set(S.ITERLOG_COLUMNS)


def _row(n, reason, cap=16384):
    return S.TraceRow("profiling", 0, 0, 0, 0, 1, 10, list(range(n)), [-0.1] * n, reason, cap)


def test_truncate_long_response_becomes_cap_hit():
    t = _row(10000, "stop").truncated(8192)
    assert t.length == 8192 and t.finish_reason == "length" and t.token_cap == 8192


def test_truncate_short_response_unchanged():
    t = _row(500, "stop").truncated(8192)
    assert t.length == 500 and t.finish_reason == "stop" and t.token_cap == 8192


def test_truncate_exact_cap_natural_stop_stays_stop():
    t = _row(8192, "stop").truncated(8192)
    assert t.length == 8192 and t.finish_reason == "stop"


def test_cap_hit_at_16k_truncates():
    t = _row(16384, "length").truncated(8192)
    assert t.length == 8192 and t.finish_reason == "length"


def test_trace_row_validation():
    with pytest.raises(ValueError):
        _row(5, "eos")
    with pytest.raises(ValueError):
        S.TraceRow("profiling", 0, 0, 0, 0, 1, 10, [1, 2], [-0.1], "stop", 16)
    with pytest.raises(ValueError):
        _row(5, "length", cap=16)  # 'length' but shorter than the cap


def test_request_state_validation():
    with pytest.raises(ValueError):
        S.RequestState(0, 0, "running", 1, 1, 6, drafted=1, accepted=2)
    with pytest.raises(ValueError):
        S.RequestState(0, 0, "finished", 1, 1, 6)


def test_cost_model_linear_and_json(tmp_path):
    cm = S.CostModel(0.01, 1e-5, 1e-8, True, "L40S", "Qwen/Qwen3-1.7B", "test")
    assert cm.iter_time(100, 1000) == pytest.approx(0.01 + 1e-3 + 1e-5)
    p = tmp_path / "cm.json"
    cm.to_json(p)
    assert S.CostModel.from_json(p) == cm
    with pytest.raises(ValueError):
        S.CostModel(-1, 0, 0, True, "g", "m", "s")


def test_run_dir():
    assert str(S.run_dir("runs", "R1", 3, "A12")) == "runs/R1/batch03/A12"
    with pytest.raises(ValueError):
        S.run_dir("runs", "R9", 0, "A1")
    assert str(S.run_dir("runs", "R1", 0, "A14")) == "runs/R1/batch00/A14"
    with pytest.raises(ValueError):
        S.run_dir("runs", "R1", 0, "A15")
