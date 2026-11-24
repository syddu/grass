import numpy as np
import pandas as pd
import pytest

from grass import workload as W


def traces(n_batches=4, seed=0, sigma_b=0.8, sigma_w=0.4):
    """Synthetic traces: log length = 8 + prompt effect + response noise, capped at 16,384."""
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n_batches):
        for p in range(32):
            u = rng.normal(0, sigma_b)
            for s in range(8):
                n = int(np.exp(8 + u + rng.normal(0, sigma_w)))
                hit = n >= W.TRACE_CAP
                rows.append({"batch_id": b, "prompt_id": p, "sample_id": s,
                             "length": min(n, W.TRACE_CAP), "finish_reason": "length" if hit else "stop"})
    return pd.DataFrame(rows)


def test_apply_cap_matches_truncation_rule():
    df = pd.DataFrame({"length": [100, 8192, 8193, 16384, 16384],
                       "finish_reason": ["stop", "stop", "stop", "length", "stop"]})
    d = W.apply_cap(df, 8192)
    assert d["length"].tolist() == [100, 8192, 8192, 8192, 8192]
    assert d["cap_hit"].tolist() == [False, False, True, True, True]
    d16 = W.apply_cap(df, 16384)
    assert d16["cap_hit"].tolist() == [False, False, False, True, False]
    with pytest.raises(ValueError):
        W.apply_cap(df, 20000)


def test_icc_recovers_known_value():
    rng = np.random.default_rng(1)
    sb, sw = 0.8, 0.4
    v = rng.normal(0, sb, (4000, 1)) + rng.normal(0, sw, (4000, 8))
    assert W.icc1(v) == pytest.approx(sb**2 / (sb**2 + sw**2), abs=0.02)


def test_icc_is_about_zero_without_group_effect_and_one_with_only_group_effect():
    rng = np.random.default_rng(2)
    assert abs(W.icc1(rng.normal(size=(4000, 8)))) < 0.02
    assert W.icc1(np.repeat(rng.normal(size=(50, 1)), 8, axis=1)) == pytest.approx(1.0)
    assert np.isnan(W.icc1(np.zeros((10, 8))))


def test_icc_bootstrap_interval_contains_estimate_and_truth():
    rng = np.random.default_rng(3)
    v = rng.normal(0, 0.8, (320, 1)) + rng.normal(0, 0.4, (320, 8))
    r = W.icc1_bootstrap(v, seed=5, n_boot=500)
    assert r["ci95"][0] < r["icc"] < r["ci95"][1]
    assert r["ci95"][0] < 0.8 < r["ci95"][1]
    assert r == W.icc1_bootstrap(v, seed=5, n_boot=500)  # reproducible


def test_regime_batches_shapes_and_groups():
    df = traces()
    r1 = list(W.regime_batches(df, W.REGIMES["R1"]))
    assert len(r1) == 4 and all(len(b) == 256 for _, b in r1)
    assert all(b["length"].max() <= 8192 for _, b in r1)
    r3 = list(W.regime_batches(df, W.REGIMES["R3"]))
    assert all(len(b) == 32 and b["group"].nunique() == 8 and b["sample_id"].max() == 3 for _, b in r3)
    r2 = list(W.regime_batches(df, W.REGIMES["R2"]))
    assert len(r2) == 2 and all(len(b) == 512 and b["group"].nunique() == 64 for _, b in r2)
    assert set(r2[1][1]["batch_id"]) == {2, 3}
    r16 = list(W.regime_batches(df, W.REGIMES["R1-16K"]))
    assert max(b["length"].max() for _, b in r16) > 8192


def test_regime_batches_rejects_incomplete_batches():
    df = traces().iloc[:-1]
    with pytest.raises(ValueError):
        list(W.regime_batches(df, W.REGIMES["R1"]))


def test_makespan_bounds():
    # 4 requests, 2 slots: total 10 tokens -> load bound 5; longest 4 -> critical path 4
    b = W.makespan_bounds(np.array([4, 3, 2, 1]), limit=2)
    assert (b["critical_path"], b["load"], b["lower_bound"], b["binding"]) == (4, 5, 5, "load")
    # one long request dominates
    b = W.makespan_bounds(np.array([100, 1, 1, 1]), limit=2)
    assert (b["critical_path"], b["load"], b["lower_bound"], b["binding"]) == (100, 52, 100, "critical_path")
    # with enough slots the load bound never binds
    assert W.makespan_bounds(np.array([5, 5, 5]), limit=3)["lower_bound"] == 5


def test_bounds_table_and_summary_on_synthetic_traces():
    df = traces()
    tab = W.bounds_table(df, W.REGIMES["R1"])
    assert len(tab) == 4 and all(t["lower_bound"] >= t["critical_path"] for t in tab)
    assert all(t["binding"] == "critical_path" for t in W.bounds_table(df, W.REGIMES["R3"]))
    s8, s16 = W.length_summary(df, 8192), W.length_summary(df, 16384)
    assert s8["responses"] == 1024 and s8["cap_hit_rate"] >= s16["cap_hit_rate"]
    assert s8["p99"] <= 8192 and s8["mean"] <= s16["mean"]


def test_within_group_structure_sees_the_prompt_effect():
    r = W.within_group_structure(traces(n_batches=10), cap=16384, seed=7)
    assert r["log_length"]["groups"] == 320
    assert r["log_length"]["icc"] == pytest.approx(0.8, abs=0.08)   # true value 0.64 / 0.80
    assert 0 <= r["prompts_with_all_cap_hits"] <= r["prompts_with_any_cap_hit"] <= 1
