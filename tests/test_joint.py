import numpy as np
import pytest

from grass import joint
from grass.placement import place
from grass.sim import AcceptanceModel

COEF = {"forwards": 5.9e-3, "idle": 1e-3, "q_exec": 1.4e-5, "kv_dense": 1.6e-7, "kv_draft": 2.0e-7,
        "qkv_extra": 1.2e-8, "moved": 1.3e-6, "request_iters": 1.6e-6}


@pytest.fixture(autouse=True)
def survival():
    joint.set_survival(AcceptanceModel.s3r_qwen3_1p7b().survival)


def test_default_survival_is_the_simulators_curve():
    import importlib
    assert np.allclose(importlib.reload(joint).SURVIVAL, AcceptanceModel.s3r_qwen3_1p7b().survival)


def batch(seed=0, prompts=32, answers=8):
    """Per-prompt estimates: every answer of a prompt has the same length and acceptance."""
    rng = np.random.default_rng(seed)
    length = np.repeat(rng.integers(1500, 8193, prompts), answers).astype(float)
    power = np.repeat(np.exp(0.4 * rng.standard_normal(prompts)), answers)
    return np.full(prompts * answers, 150.0), length, power, np.repeat(np.arange(prompts), answers)


def test_tokens_per_cycle_round_trip():
    power = np.array([0.3, 1.0, 2.5])
    assert np.allclose(joint.power_from_tpc(joint.tau(power, 6)), power, rtol=1e-6)
    assert np.all(np.diff(joint.tau(power, 6)) < 0)          # a higher power accepts less


def test_low_acceptance_needs_more_time():
    p, L = np.full(2, 100.0), np.full(2, 8000.0)
    pl = joint.Planner(COEF, 300_000, p, L, np.array([0.5, 2.0]), short={})
    assert pl.seconds([1], 6) > pl.seconds([0], 6)
    assert pl.seconds([0, 1], 6) > pl.seconds([1], 6)


def test_short_draft_penalty_only_changes_short_tails():
    p, L, power, _ = batch()
    plain = joint.Planner(COEF, 300_000, p, L, power, short={})
    pen = joint.Planner(COEF, 300_000, p, L, power, short={4: 5e-4})
    idx = np.arange(8)
    assert pen.seconds(idx, 4) > plain.seconds(idx, 4)
    assert pen.seconds(idx, 6) == plain.seconds(idx, 6)


@pytest.mark.parametrize("n", [4, 16, 32])
def test_plan_equal_counts_spread_and_not_worse_than_round_robin(n):
    p, L, power, g = batch()
    pl = joint.Planner(COEF, 300_000, p, L, power, short=dict(joint.SHORT_DRAFT_S))
    parts, ks, t = joint.plan(pl, n, groups=g)
    assert sorted(np.concatenate(parts)) == list(range(len(L)))
    assert {len(x) for x in parts} == {len(L) // n}
    assert all(k in joint.K_TAIL for k in ks)
    limit = -(-8 // n)                                        # siblings spread as round robin spreads them
    assert all(np.bincount(g[x]).max() <= limit for x in parts)
    rr = max(pl.best(x)[0] for x in place("rr", n, p, L, g))
    assert max(t) <= rr + 1e-9
    assert np.isclose(max(t), max(pl.seconds(x, k) for x, k in zip(parts, ks)))


def test_plan_is_deterministic():
    p, L, power, _ = batch(3)
    a = joint.plan(joint.Planner(COEF, 300_000, p, L, power, short={}), 16)
    b = joint.plan(joint.Planner(COEF, 300_000, p, L, power, short={}), 16)
    assert all(np.array_equal(x, y) for x, y in zip(a[0], b[0])) and a[1] == b[1]


def test_planner_rejects_bad_input():
    with pytest.raises(ValueError):
        joint.Planner(COEF, 300_000, [100.0], [0.0], [1.0])


def test_margin_keeps_draft_length_6_unless_the_saving_is_large():
    p, L = np.full(8, 100.0), np.full(8, 8000.0)
    low = np.full(8, 3.0)                                     # very low acceptance: a short draft is predicted faster
    free = joint.Planner(COEF, 300_000, p, L, low, short={}, margin=0.0)
    t_free, k_free = free.best(np.arange(8))
    assert k_free != joint.K_BULK
    saving = 1 - t_free / free.seconds(np.arange(8), joint.K_BULK)
    guarded = joint.Planner(COEF, 300_000, p, L, low, short={}, margin=saving + 0.01)
    assert guarded.best(np.arange(8)) == (guarded.seconds(np.arange(8), joint.K_BULK), joint.K_BULK)
    assert joint.Planner(COEF, 300_000, p, L, low, short={}, margin=saving - 0.01).best(np.arange(8))[1] == k_free
