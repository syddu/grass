import numpy as np
import pytest

from grass import cost_model as C


def grid(theta, noise=0.0, seed=0, wobble=0.0):
    rng = np.random.default_rng(seed)
    pts, g = [], 0
    for b in (1, 2, 4, 8, 16, 32, 64, 128):
        for ctx in (512, 2048, 4096, 8192):
            base = theta[0] + theta[1] * b + theta[2] * b * ctx
            base *= 1 + wobble * np.sin(7 * g)  # structure the linear form cannot follow
            for _ in range(2):  # two repeats per grid point
                pts.append(C.TimingPoint(b, b * ctx, base * (1 + noise * rng.standard_normal()), g))
            g += 1
    return pts


def test_nnls_small_matches_unconstrained_when_feasible():
    rng = np.random.default_rng(1)
    a = rng.random((40, 3))
    x = np.array([0.5, 2.0, 0.1])
    assert np.allclose(C.nnls_small(a, a @ x), x)


def test_nnls_small_clamps_to_zero():
    # y depends negatively on column 1; the constrained optimum sets that coefficient to 0
    rng = np.random.default_rng(2)
    a = rng.random((60, 3))
    y = a @ np.array([1.0, -0.5, 0.3])
    x = C.nnls_small(a, y)
    assert np.all(x >= 0) and x[1] == 0.0
    # no other non-negative point does better
    for _ in range(200):
        z = np.abs(rng.normal(size=3))
        assert np.sum((a @ x - y) ** 2) <= np.sum((a @ z - y) ** 2) + 1e-12


def test_fit_recovers_known_thetas():
    theta = (0.008, 3e-5, 5e-8)
    m = C.fit_cost_model(grid(theta), gpu="L40S", model="m", source="synthetic", provisional=True)
    assert m.lookup is None
    assert m.theta0 == pytest.approx(theta[0], rel=1e-6)
    assert m.theta1 == pytest.approx(theta[1], rel=1e-6)
    assert m.theta2 == pytest.approx(theta[2], rel=1e-6)
    assert m.heldout_median_abs_rel_error < 1e-9


def test_fit_with_noise_reports_heldout_error():
    theta = (0.008, 3e-5, 5e-8)
    m = C.fit_cost_model(grid(theta, noise=0.03), gpu="L40S", model="m", source="synthetic", provisional=True)
    assert m.lookup is None
    assert 0.0 < m.heldout_median_abs_rel_error < 0.10
    assert m.theta2 == pytest.approx(theta[2], rel=0.2)


def test_split_keeps_repeats_together():
    train, held = C.split_points(grid((0.01, 1e-5, 1e-8)), seed=3)
    assert held and not ({p.group for p in train} & {p.group for p in held})
    assert len({p.group for p in train}) == 26  # 80% of 32 grid points, rounded


def test_nonlinear_data_falls_back_to_lookup():
    pts = grid((0.008, 3e-5, 5e-8), wobble=0.4)
    m = C.fit_cost_model(pts, gpu="L40S", model="m", source="synthetic", provisional=True)
    assert m.lookup is not None and "linear form rejected" in m.source
    # the table returns the measured value at a measured cell and interpolates between cells
    p = pts[0]
    assert C.iter_time(m, p.query_tokens, p.kv_tokens_read) == pytest.approx(
        np.median([q.seconds for q in pts if q.group == p.group]))
    a, b = C.iter_time(m, 8, 8 * 2048), C.iter_time(m, 8, 8 * 4096)
    assert min(a, b) < C.iter_time(m, 8, 8 * 3000) < max(a, b)
    assert C.iter_time(m, 9, 9 * 2048) == pytest.approx(a)  # nearest measured batch size
    assert C.iter_time(m, 8, 8 * 100000) == C.iter_time(m, 8, 8 * 8192)  # no extrapolation


def test_iter_time_linear():
    m = C.fit_cost_model(grid((0.01, 1e-5, 1e-8)), gpu="g", model="m", source="s", provisional=True)
    assert C.iter_time(m, 10, 1000) == pytest.approx(0.01 + 1e-4 + 1e-5)


def synth_events(batch, n_tokens, t_of_ctx, starts, merge=1):
    """Synchronized decoding: every request gets one token per iteration once it has started."""
    events = [[] for _ in range(batch)]
    t = 0.0
    counts = [0] * batch
    it = 0
    while min(counts) < n_tokens:
        ctx = max(counts)
        t += t_of_ctx(ctx)
        for r in range(batch):
            if it >= starts[r] and counts[r] < n_tokens:
                counts[r] += 1
                if counts[r] % merge == 0 or counts[r] == n_tokens:
                    events[r].append((t, counts[r]))
        it += 1
    return events


def test_iteration_times_recovers_per_iteration_cost():
    f = lambda ctx: 0.010 + 1e-6 * ctx
    ev = synth_events(4, 2048, f, starts=[0, 0, 0, 0])
    rows = C.iteration_times(ev, prompt_tokens=100, bin_tokens=256)
    # the first token arrives with count 1, so the first bin crossed completely starts at 256
    assert [r["context_lo"] for r in rows][:2] == [356, 612]
    for r in rows:
        mid_generated = 0.5 * (r["context_lo"] + r["context_hi"]) - 100
        assert r["seconds_per_iteration"] == pytest.approx(f(mid_generated), rel=0.01)
        assert r["requests"] == 4


def test_iteration_times_handles_merged_outputs_and_staggered_starts():
    f = lambda ctx: 0.020
    ev = synth_events(3, 1024, f, starts=[0, 5, 9], merge=3)
    rows = C.iteration_times(ev, prompt_tokens=0, bin_tokens=128)
    assert rows and all(r["seconds_per_iteration"] == pytest.approx(0.020, rel=1e-6) for r in rows)


def test_iteration_times_rejects_bad_events():
    with pytest.raises(ValueError):
        C.iteration_times([[(0.0, 1)]], prompt_tokens=0)
    with pytest.raises(ValueError):
        C.iteration_times([[(0.0, 5), (1.0, 5)]], prompt_tokens=0)


def test_points_from_rows_groups_repeats():
    rows = [
        {"batch": 8, "context_lo": 100, "context_hi": 356, "seconds_per_iteration": 0.01},
        {"batch": 8, "context_lo": 100, "context_hi": 356, "seconds_per_iteration": 0.011},
        {"batch": 16, "context_lo": 100, "context_hi": 356, "seconds_per_iteration": 0.012},
    ]
    pts = C.points_from_rows(rows)
    assert [p.group for p in pts] == [0, 0, 1]
    assert pts[0].kv_tokens_read == 8 * 228
