import numpy as np
import pytest

from grass import policies as P
from grass.schemas import CostModel
from grass.sim import AIMD, AcceptanceModel, SimConfig, simulate
from grass.sim.simulator import FINISHED, QUEUED, View

UNIT = CostModel(1.0, 0.0, 0.0, True, "test", "test", "one second per iteration")
ALWAYS = AcceptanceModel(tuple([1.0] * 10), "always accept")
NEVER = AcceptanceModel(tuple([0.0] * 10), "never accept")


def cfg(**kw):
    base = dict(limit=1000, kv_budget=0, cost=UNIT, acceptance=ALWAYS, token_cap=8192)
    base.update(kw)
    return SimConfig(**base)


def run(lengths, arm="A0", groups=None, prompts=None, config=None, **policy_kw):
    n = len(lengths)
    groups = list(range(n)) if groups is None else groups
    prompts = [10] * n if prompts is None else prompts
    pol = P.make_policy(arm, n, **policy_kw)
    return simulate(prompts, lengths, groups, pol, config or cfg())


def test_dense_timeline_is_exact():
    # one admission per iteration; request i is admitted at iteration i, its prefill step yields the
    # first token, then one token per iteration: it finishes at iteration i + L_i - 1
    r = run([5, 3, 4])
    assert r.admit_iteration.tolist() == [0, 1, 2]
    assert r.finish_iteration.tolist() == [4, 3, 5]
    assert r.iterations == 6 and r.makespan_s == 6.0 and r.tokens == 12
    assert r.queued_iterations.tolist() == [0, 1, 2]


def test_speculation_cycle_length_and_gain():
    # k = 2 with delayed verification: 2 drafts + verify + 1 iteration out of the batch = 4 iterations
    full = run([10], arm="A1", fixed_k=2)                       # every draft accepted: +3 per cycle
    assert full.finish_iteration.tolist() == [12] and full.cycles.tolist() == [3]
    assert full.drafted.tolist() == [6] and full.accepted.tolist() == [6]
    none = run([10], arm="A1", fixed_k=2, config=cfg(acceptance=NEVER))   # +1 per cycle
    assert none.finish_iteration.tolist() == [36] and none.accepted.tolist() == [0]
    no_delay = run([10], arm="A1", fixed_k=2, config=cfg(verify_wait=0))
    assert no_delay.finish_iteration.tolist() == [9]


def test_last_cycle_does_not_overshoot_the_length():
    r = run([3], arm="A1", fixed_k=6)
    assert r.tokens == 3 and r.cycles.tolist() == [1]


def test_slot_limit_respects_the_load_bound():
    r = run([10] * 4, config=cfg(limit=2))
    assert r.iterations >= 20 and r.tokens == 40
    assert max(r.admit_iteration) >= 10       # the third request waits for a free slot


def test_iteration_time_comes_from_the_cost_model():
    cost = CostModel(0.5, 0.01, 0.001, True, "test", "test", "test")
    r = simulate([10], [3], [0], P.make_policy("A0", 1), cfg(cost=cost), log=True)
    rows = r.iterlog
    assert [row["query_tokens"] for row in rows] == [10, 1, 1]          # prefill, then two decode steps
    assert [row["kv_tokens_read"] for row in rows] == [10, 11, 12]
    assert r.makespan_s == pytest.approx(sum(0.5 + 0.01 * q + 0.001 * kv for q, kv in [(10, 10), (1, 11), (1, 12)]))
    assert rows[0]["n_prefill"] == 1 and rows[1]["n_dense"] == 1 and sum(x["tokens_committed"] for x in rows) == 3


def test_draft_steps_read_the_sparse_budget_and_verify_reads_the_context():
    r = simulate([1000], [8], [0], P.make_policy("A1", 1, fixed_k=2), cfg(min_budget=192, sparse_ratio=0.05), log=True)
    kinds = [(x["n_draft"], x["n_verify"], x["query_tokens"], x["kv_tokens_read"]) for x in r.iterlog[1:5]]
    assert kinds == [(1, 0, 1, 192), (1, 0, 1, 192), (0, 1, 3, 1003), (0, 0, 0, 0)]


def test_memory_pressure_pauses_and_everything_still_finishes():
    rng = np.random.default_rng(0)
    lengths = rng.integers(200, 2000, size=48).tolist()
    groups = np.repeat(np.arange(6), 8).tolist()
    aimd = AIMD(c_min=8, c_max=32, delta=2)
    for arm, kw in [("A0", {}), ("A1", {}), ("A8", {"true_lengths": np.array(lengths)})]:
        r = run(lengths, arm=arm, groups=groups, prompts=[100] * 48,
                config=cfg(kv_budget=12000, aimd=aimd, acceptance=AcceptanceModel.s3r_qwen3_1p7b(), seed=1), **kw)
        assert r.tokens == sum(lengths) and np.all(r.finish_iteration >= 0)
        assert r.peak_kv_used <= 12000
        assert r.offloads > 0 and r.restores == r.offloads and r.kv_tokens_moved > 0
        assert r.paused_iterations.sum() > 0


def test_a_committing_cycle_reserves_its_extra_token():
    # Regression for the first run on real lengths (profiling batch 0, 2026-11-24). A cycle whose k
    # drafts are all accepted commits k + 1 tokens, one more than it held in flight. That token used
    # to be reserved in the verify iteration, not in the iteration where the commit lands, so a pool
    # that was exactly full at a commit went over the budget by one token. One speculating request
    # (k = 2) next to one dense request fills the pool one token at a time; over 8 consecutive
    # budgets the pool is exactly full at a commit at least once (budget 104 failed before the fix).
    mixed = P.ComposedPolicy("mixed", P.admit_group_order, P.pause_smallest_kv,
                             lambda view, starting: np.where(starting == 0, 2, 0))
    for budget in range(100, 108):
        c = cfg(limit=4, kv_budget=budget, verify_wait=1, transfer_chunk=4, max_iterations=5000)
        r = simulate([10, 10], [60, 60], [0, 1], mixed, c)
        assert r.peak_kv_used <= budget and r.tokens == 120 and r.offloads == 1


def test_unrestorable_pause_fails_fast():
    # with the engine's rule "restore only when more than one transfer chunk is free", a budget below
    # the chunk size leaves a paused request stranded; that must be an error, not a 5M-iteration loop
    with pytest.raises(RuntimeError, match="never be restored"):
        simulate([10, 10], [60, 60], [0, 1], P.make_policy("A0", 2), cfg(limit=4, kv_budget=100))


def test_single_request_must_fit():
    with pytest.raises(ValueError):
        run([5000], prompts=[100], config=cfg(kv_budget=4000))


def test_reproducible_and_common_random_numbers_across_orders():
    rng = np.random.default_rng(3)
    lengths = rng.integers(50, 400, size=16).tolist()
    groups = np.repeat(np.arange(4), 4).tolist()
    c = cfg(acceptance=AcceptanceModel.s3r_qwen3_1p7b(), seed=7)
    a = run(lengths, arm="A1", groups=groups, config=c)
    b = run(lengths, arm="A1", groups=groups, config=c)
    assert a.makespan_s == b.makespan_s and a.accepted.tolist() == b.accepted.tolist()
    shuffled = run(lengths, arm="A3", groups=groups, config=c, seed=5)
    # without memory pressure a request sees the same acceptance draws whatever the admission order
    assert shuffled.accepted.tolist() == a.accepted.tolist() and shuffled.cycles.tolist() == a.cycles.tolist()
    assert shuffled.admit_iteration.tolist() != a.admit_iteration.tolist()
    other_seed = run(lengths, arm="A1", groups=groups, config=cfg(acceptance=AcceptanceModel.s3r_qwen3_1p7b(), seed=8))
    assert other_seed.accepted.tolist() != a.accepted.tolist()


def test_longest_first_beats_submission_order_when_slots_bind():
    lengths = [50, 50, 50, 50, 100]
    fcfs = run(lengths, config=cfg(limit=2))
    lpt = simulate([10] * 5, lengths, list(range(5)),
                   P.ComposedPolicy("lpt", P.make_admit_stratified(0, P.Clairvoyant(np.array(lengths))),
                                    P.pause_smallest_kv, P.make_fixed_k(0)), cfg(limit=2))
    assert fcfs.iterations == pytest.approx(200, abs=5)
    assert lpt.iterations == pytest.approx(150, abs=5)


def test_aimd_rule():
    a = AIMD(c_min=80, c_max=128, delta=5)
    assert a.start() == 80
    assert a.update(100, 0.5, 0) == 105          # low utilisation: grow
    assert a.update(100, 0.5, 10) == 105         # low utilisation is checked first, even with a backlog
    assert a.update(100, 0.97, 0) == 80          # floor(0.7 * 100) = 70, clipped to c_min
    assert a.update(120, 0.90, 4) == 84          # backlog above the threshold: floor(0.7 * 120)
    assert a.update(120, 0.90, 3) == 120         # inside the band, backlog not above the threshold
    assert a.update(127, 0.1, 0) == 128          # clipped to c_max
    with pytest.raises(ValueError):
        AIMD(c_min=10, c_max=5)


def test_acceptance_model():
    m = AcceptanceModel.s3r_qwen3_1p7b()
    assert len(m.survival) == 10 and m.tau(6) == pytest.approx(1 + 0.950 + 0.887 + 0.820 + 0.753 + 0.689 + 0.629)
    u = np.random.default_rng(0).random(200000)
    for k in (2, 6, 10):
        acc = m.accepted(u, np.full(len(u), k))
        assert acc.max() <= k and acc.mean() + 1 == pytest.approx(m.tau(k), abs=0.02)
    # one draw gives nested outcomes: a longer draft never accepts fewer tokens
    assert np.all(m.accepted(u, np.full(len(u), 6)) >= m.accepted(u, np.full(len(u), 4)))
    assert AcceptanceModel.geometric(0.9).tau(2) == pytest.approx(1 + 0.9 + 0.81)
    with pytest.raises(ValueError):
        AcceptanceModel((0.5, 0.6), "increasing")
    with pytest.raises(ValueError):
        m.accepted(u[:3], np.array([11, 1, 1]))


def make_view(group, status, generated, cap=100):
    n = len(group)
    z = np.zeros(n, dtype=np.int64)
    return View(iteration=0, time_s=0.0, slot_limit=8, kv_budget=0, kv_used=0, token_cap=cap,
                group=np.array(group), arrival=np.arange(n), status=np.array(status), prompt_tokens=z + 10,
                generated=np.array(generated), draft_len=z, cycles=z, drafted=z, accepted=z, last_restored=z - 1)


def test_sibling_rank_and_stratified_admission_order():
    v = make_view([0, 0, 0, 0, 1, 1, 1, 1], [QUEUED] * 8, [0] * 8)
    assert P.sibling_rank(v).tolist() == [0, 1, 2, 3, 0, 1, 2, 3]
    admit = P.make_admit_stratified(2)
    order, status = [], v.status.copy()
    for _ in range(8):
        v.status = status
        q = admit(v, np.flatnonzero(status == QUEUED))
        order.append(q); status[q] = FINISHED
    assert order == [0, 4, 1, 5, 2, 3, 6, 7]     # two per group round-robin, then submission order


def test_seer_estimate_and_remaining():
    v = make_view([0, 0, 0, 1, 1], [FINISHED, FINISHED, QUEUED, QUEUED, QUEUED], [30, 70, 0, 0, 0])
    total, p_cap = P.SeerMax().predict(v)
    assert total.tolist() == [70, 70, 70, 100, 100]      # group 1 has no finished sibling: the cap
    assert p_cap.tolist() == [0, 0, 0, 1, 1]
    v2 = make_view([0, 0], [FINISHED, QUEUED], [30, 0])
    v2.generated = np.array([30, 45])                    # own progress beyond the estimate
    assert P.predicted_remaining(v2, P.SeerMax()).tolist() == [0.0, 1.0]


def test_pause_victims():
    v = make_view([0, 1, 2], [2, 2, 2], [50, 10, 90])
    run_idx = np.array([0, 1, 2])
    assert P.pause_smallest_kv(v, run_idx) == 1
    clair = P.Clairvoyant(np.array([60, 100, 95]))       # remaining 10, 90, 5; request 1 will hit the cap
    pause = P.make_pause_slack(clair, hysteresis=10)
    assert pause(v, run_idx) == 0                        # slack 80 over context 60 beats slack 85 over 100
    v.last_restored = np.array([-1, -1, -1]); v.iteration = 5
    v.last_restored = np.array([0, -1, -1])              # request 0 just came back: skip it
    assert pause(v, run_idx) == 2
    assert pause(v, np.array([1])) == 1                  # the protected request is paused only as a last resort


def test_make_policy_requires_its_inputs():
    for arm in ("A2", "A14", "A8", "A7"):
        with pytest.raises(ValueError):
            P.make_policy(arm, 4)
    with pytest.raises(ValueError):
        P.make_policy("A12", 4)


# ---- engine cost form and host store -------------------------------------------------------------

def _engine_case(n=24, seed=5):
    rng = np.random.default_rng(seed)
    lengths = rng.integers(200, 1500, n)
    prompts = rng.integers(80, 200, n)
    groups = np.repeat(np.arange(n // 4), 4)
    return prompts, lengths, groups


def test_engine_cost_form_reproduces_the_linear_model():
    from grass.engine_cost import IterCost
    prompts, lengths, groups = _engine_case()
    cost = CostModel(theta0=6e-3, theta1=24e-6, theta2=0.16e-6, provisional=True, gpu="toy", model="toy", source="test")
    base = dict(limit=12, kv_budget=9000, cost=cost, acceptance=AcceptanceModel.geometric(0.9), token_cap=2048,
                transfer_chunk=256, transfer_s_per_token=11e-6)
    for arm in ("A0", "A1"):
        old = simulate(prompts, lengths, groups, P.make_policy(arm, len(lengths)), SimConfig(**base))
        new = simulate(prompts, lengths, groups, P.make_policy(arm, len(lengths)),
                       SimConfig(**base, engine=IterCost.from_cost_model(cost, 0.0, 11e-6)))
        assert old.kv_tokens_moved > 0                       # the case exercises pausing
        assert new.makespan_s == pytest.approx(old.makespan_s, rel=1e-9)
        assert new.iterations == old.iterations
    # with a verify factor the two differ only by the extra query tokens of prefill chunks, which
    # the old form does not charge: small, and never cheaper
    old = simulate(prompts, lengths, groups, P.make_policy("A1", len(lengths)), SimConfig(**base, verify_read_factor=1.0))
    new = simulate(prompts, lengths, groups, P.make_policy("A1", len(lengths)),
                   SimConfig(**base, engine=IterCost.from_cost_model(cost, 1.0, 11e-6)))
    assert old.makespan_s <= new.makespan_s <= old.makespan_s * 1.01


def test_padding_and_per_request_cost_only_add_time():
    from grass.engine_cost import CAPTURED_SIZES, IterCost
    prompts, lengths, groups = _engine_case()
    cost = CostModel(theta0=6e-3, theta1=24e-6, theta2=0.16e-6, provisional=True, gpu="toy", model="toy", source="test")
    plain = IterCost.from_cost_model(cost)
    padded = IterCost(coef=plain.coef, captured=CAPTURED_SIZES)
    busy = IterCost(coef={**plain.coef, "request_iters": 5e-6}, captured=())
    assert [padded.executed(q) for q in (0, 1, 3, 12, 65, 129, 641)] == [0, 1, 4, 16, 128, 256, 641]
    assert plain.executed(12) == 12

    def run(engine):
        cfg = SimConfig(limit=12, kv_budget=0, cost=cost, acceptance=AcceptanceModel.geometric(0.9), token_cap=2048,
                        engine=engine)
        return simulate(prompts, lengths, groups, P.make_policy("A1", len(lengths)), cfg)

    a, b, c = run(plain), run(padded), run(busy)
    assert b.iterations == a.iterations == c.iterations      # cost does not change the schedule
    assert b.makespan_s > a.makespan_s and c.makespan_s > a.makespan_s
    with pytest.raises(ValueError):
        IterCost(coef={"forwards": 1.0})


def test_host_store_is_tracked_and_enforced():
    prompts, lengths, groups = _engine_case()
    cost = CostModel(theta0=6e-3, theta1=24e-6, theta2=0.16e-6, provisional=True, gpu="toy", model="toy", source="test")
    base = dict(limit=12, kv_budget=9000, cost=cost, acceptance=AcceptanceModel.geometric(0.9), token_cap=2048,
                transfer_chunk=256)
    free = simulate(prompts, lengths, groups, P.make_policy("A1", len(lengths)), SimConfig(**base))
    assert 0 < free.peak_host_used <= int((prompts + lengths).sum())
    assert free.summary()["peak_host_used"] == free.peak_host_used
    same = simulate(prompts, lengths, groups, P.make_policy("A1", len(lengths)),
                    SimConfig(**base, host_budget=free.peak_host_used))
    assert same.makespan_s == free.makespan_s
    with pytest.raises(RuntimeError, match="host KV store exhausted"):
        simulate(prompts, lengths, groups, P.make_policy("A1", len(lengths)),
                 SimConfig(**base, host_budget=free.peak_host_used - 1))
    dense = simulate(prompts, lengths, groups, P.make_policy("A0", len(lengths)), SimConfig(**{**base, "kv_budget": 0}))
    assert dense.peak_host_used == 0


def test_admit_first_lets_queued_requests_in_while_others_are_paused():
    # Memory pressure with a queue. The engine restores paused requests before it admits anything,
    # so the last queued request waits for every restore; with admit_first it starts earlier.
    rng = np.random.default_rng(0)
    lengths = rng.integers(200, 2000, size=48)
    groups = np.repeat(np.arange(6), 8)
    conf = cfg(limit=32, kv_budget=12000, acceptance=AcceptanceModel.s3r_qwen3_1p7b(), seed=1)
    engine = P.ComposedPolicy("engine", P.admit_group_order, P.pause_smallest_kv, P.make_fixed_k(6))
    first = P.ComposedPolicy("first", P.admit_group_order, P.pause_smallest_kv, P.make_fixed_k(6),
                             P.restore_last_paused, P.admit_first_always)
    a = simulate([100] * 48, lengths, groups, engine, conf)
    b = simulate([100] * 48, lengths, groups, first, conf)
    for r in (a, b):
        assert r.tokens == lengths.sum() and r.peak_kv_used <= 12000 and r.restores == r.offloads
    assert a.offloads > 0 and b.offloads > 0
    assert b.admit_iteration.max() < a.admit_iteration.max()
    # the default hook is the engine's order
    assert engine.admit_first(None) is False and first.admit_first(None) is True


def test_restore_and_pause_helpers():
    v = make_view([0, 0, 1, 1], [QUEUED] * 4, [50, 10, 30, 20])
    assert P.restore_last_paused(v, (2, 0, 3)) == 3
    assert P.restore_first_paused(v, (2, 0, 3)) == 2
    assert P.restore_least_progress(v, (2, 0, 3)) == 3
    assert P.pause_largest_kv(v, np.array([1, 2, 3])) == 2 and P.pause_smallest_kv(v, np.array([1, 2, 3])) == 1
    rem = P.remaining_tokens(P.Clairvoyant(np.array([60, 90, 35, 100])))      # remaining: 10, 80, 5, 80
    assert P.make_restore_longest(rem)(v, (2, 0, 3)) == 3
    assert P.make_restore_longest(rem)(v, (1, 3)) == 1                        # tie: the one paused first


def test_admit_first_by_longest_remaining():
    from grass.sim.simulator import PAUSED, RUNNING
    rem = P.remaining_tokens(P.Clairvoyant(np.array([60, 90, 35, 100])))      # remaining: 10, 80, 5, 80
    rule = P.make_admit_first_longest(rem)
    v = make_view([0, 0, 1, 1], [PAUSED, QUEUED, QUEUED, RUNNING], [50, 10, 30, 20])
    assert rule(v) is True                       # a queued request has 80 left, the paused one 10
    v.status = np.array([QUEUED, PAUSED, QUEUED, RUNNING])
    assert rule(v) is False                      # the paused request has more left than anything queued
    v.status = np.array([RUNNING, PAUSED, RUNNING, RUNNING])
    assert rule(v) is False                      # nothing queued
    v.status = np.array([QUEUED, RUNNING, RUNNING, RUNNING])
    assert rule(v) is True                       # nothing paused


def test_kv_moves_out_in_chunks_only_until_the_iteration_fits():
    # Two plain-decoding requests outgrow a pool of 300 tokens. The engine does not move a whole
    # victim out: it moves chunks (here 16 tokens) until the next iteration fits, so the victim keeps
    # most of its KV on the GPU and is pushed further out, a chunk at a time, as the other one grows.
    conf = cfg(limit=4, kv_budget=300, transfer_chunk=16)
    r = simulate([10, 10], [200, 200], [0, 1], P.make_policy("A0", 2), conf, log=True)
    assert r.tokens == 400 and r.peak_kv_used <= 300
    moved = np.array([x["kv_tokens_moved"] for x in r.iterlog])
    assert moved.max() <= 16                      # never a whole request in one step
    assert r.offloads == 1 and r.restores == 1    # one victim, moved out gradually and brought back once
    assert r.kv_tokens_moved == moved.sum() and r.kv_tokens_moved % 2 == 0     # all that went out came back
    assert r.peak_host_used == r.kv_tokens_moved // 2 < 200


def test_aligned_cycles_share_draft_verify_and_wait_iterations():
    # Requests are admitted one per iteration, so without alignment their cycles are out of step and
    # every iteration has a forward pass. With align_cycles a request waits (less than one cycle)
    # until it is in step: drafts and verifies never share an iteration, and the wait iteration of a
    # cycle has no forward pass. The tokens produced are the same.
    lengths, prompts, k = [300] * 6, [10] * 6, 4
    policy = lambda: P.ComposedPolicy("k", P.admit_group_order, P.pause_smallest_kv, P.make_fixed_k(k))
    free = simulate(prompts, lengths, list(range(6)), policy(), cfg(limit=6), log=True)
    held = simulate(prompts, lengths, list(range(6)), policy(), cfg(limit=6, align_cycles=True), log=True)
    assert free.tokens == held.tokens == 1800

    def mixed(r):
        return sum(1 for x in r.iterlog if x["n_draft"] and x["n_verify"])

    def no_pass(r):
        return sum(1 for x in r.iterlog if x["query_tokens"] == 0)

    assert mixed(free) > 50 and no_pass(free) <= 2      # only when a single request is left
    assert mixed(held) == 0
    assert no_pass(held) >= held.iterations // (k + 2) - 2
    # nobody waits longer than one cycle per start, so the run is at most a few cycles longer
    assert held.iterations <= free.iterations + 6 * (k + 2)


def test_restored_requests_keep_their_phase_when_only_new_ones_are_aligned():
    # align_restored=False is the engine's "naive" phase assignment: new requests join the common
    # phase, a restored request continues from the phase it was paused in. With pauses in the run,
    # some iterations then mix drafts and verifies, fewer than without any alignment.
    lengths, prompts, k = [600] * 10, [10] * 10, 4
    policy = lambda: P.ComposedPolicy("k", P.admit_group_order, P.pause_smallest_kv, P.make_fixed_k(k))

    def go(**kw):
        r = simulate(prompts, lengths, list(range(10)), policy(), cfg(limit=10, kv_budget=4096, **kw), log=True)
        assert r.tokens == 6000 and r.restores > 0
        return sum(1 for x in r.iterlog if x["n_draft"] and x["n_verify"])

    free, both, new_only = go(), go(align_cycles=True), go(align_cycles=True, align_restored=False)
    assert both == 0 < new_only < free


def test_per_request_acceptance_spread_widens_the_finish_times():
    geo = AcceptanceModel.geometric(0.9)
    n, length = 64, 2000

    def finish(**kw):
        r = run([length] * n, arm="A1", config=cfg(acceptance=geo, **kw))
        f = r.finish_iteration.astype(float)
        return f.max() / np.median(f), r

    same, r0 = finish()
    wide, _ = finish(acceptance_spread=0.3)
    assert same < 1.06 and wide > same + 0.05
    # zero spread is the old behaviour exactly
    r00 = run([length] * n, arm="A1", config=cfg(acceptance=geo, acceptance_spread=0.0))
    assert r00.iterations == r0.iterations and np.array_equal(r00.finish_iteration, r0.finish_iteration)


def test_group_share_one_gives_siblings_the_same_acceptance():
    geo = AcceptanceModel.geometric(0.9)
    groups = [g for g in range(8) for _ in range(8)]
    r = run([3000] * 64, arm="A1", groups=groups,
            config=cfg(acceptance=geo, acceptance_spread=0.4, acceptance_group_share=1.0))
    f = r.finish_iteration.reshape(8, 8).astype(float)
    within = f.std(axis=1).mean()
    between = f.mean(axis=1).std()
    assert between > 3 * within


def test_aimd_backoff_modes():
    paper = AIMD(c_min=80, c_max=128, delta=5)
    code = AIMD(c_min=80, c_max=128, delta=5, c0=128, backoff="and")
    assert paper.start() == 80 and code.start() == 128
    # utilisation high, nothing paused: the paper's rule backs off, the reference code's does not
    assert paper.update(120, 0.97, 0) == 84 and code.update(120, 0.97, 0) == 120
    # many paused, utilisation in the dead band: same split
    assert paper.update(120, 0.90, 5) == 84 and code.update(120, 0.90, 5) == 120
    # both at once: both back off; low utilisation: both grow
    assert paper.update(120, 0.97, 5) == code.update(120, 0.97, 5) == 84
    assert paper.update(100, 0.5, 9) == code.update(100, 0.5, 9) == 105
    with pytest.raises(ValueError):
        AIMD(c_min=80, c_max=128, backoff="both")


def test_placement_partitions_and_balances():
    from grass.placement import KINDS, place
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(32), 8)
    L = np.minimum(8192, rng.lognormal(8.5, 0.6, 256)).astype(int)
    p = rng.integers(80, 300, 256)
    for kind in KINDS:
        for n in (1, 2, 4):
            parts = place(kind, n, p, L, groups)
            assert len(parts) == n
            assert np.array_equal(np.sort(np.concatenate(parts)), np.arange(256))
    rr = place("rr", 4, p, L, groups)
    assert all(len(x) == 64 for x in rr) and np.array_equal(rr[1][:2], [1, 5])
    gw = place("groups", 4, p, L, groups)
    assert all(len(np.unique(groups[x])) == 8 for x in gw)
    work = p * L + L ** 2 / 2
    spread = lambda parts: max(work[x].sum() for x in parts) / min(work[x].sum() for x in parts)
    assert spread(place("true", 4, p, L, groups)) <= spread(rr)


def test_given_acceptance_follows_the_request_across_splits():
    """With acc_power and uniforms passed in, a request draws the same acceptance whichever engine it is on."""
    from grass.policies import ComposedPolicy, admit_group_order, make_fixed_k, pause_smallest_kv
    cfg = SimConfig(limit=8, kv_budget=0, cost=CostModel(1e-3, 1e-5, 1e-8, True, "test", "test", "test"),
                    acceptance=AcceptanceModel.geometric(0.8))
    pol = ComposedPolicy("k", admit_group_order, pause_smallest_kv, make_fixed_k(4))
    p, l, g = np.full(4, 10), np.array([300, 200, 400, 250]), np.arange(4)
    power = np.array([0.5, 1.0, 2.0, 1.0])
    u = np.random.default_rng(0).random((4, 401), dtype=np.float32)
    whole = simulate(p, l, g, pol, cfg, acc_power=power, uniforms=u)
    part = simulate(p[[2, 0]], l[[2, 0]], g[[2, 0]], pol, cfg, acc_power=power[[2, 0]], uniforms=u[[2, 0]])
    assert list(part.accepted) == [whole.accepted[2], whole.accepted[0]]
    assert whole.accepted[0] / whole.drafted[0] > whole.accepted[2] / whole.drafted[2]   # lower power accepts more


def test_short_draft_penalty_adds_time_only_at_that_draft_length():
    import dataclasses
    from grass.policies import ComposedPolicy, admit_group_order, make_fixed_k, pause_smallest_kv
    cfg = SimConfig(limit=4, kv_budget=0, cost=CostModel(1e-3, 1e-5, 1e-8, True, "test", "test", "test"),
                    acceptance=AcceptanceModel.geometric(0.8))
    pen = dataclasses.replace(cfg, short_draft_s=((4, 1e-3),))
    p, l, g = np.full(2, 10), np.array([200, 100]), np.arange(2)
    for k, slower in ((4, True), (6, False)):
        pol = ComposedPolicy("k", admit_group_order, pause_smallest_kv, make_fixed_k(k))
        a, b = simulate(p, l, g, pol, cfg), simulate(p, l, g, pol, pen)
        assert (b.makespan_s > a.makespan_s) == slower and a.iterations == b.iterations
