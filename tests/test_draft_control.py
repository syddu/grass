import numpy as np
import pytest

from grass import policies as P
from grass.draft_control import K_CHOICES, DraftController, acceptance_exponent, cost_per_token, tau_table
from grass.engine_cost import FEATURES, IterCost
from grass.schemas import CostModel
from grass.sim import AcceptanceModel, SimConfig, simulate
from grass.sim.simulator import FINISHED, QUEUED, RUNNING, View

ACC = AcceptanceModel.s3r_qwen3_1p7b()
L40S = CostModel(6.2e-3, 24.4e-6, 0.159e-6, True, "test", "test", "provisional L40S numbers, rounded")


def coef(**kw):
    c = {f: 0.0 for f in FEATURES}
    c.update(kw)
    return c


def make_view(status, generated, draft_len=None, group=None, cap=8192, prompt=100, cycles=None, drafted=None,
              accepted=None, iteration=0):
    n = len(status)
    zeros = np.zeros(n, dtype=np.int64)
    return View(iteration=iteration, time_s=0.0, slot_limit=n, kv_budget=0, kv_used=0, token_cap=cap,
                group=np.arange(n) if group is None else np.asarray(group), arrival=np.arange(n),
                status=np.asarray(status), prompt_tokens=np.full(n, prompt), generated=np.asarray(generated),
                draft_len=zeros if draft_len is None else np.asarray(draft_len),
                cycles=zeros if cycles is None else np.asarray(cycles),
                drafted=zeros if drafted is None else np.asarray(drafted),
                accepted=zeros if accepted is None else np.asarray(accepted), last_restored=np.full(n, -1))


def test_tau_table_matches_the_acceptance_model():
    t = tau_table(ACC.survival, K_CHOICES)
    assert t.tolist() == pytest.approx([ACC.tau(k) for k in K_CHOICES])
    per_request = tau_table(ACC.survival, K_CHOICES, np.array([1.0, 2.0]))
    assert per_request[0].tolist() == pytest.approx(t.tolist())
    assert np.all(per_request[1][1:] < t[1:]) and per_request[1][0] == 1.0     # a higher power accepts less
    with pytest.raises(ValueError, match="beyond"):
        tau_table(ACC.survival[:4], K_CHOICES)


def test_acceptance_exponent_recovers_a_known_power_and_shrinks_with_little_data():
    s = np.asarray(ACC.survival)
    cycles = np.array([100_000, 100_000, 0, 5])
    drafted = cycles * 6
    true_a = np.array([0.5, 2.0, 1.0, 2.0])
    accepted = np.array([c * (s[:6] ** a).sum() for c, a in zip(cycles, true_a)])
    a = acceptance_exponent(ACC.survival, cycles, drafted, accepted, pseudo_cycles=20)
    assert a[0] == pytest.approx(0.5, rel=0.01) and a[1] == pytest.approx(2.0, rel=0.01)
    assert a[2] == 1.0                      # no cycle yet: the prior
    assert 1.0 < a[3] < 1.4                 # 5 cycles against 20 imaginary ones: mostly the prior


def test_cost_per_token_by_hand():
    c = coef(forwards=6e-3, q_exec=20e-6, kv_dense=0.2e-6, kv_draft=0.1e-6, qkv_extra=0.05e-6, request_iters=3e-6)
    tau = tau_table(ACC.survival, (0, 6))
    got = cost_per_token(c, (0, 6), np.array([4000]), np.array([200]), np.array([0.01]), tau)
    plain = 6e-3 * 0.01 + 3e-6 + 20e-6 + 4000 * 0.2e-6
    spec = (8 * (6e-3 * 0.01 + 3e-6) + 13 * 20e-6 + 4000 * (0.2e-6 + 6 * 0.05e-6) + 6 * 200 * 0.1e-6) / tau[1]
    assert got[0].tolist() == pytest.approx([plain, spec])
    # without the engine's late verification a cycle is one iteration shorter
    sync = cost_per_token(c, (0, 6), np.array([4000]), np.array([200]), np.array([0.01]), tau, verify_wait=0)
    assert sync[0, 1] == pytest.approx(spec - (6e-3 * 0.01 + 3e-6) / tau[1]) and sync[0, 0] == got[0, 0]


def test_short_contexts_decode_plainly_and_long_ones_speculate():
    # no fixed cost at all: only KV reads and query tokens. Below the minimum sparse budget a draft
    # step reads the whole context, so speculation cannot win; at 8,000 tokens it wins clearly.
    ctl = DraftController(IterCost.from_cost_model(CostModel(0.0, 24.4e-6, 0.159e-6, True, "t", "t", "t")),
                          ACC.survival)
    v = make_view([RUNNING, RUNNING], [50, 8000])
    k = ctl(v, np.array([0, 1]))
    assert k[0] == 0 and k[1] >= 6


def test_a_lone_critical_request_decodes_plainly_under_shadow_prices():
    # request 0 has far more left than the others and nothing is waiting: it alone decides when the
    # batch ends, so it is charged the whole fixed cost of every iteration it needs. Speculation
    # never gains tokens per iteration in this engine, so it switches to plain decoding; the others
    # are charged nothing and speculate.
    n = 64
    lengths = np.array([8000] + [3000] * (n - 1))
    ctl = DraftController(IterCost.from_cost_model(L40S), ACC.survival, weights="shadow",
                          predictor=P.Clairvoyant(lengths))
    v = make_view([RUNNING] * n, [2000] * n, draft_len=[6] * n)
    k = ctl(v, np.arange(n))
    assert ctl.mix == 0.0
    assert k[0] == 0 and np.all(k[1:] >= 6)
    # the throughput rule charges everyone a 64th and lets all of them speculate
    same = DraftController(IterCost.from_cost_model(L40S), ACC.survival)(v, np.arange(n))
    assert len(set(same.tolist())) == 1 and same[0] >= 2
    # with only 4 requests running, the fixed cost per request is so high that it decodes plainly
    few = make_view([RUNNING] * 4, [2000] * 4)
    assert DraftController(IterCost.from_cost_model(L40S), ACC.survival)(few, np.arange(4)).tolist() == [0] * 4


def test_shadow_prices_fall_back_to_equal_shares_when_the_queue_is_long():
    n = 40
    lengths = np.full(n, 4000)
    status = np.array([RUNNING] * 4 + [QUEUED] * (n - 4))
    v = make_view(status, np.where(status == RUNNING, 1000, 0), draft_len=np.where(status == RUNNING, 6, 0))
    shadow = DraftController(IterCost.from_cost_model(L40S), ACC.survival, weights="shadow",
                             predictor=P.Clairvoyant(lengths))
    equal = DraftController(IterCost.from_cost_model(L40S), ACC.survival)
    assert shadow(v, np.arange(4)).tolist() == equal(v, np.arange(4)).tolist()
    assert shadow.mix == 1.0


def test_memory_share_charges_long_requests_more():
    ctl = DraftController(IterCost.from_cost_model(L40S), ACC.survival, load_share="memory")
    v = make_view([RUNNING, RUNNING, FINISHED], [900, 2900, 500])
    ctl(v, np.array([0, 1]))
    assert ctl._w.tolist() == pytest.approx([0.25, 0.75, 0.0])


def test_per_batch_choice_is_the_best_single_draft_length_for_throughput():
    cost = IterCost.from_cost_model(L40S)
    ctl = DraftController(cost, ACC.survival, per_batch=True)
    gen = np.array([200, 1500, 4000, 7000, 7500])
    v = make_view([RUNNING] * 5, gen)
    k = ctl(v, np.arange(5))
    assert len(set(k.tolist())) == 1
    ctx = gen + 100
    sparse = np.minimum(ctx, np.maximum(192, (ctx * 0.05).astype(int)))

    def seconds_per_token(kk):          # one cycle of the whole batch, written out
        tau = ACC.tau(kk)
        if kk == 0:
            return (6.2e-3 + 5 * 24.4e-6 + 0.159e-6 * ctx.sum()) / 5
        return ((kk + 2) * 6.2e-3 + 5 * (2 * kk + 1) * 24.4e-6 + 0.159e-6 * (ctx.sum() + kk * sparse.sum())) / (5 * tau)
    assert k[0] == min(K_CHOICES, key=seconds_per_token)


def test_weights_are_recomputed_at_events_and_epochs_only():
    ctl = DraftController(IterCost.from_cost_model(L40S), ACC.survival)
    v = make_view([RUNNING, RUNNING, QUEUED], [10, 10, 0])
    for it in (0, 1, 31):
        v.iteration = it
        ctl(v, np.array([0]))
    assert ctl.refreshes == 1
    v.iteration = 32
    ctl(v, np.array([0]))
    assert ctl.refreshes == 2
    v.status = np.array([RUNNING, FINISHED, QUEUED])
    ctl(v, np.array([0]))
    assert ctl.refreshes == 3


def test_iterations_per_token():
    ctl = DraftController(IterCost.from_cost_model(L40S), ACC.survival)
    v = make_view([RUNNING, RUNNING, QUEUED], [10, 10, 0], draft_len=[0, 6, 0])
    r = ctl.iterations_per_token(v)
    assert r[0] == 1.0 and r[1] == pytest.approx(8 / ACC.tau(6)) and r[2] == pytest.approx((1.0 + r[1]) / 2)


def test_controller_arguments_are_checked():
    cost = IterCost.from_cost_model(L40S)
    with pytest.raises(ValueError, match="predictor"):
        DraftController(cost, ACC.survival, weights="shadow")
    with pytest.raises(ValueError, match="weights"):
        DraftController(cost, ACC.survival, weights="other")
    with pytest.raises(ValueError, match="engine_cost"):
        P.make_policy("A10", 4, survival=ACC.survival)
    with pytest.raises(ValueError, match="true_lengths"):
        P.make_policy("A13", 4, engine_cost=cost, survival=ACC.survival)
    with pytest.raises(ValueError, match="unknown arm"):
        P.make_policy("A99", 4)


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(3)
    base = rng.lognormal(6.6, 0.6, 12)
    lengths = np.clip((base[:, None] * rng.lognormal(0, 0.35, (12, 4))).astype(int), 20, 2048).ravel()
    groups = np.repeat(np.arange(12), 4)
    prompts = np.full(48, 80)
    cost = IterCost.from_cost_model(L40S)
    cfg = SimConfig(limit=24, kv_budget=20_000, cost=L40S, acceptance=ACC, token_cap=2048, engine=cost)
    return lengths, groups, prompts, cost, cfg


@pytest.mark.parametrize("arm", ["A9", "A10", "A11", "A12", "A13"])
def test_adaptive_arms_run(toy, arm):
    lengths, groups, prompts, cost, cfg = toy
    kw = dict(true_lengths=lengths, predictor=P.Clairvoyant(lengths), engine_cost=cost, survival=ACC.survival)
    r = simulate(prompts, lengths, groups, P.make_policy(arm, 48, **kw), cfg)
    assert r.tokens == lengths.sum() and np.all(r.finish_iteration >= 0)
    if arm in ("A9", "A10"):
        # the plan's check for Task 15: draft control alone is never more than 3% slower than the
        # better of plain decoding and fixed draft length 6
        base = min(simulate(prompts, lengths, groups, P.make_policy(a, 48), cfg).makespan_s for a in ("A0", "A1"))
        assert r.makespan_s <= 1.03 * base


def test_per_batch_override_gives_one_draft_length_per_decision(toy):
    lengths, groups, prompts, cost, cfg = toy
    pol = P.make_policy("A12", 48, predictor=P.Clairvoyant(lengths), engine_cost=cost, survival=ACC.survival,
                        per_batch=True)
    assert pol.draft_fn.per_batch
    r = simulate(prompts, lengths, groups, pol, cfg)
    assert r.tokens == lengths.sum()
