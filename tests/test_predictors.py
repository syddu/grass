import numpy as np
import pytest
from scipy.stats import norm

from grass import predictors as PR

MODEL = PR.LengthModel(mu=8.5, sigma_b=0.7, sigma_w=0.35, train_cap=16384, n_groups=0, n_censored=0,
                       loglik=0.0, source="test")
CAP = 8192


def draw(model, n_groups, k, rng):
    u = rng.normal(0, model.sigma_b, (n_groups, 1))
    return np.maximum(np.exp(model.mu + u + rng.normal(0, model.sigma_w, (n_groups, k))), 1.0)


def lognormal_capped_mean(m, s, cap, lower=1.0):
    """E[min(L, cap) | L > lower] and P(L >= cap | L > lower) for log L ~ N(m, s^2), in closed form."""
    a, b = (np.log(lower) - m) / s, (np.log(cap) - m) / s
    part = np.exp(m + s * s / 2) * (norm.cdf(b - s) - norm.cdf(a - s))
    return (part + cap * norm.sf(b)) / norm.sf(a), norm.sf(b) / norm.sf(a)


def test_fit_recovers_parameters_under_censoring():
    rng = np.random.default_rng(0)
    true = PR.LengthModel(8.6, 0.7, 0.35, 16384, 0, 0, 0.0, "t")
    x = draw(true, 600, 8, rng)
    m = PR.fit_length_model(np.minimum(x, 16384).round(), 16384, "synthetic")
    assert m.n_censored > 100                      # the cap really bites in this test
    assert m.mu == pytest.approx(true.mu, abs=0.08)
    assert m.sigma_b == pytest.approx(true.sigma_b, rel=0.10)
    assert m.sigma_w == pytest.approx(true.sigma_w, rel=0.06)
    # ignoring the censoring would get it wrong: the naive mean of the capped logs is clearly lower
    assert np.log(np.minimum(x, 16384)).mean() < true.mu - 0.03


def test_no_information_gives_the_marginal():
    e, p = PR.predict_lengths(MODEL, np.array([0, 0, 1]), np.zeros(3), np.zeros(3, bool), CAP)
    want_e, want_p = lognormal_capped_mean(MODEL.mu, np.hypot(MODEL.sigma_b, MODEL.sigma_w), CAP)
    assert e == pytest.approx(want_e, rel=1e-4) and p == pytest.approx(want_p, rel=1e-4)


def test_finished_siblings_shift_the_estimate_as_the_normal_posterior_says():
    # 3 finished siblings (no cap involved), one queued: conjugate normal update in closed form
    lens = np.array([900.0, 1100.0, 1000.0])
    gen = np.r_[lens, 0.0]
    fin = np.array([True, True, True, False])
    e, p = PR.predict_lengths(MODEL, np.zeros(4, int), gen, fin, token_cap=10**7)
    sb2, sw2, n = MODEL.sigma_b**2, MODEL.sigma_w**2, 3
    post_var = 1 / (1 / sb2 + n / sw2)
    post_mean = post_var * (np.log(lens) - MODEL.mu).sum() / sw2
    assert e[3] == pytest.approx(np.exp(MODEL.mu + post_mean + (post_var + sw2) / 2), rel=1e-3)
    assert e[:3].tolist() == lens.tolist() and p[:3].tolist() == [0, 0, 0]
    # group-blind: the queued request learns nothing from them
    eb, _ = PR.predict_lengths(MODEL, np.zeros(4, int), gen, fin, token_cap=10**7, group_aware=False)
    assert eb[3] == pytest.approx(np.exp(MODEL.mu + (sb2 + sw2) / 2), rel=1e-3)


def test_own_progress_is_a_truncation_and_blind_equals_aware_for_singletons():
    gen = np.array([0.0, 500.0, 4000.0, 8000.0])
    group = np.arange(4)
    e, p = PR.predict_lengths(MODEL, group, gen, np.zeros(4, bool), CAP)
    eb, pb = PR.predict_lengths(MODEL, np.zeros(4, int), gen, np.zeros(4, bool), CAP, group_aware=False)
    assert np.allclose(e, eb) and np.allclose(p, pb)
    s = np.hypot(MODEL.sigma_b, MODEL.sigma_w)
    for i, g in enumerate(gen):
        want_e, want_p = lognormal_capped_mean(MODEL.mu, s, CAP, lower=max(g, 1.0))
        assert e[i] == pytest.approx(want_e, rel=1e-3) and p[i] == pytest.approx(want_p, rel=1e-3)
    assert np.all(np.diff(p) > 0) and np.all(e > gen) and np.all(e <= CAP)


def test_running_siblings_carry_information_that_seer_ignores():
    # one short sibling finished, three others far past it and still running: the queued request
    # should be predicted long, not short
    gen = np.array([300.0, 5000.0, 5000.0, 5000.0, 0.0])
    fin = np.array([True, False, False, False, False])
    e, _ = PR.predict_lengths(MODEL, np.zeros(5, int), gen, fin, CAP)
    alone, _ = PR.predict_lengths(MODEL, np.zeros(2, int), np.array([300.0, 0.0]), np.array([True, False]), CAP)
    assert e[4] > 2 * alone[1] and alone[1] < 1500


def test_cap_handling_for_finished_and_stopped_requests():
    gen = np.array([8192.0, 8192.0, 100.0])
    e, p = PR.predict_lengths(MODEL, np.zeros(3, int), gen, np.array([True, False, True]), CAP)
    assert e.tolist() == [8192.0, 8192.0, 100.0] and p.tolist() == [1.0, 1.0, 0.0]


def test_cap_probabilities_are_calibrated_on_data_from_the_model():
    # A synchronized rollout observed after T iterations: every request has min(L, T) tokens.
    # Tolerances allow for clustering: the 8 responses of a prompt share most of their outcome, so a
    # decile of about 3,700 requests carries the information of roughly 500 prompts (two standard
    # errors of its cap-hit rate are about 0.04), and the whole sample that of about 6,000.
    rng = np.random.default_rng(1)
    n_groups, k, T = 6000, 8, 2500
    L = draw(MODEL, n_groups, k, rng).round()
    group = np.repeat(np.arange(n_groups), k)
    true_len = L.ravel()
    gen = np.minimum(true_len, T)
    fin = true_len <= T
    hit = true_len >= CAP
    live = ~fin
    out = {}
    for aware in (True, False):
        e, p = PR.predict_lengths(MODEL, group, gen, fin, CAP, group_aware=aware)
        out[aware] = p
        assert p[live].mean() == pytest.approx(hit[live].mean(), abs=0.012)
        assert e[live].mean() == pytest.approx(np.minimum(true_len, CAP)[live].mean(), rel=0.005)
        if aware:    # the blind prediction is one value for all live requests here: nothing to bin
            for chunk in np.array_split(np.argsort(p[live], kind="stable"), 10):
                assert abs(p[live][chunk].mean() - hit[live][chunk].mean()) < 0.04
    # Sibling information sharpens the cap-hit forecast. Early in the rollout (T = 2,500, when most
    # siblings of a long prompt are still running) the Brier score improves by about 15%.
    brier = lambda q: float(((q - hit) ** 2)[live].mean())
    assert brier(out[True]) < 0.9 * brier(out[False])


def test_model_roundtrip_and_icc(tmp_path):
    MODEL.to_json(tmp_path / "m.json")
    assert PR.LengthModel.from_json(tmp_path / "m.json") == MODEL
    assert MODEL.icc == pytest.approx(0.49 / (0.49 + 0.1225))


def test_quantile_of_the_predictive_distribution():
    # A request with nothing shown and no siblings: the predictive is the marginal log-normal, so its
    # quantiles are known in closed form. A quantile above the mass below the cap is the cap itself.
    s = np.hypot(MODEL.sigma_b, MODEL.sigma_w)
    p_below_cap = norm.cdf((np.log(CAP) - MODEL.mu) / s)
    for q in (0.25, 0.5):
        assert q < p_below_cap
        got, _ = PR.predict_lengths(MODEL, np.array([0]), np.array([0]), np.array([False]), CAP, quantile=q)
        assert got[0] == pytest.approx(np.exp(MODEL.mu + s * norm.ppf(q)), rel=2e-3)
    high, p_cap = PR.predict_lengths(MODEL, np.array([0]), np.array([0]), np.array([False]), CAP, quantile=0.99)
    assert high[0] == CAP and p_cap[0] == pytest.approx(1 - p_below_cap, abs=1e-3)
    # siblings that finished short pull the upper quantile down, and it stays above the mean
    group, gen = np.zeros(5, int), np.array([900, 1000, 1100, 1000, 0])
    fin = np.array([True, True, True, True, False])
    mean, _ = PR.predict_lengths(MODEL, group, gen, fin, CAP)
    q90, _ = PR.predict_lengths(MODEL, group, gen, fin, CAP, quantile=0.9)
    alone, _ = PR.predict_lengths(MODEL, group, gen, fin, CAP, group_aware=False, quantile=0.9)
    assert mean[4] < q90[4] < alone[4]
    assert np.array_equal(q90[:4], gen[:4])      # finished requests keep their own length
