"""Length predictors that use censored information (plan Task 6; arms A6 and A7).

Model. For response ``j`` of prompt ``i``, ``log L_ij = mu + u_i + e_ij`` with a prompt effect
``u_i ~ N(0, sigma_b^2)`` and a residual ``e_ij ~ N(0, sigma_w^2)``. ``L`` is the length the response
would reach without a token cap; a response that reaches the cap is right-censored there.

What the predictor may use during a rollout, and how each piece enters:

* a finished sibling below the cap is an exact observation of its ``L``;
* a sibling stopped by the cap says ``L >= cap``;
* an unfinished request with ``g`` tokens so far says ``L > g`` (its own progress included);
* a request with no tokens yet says nothing.

The posterior of ``u_i`` given all of that is computed on a fixed grid, and the prediction for an
unfinished request is the mean of ``min(L, cap)`` and the probability of ``L >= cap`` under its
predictive distribution, conditional on its own progress. The group-blind variant (arm A6) is the
same computation with every request treated as its own group, so it uses the request's own progress
and nothing from its siblings; the difference between A6 and A7 is therefore exactly the sibling
information.

Choices that change the numbers:

* Lengths are modelled as log-normal. Whether that is adequate is checked by the calibration table of
  ``eval_predictors.py`` (expected against observed cap-hit rate by decile), not assumed.
* ``L > g`` is used as ``log L > log g``; the off-by-one against ``L >= g + 1`` is ignored.
* The model is fitted on lengths censored at the trace cap (16,384) by maximum marginal likelihood.
  Integrals over ``u`` use the trapezoid rule on an even grid, for the fit and for prediction.
* Prompt length and prompt text are not used.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr, logsumexp, ndtr

from grass.sim.simulator import FINISHED, View

_HALF_LOG_2PI = 0.5 * np.log(2 * np.pi)


@dataclass(frozen=True)
class LengthModel:
    mu: float          # mean of log length
    sigma_b: float     # standard deviation of the prompt effect
    sigma_w: float     # standard deviation within a prompt
    train_cap: int     # lengths at or above this were treated as censored in the fit
    n_groups: int
    n_censored: int
    loglik: float
    source: str

    @property
    def icc(self) -> float:
        """Share of the variance of log length that lies between prompts, under the model."""
        return self.sigma_b**2 / (self.sigma_b**2 + self.sigma_w**2)

    def to_json(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def from_json(cls, path: Path) -> "LengthModel":
        return cls(**json.loads(Path(path).read_text()))


def _grid(sigma_b: float, n: int, half_width: float = 6.0) -> tuple[np.ndarray, np.ndarray]:
    """Grid over the prompt effect and the log of prior density times trapezoid weight."""
    u = np.linspace(-half_width * sigma_b, half_width * sigma_b, n)
    w = np.full(n, u[1] - u[0])
    w[[0, -1]] *= 0.5
    log_prior = -0.5 * (u / sigma_b) ** 2 - np.log(sigma_b) - _HALF_LOG_2PI + np.log(w)
    return u, log_prior


def marginal_loglik(mu: float, sigma_b: float, sigma_w: float, log_len: np.ndarray, censored: np.ndarray,
                    n_grid: int = 161) -> float:
    """Log-likelihood of a groups x samples array of log lengths, censored entries being lower bounds."""
    u, log_prior = _grid(sigma_b, n_grid)
    z = (log_len[:, :, None] - mu - u[None, None, :]) / sigma_w
    ll = np.where(censored[:, :, None], log_ndtr(-z), -0.5 * z**2 - np.log(sigma_w) - _HALF_LOG_2PI)
    return float(logsumexp(ll.sum(axis=1) + log_prior[None, :], axis=1).sum())


def fit_length_model(lengths: np.ndarray, cap: int, source: str) -> LengthModel:
    """Maximum marginal likelihood fit on a balanced groups x samples array of lengths.

    Entries at or above ``cap`` are treated as right-censored at ``cap``. (A response that stopped by
    itself at exactly ``cap`` tokens is thereby also treated as censored; in 16,384-token traces that
    is at most a handful of responses.)
    """
    x = np.asarray(lengths, dtype=float)
    if x.ndim != 2 or x.shape[0] < 4 or x.shape[1] < 2:
        raise ValueError("need a groups x samples array with at least 4 groups and 2 samples")
    if np.any(x < 1):
        raise ValueError("lengths must be at least 1")
    censored = x >= cap
    y = np.log(np.minimum(x, cap))
    # starting point: moments of the censored values (biased towards small variances, good enough)
    k = y.shape[1]
    msw = y.var(axis=1, ddof=1).mean()
    msb = k * y.mean(axis=1).var(ddof=1)
    sb0 = np.sqrt(max((msb - msw) / k, 1e-4))
    sw0 = np.sqrt(max(msw, 1e-4))

    def nll(p: np.ndarray) -> float:
        return -marginal_loglik(p[0], np.exp(p[1]), np.exp(p[2]), y, censored)

    res = minimize(nll, np.array([y.mean(), np.log(sb0), np.log(sw0)]), method="Nelder-Mead",
                   options={"xatol": 1e-5, "fatol": 1e-6, "maxiter": 2000})
    if not res.success:
        raise RuntimeError(f"length model fit did not converge: {res.message}")
    return LengthModel(mu=float(res.x[0]), sigma_b=float(np.exp(res.x[1])), sigma_w=float(np.exp(res.x[2])),
                       train_cap=int(cap), n_groups=int(x.shape[0]), n_censored=int(censored.sum()),
                       loglik=float(-res.fun), source=source)


def predict_lengths(model: LengthModel, group: np.ndarray, generated: np.ndarray, finished: np.ndarray,
                    token_cap: int, group_aware: bool = True, n_grid: int = 121,
                    quantile: Optional[float] = None) -> tuple[np.ndarray, np.ndarray]:
    """Expected final length under ``token_cap`` and cap-hit probability, for every request.

    ``generated`` is the number of tokens so far and ``finished`` says which requests are done. For a
    finished request the answer is its own length and whether it reached the cap. With ``quantile``
    the first value is that quantile of the predictive distribution of ``min(L, cap)`` in place of
    its mean: 0.9 asks how long the request could plausibly still become, which is what a scheduler
    needs when one underestimated request delays the whole batch.
    """
    group = np.asarray(group)
    gen = np.asarray(generated, dtype=float)
    fin = np.asarray(finished, dtype=bool)
    n = len(gen)
    if not group_aware:
        gid = np.arange(n)
    else:
        _, gid = np.unique(group, return_inverse=True)
    u, log_prior = _grid(model.sigma_b, n_grid)
    m = model.mu + u                                   # mean of log length at each grid point
    s = model.sigma_w
    log_cap = np.log(token_cap)
    at_cap = gen >= token_cap
    lower = np.log(np.maximum(np.minimum(gen, token_cap), 1.0))   # log of what the request has shown

    z_low = (lower[:, None] - m[None, :]) / s
    log_s_low = log_ndtr(-z_low)                       # log P(L > shown | u)
    exact = fin & ~at_cap
    contrib = np.where(exact[:, None], -0.5 * z_low**2, log_s_low)
    contrib[(gen < 1) & ~fin] = 0.0                    # nothing shown yet
    log_post = np.tile(log_prior, (int(gid.max()) + 1, 1))
    np.add.at(log_post, gid, contrib)

    # Predictive for request j: weights are the group posterior without j's own term, the numerator
    # integrates min(L, cap) over L > shown, the denominator is P(L > shown).
    log_w = log_post[gid] - contrib
    log_w -= log_w.max(axis=1, keepdims=True)
    w = np.exp(log_w)
    z_cap = (log_cap - m[None, :]) / s
    s_cap = ndtr(-z_cap)                               # P(L >= cap | u)
    below = np.exp(m[None, :] + 0.5 * s * s) * (ndtr(-(z_low - s)) - ndtr(-(z_cap - s)))   # E[L; shown < L < cap]
    below = np.maximum(below, 0.0)
    den = (w * np.exp(log_s_low)).sum(axis=1)
    num = (w * (below + token_cap * s_cap)).sum(axis=1)
    p_num = (w * s_cap).sum(axis=1)
    ok = den > 0
    expected = np.where(ok, num / np.where(ok, den, 1.0), float(token_cap))
    p_cap = np.where(ok, p_num / np.where(ok, den, 1.0), 1.0)
    floor = np.minimum(gen + 1.0, token_cap)
    if quantile is not None:
        # smallest x with P(L <= x | L > shown, siblings) >= quantile, by bisection on log x
        s_low = np.exp(log_s_low)
        lo, hi = lower.copy(), np.full(n, log_cap)
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            cdf = (w * np.maximum(ndtr((mid[:, None] - m[None, :]) / s) - (1.0 - s_low), 0.0)).sum(axis=1)
            below_q = cdf < quantile * den
            lo, hi = np.where(below_q, mid, lo), np.where(below_q, hi, mid)
        expected = np.where(ok & (p_cap < 1.0 - quantile), np.exp(hi), float(token_cap))
    expected = np.clip(expected, floor, token_cap)
    p_cap = np.clip(p_cap, 0.0, 1.0)

    expected = np.where(fin, np.minimum(gen, token_cap), expected)
    p_cap = np.where(fin, at_cap.astype(float), p_cap)
    still_at_cap = at_cap & ~fin                       # reached the cap, not yet marked finished
    expected = np.where(still_at_cap, float(token_cap), expected)
    p_cap = np.where(still_at_cap, 1.0, p_cap)
    return expected, p_cap


@dataclass
class CensoredPredictor:
    """``grass.policies.Predictor`` backed by a fitted ``LengthModel`` (group-aware: A7, blind: A6)."""

    model: LengthModel
    group_aware: bool = True
    n_grid: int = 121
    quantile: Optional[float] = None     # None: predicted mean length; else that predictive quantile
    _key: Optional[tuple] = None
    _value: Optional[tuple[np.ndarray, np.ndarray]] = None

    def predict(self, view: View) -> tuple[np.ndarray, np.ndarray]:
        fin = view.status == FINISHED
        # a policy asks several times per iteration; the answer depends only on these
        key = (view.token_cap, view.generated.tobytes(), fin.tobytes(), view.group.tobytes())
        if key != self._key:
            self._value = predict_lengths(self.model, view.group, view.generated, fin, view.token_cap,
                                          self.group_aware, self.n_grid, self.quantile)
            self._key = key
        return self._value
