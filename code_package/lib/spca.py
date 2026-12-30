"""Supervised PCA (SPCA) risk premia of observable factors.

The estimator of Giglio, Xiu and Zhang (2025, "Test Assets and Weak Factors", Journal of
Finance), with the inference of Giglio and Xiu (2021, "Asset Pricing with Omitted Factors",
Journal of Political Economy). It is applied factor by factor: each high-minus-low return
``g_t`` is a candidate observable factor, and the tercile portfolios of the same construction
are the test assets ``r_t``. Used by ``21_figures_spca.py``.

What is estimated
-----------------
Let ``R`` be the ``N x T`` matrix of test-asset returns, ``Rbar`` its time-demeaned version,
``g`` the ``d x T`` observable factor(s) and ``gbar`` the demeaned factors. SPCA extracts
latent factors one at a time. At step ``k``, with residual matrices ``R_0`` (initially
``Rbar``) and ``g_0`` (initially ``gbar``):

1. **Supervision.** Each test asset is scored by the largest absolute correlation of its row
   of ``R_0`` with the rows of ``g_0``, and the top decile is kept: the ``N_0 = ceil(0.10 N)``
   assets with the highest score.
2. **Extraction.** The leading singular triple ``(u, s, v)`` of the selected rows of ``R_0``
   gives the step's latent factor ``v`` (a unit-norm ``T``-vector), its eigenvalue ``s^2``,
   its loadings ``u / s`` on the selected assets (zero elsewhere), its risk premium
   ``gamma_k = u' m_0 / s``, where ``m_0`` holds the residual average returns of the selected
   assets, and the exposure of the observable factor ``eta_k = g_0 v``.
3. **Projection.** ``v`` is projected out of ``R_0`` and ``g_0``, and ``R_0 v gamma_k`` out of
   ``m_0``, before the next step.

With ``K`` latent factors the risk premium of the observable factor is
``Gamma = sum_k eta_k gamma_k`` and its pricing error is ``alpha = mean(g) - Gamma``. The
mimicking (hedging) portfolio of ``g`` has weights ``w = gbar fbar' (fbar fbar')^{-1} B`` on
the test assets, where ``B`` stacks the ``K`` loading vectors, ``f = B R`` are the
factor-portfolio returns and ``fbar`` their demeaned version; ``w r_t`` is the projection of
``g_t`` on the latent factors. The SDF weights are ``b = mean(f)' (fbar fbar' / T)^{-1} B``,
the tangency portfolio of the ``K`` factor portfolios. The first ``K`` steps do not depend on
how many steps follow, so one run of ``K_MAX`` steps yields every ``K``. Everything above is
invariant to the sign of each singular triple.

Out-of-sample design
--------------------
The same protocol as the recursive RP-PCA evaluation of ``09_latent_factors.py``.

* **Recursive, expanding, never rolling.** The first estimation window is the first
  ``OOS_WINDOW = 120`` months. For each month ``t`` from month 121 to the last, SPCA is
  re-estimated on every observation strictly before ``t``, and the estimates price and hedge
  month ``t``. Nothing from month ``t`` or later enters the estimate applied to it.
* **What is re-estimated each month.** Everything: the correlation screen and the selected
  assets at every step, the latent factors and their loadings, the mimicking weights ``w``,
  the SDF weights ``b``, the means used to demean, and the benchmark weights below.
* **What is held fixed.** The test-asset menu, the selection share (top decile), and the
  number of latent factors ``K``.
* **Out-of-sample R-squared of the hedging portfolio.** With ``w_{t-1}``, ``gbar_{t-1}`` and
  ``rbar_{t-1}`` estimated on months before ``t``, the hedging portfolio's forecast of the
  factor is ``ghat_t = gbar_{t-1} + w_{t-1} (r_t - rbar_{t-1})``, and

      R^2_OOS = 1 - sum_t (g_t - ghat_t)^2 / sum_t (g_t - gbar_{t-1})^2,

  the sums running over the evaluation months (and over observable factors). The benchmark
  is the factor's own historical mean, so ``R^2_OOS`` is the share of the factor's
  out-of-sample variation around its prior mean that the recursively estimated hedging
  portfolio tracks. It can go negative.
* **Out-of-sample Sharpe ratio of the SPCA SDF.** The realized month-``t`` return on the
  tangency portfolio of the latent factors formed at ``t-1``, ``b_{t-1}' r_t``, averaged and
  divided by its own standard deviation (divisor ``T - 1``), annualized by ``sqrt(12)``.
* **Out-of-sample Sharpe ratio of the observable factor.** The benchmark: the realized
  return on the mean-variance position in the observable factor(s) formed at ``t-1``,
  ``(gbar gbar' / t)^{-1} mean(g)`` estimated on months before ``t``, applied to ``g_t``,
  with the same Sharpe ratio. With one factor the position is the factor scaled by
  ``mean / variance``, so it is long when the factor's historical mean is positive.

Inference
---------
The asymptotic variance of ``Gamma`` and of ``alpha`` is the Newey-West (1987) estimator of
Giglio and Xiu (2021, Theorems 2 and 3), with Bartlett weights and bandwidth
``floor(4 (T/100)^(2/9))`` (``lib.inference.newey_west_lags``). The two-sided p-value of
``Gamma`` refers the t-statistic to a Student t distribution with ``N - 2`` degrees of
freedom, ``N`` the number of test assets. For a single observable factor the Wald statistic
of ``H_0: eta = 0`` is referred to a chi-squared distribution with ``K`` degrees of freedom.

Conventions
-----------
* Returns enter in monthly decimal units; nothing is annualized before estimation. Risk
  premia and pricing errors are monthly.
* The panel must be balanced: ``estimate_panel`` raises if any return is missing.
* The selection share, ``K_MAX`` and the first estimation window are module constants.

Nothing here is stochastic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .inference import newey_west_lags

__all__ = [
    "SELECT_SHARE", "K_MAX", "OOS_WINDOW", "MONTHS",
    "SPCAPath", "SPCAFit", "Recursive", "FactorResult",
    "top_decile", "select_assets", "spca_path", "mimicking_and_sdf", "spca_fit",
    "newey_west_cross", "out_of_sample_recursive", "eigenvalue_shares", "pca_eigenvalues",
    "estimate_factor", "estimate_panel",
]

#: Share of the test assets retained at each step: the top decile by absolute correlation.
SELECT_SHARE = 0.10

#: Largest number of latent factors.
K_MAX = 7

#: First recursive estimation window, in months: ten years, as in the RP-PCA evaluation.
OOS_WINDOW = 120

#: Months per year, for annualizing Sharpe ratios.
MONTHS = 12


def top_decile(n_assets: int, share: float = SELECT_SHARE) -> int:
    """``N_0 = ceil(share * N)``, at least one asset."""
    return max(1, math.ceil(round(share * n_assets, 10)))


# ======================================================================================
# The estimator
# ======================================================================================
def select_assets(scores: np.ndarray, n_select: int) -> np.ndarray:
    """Boolean mask of the ``n_select`` assets with the largest ``scores``.

    An asset is kept when its score is at least the ``n_select``-th largest, so an exact tie
    at the threshold keeps every tied asset. With ``n_select >= N`` every asset is kept.
    """
    n = len(scores)
    if n_select >= n:
        return np.ones(n, dtype=bool)
    return scores >= np.sort(scores)[n - n_select]


def _abs_correlation(R0: np.ndarray, g0: np.ndarray) -> np.ndarray:
    """Largest absolute correlation of each row of ``R0`` with the rows of ``g0``."""
    Rc = R0 - R0.mean(axis=1, keepdims=True)
    gc = g0 - g0.mean(axis=1, keepdims=True)
    cross = Rc @ gc.T
    norms = np.sqrt(np.outer((Rc ** 2).sum(axis=1), (gc ** 2).sum(axis=1)))
    return np.max(np.abs(cross / norms), axis=1)


@dataclass
class SPCAPath:
    """The ``k_max`` sequential SPCA steps on one sample, for one ``N_0``.

    Per-step quantities are stored in step order; the first ``K`` steps do not depend on
    ``k_max``. ``loadings`` is ``k_max x N`` (zero on unselected assets), ``factors`` is
    ``k_max x T`` (unit-norm rows), ``eta`` is ``d x k_max``.
    """

    n_select: int
    selected: np.ndarray
    eigenvalues: np.ndarray
    loadings: np.ndarray
    gamma: np.ndarray
    eta: np.ndarray
    factors: np.ndarray


def spca_path(R: np.ndarray, g: np.ndarray, n_select: int, k_max: int) -> SPCAPath:
    """Run ``k_max`` SPCA steps on ``R`` (``N x T``) and ``g`` (``d x T``).

    The leading singular triple is taken from the thin singular value decomposition of the
    selected rows of the residual return matrix.
    """
    N, T = R.shape
    d = g.shape[0]
    R0 = R - R.mean(axis=1, keepdims=True)
    g0 = g - g.mean(axis=1, keepdims=True)
    m0 = R.mean(axis=1)

    selected = np.zeros((k_max, N), dtype=bool)
    eigenvalues = np.zeros(k_max)
    loadings = np.zeros((k_max, N))
    gamma = np.zeros(k_max)
    eta = np.zeros((d, k_max))
    factors = np.zeros((k_max, T))

    for k in range(k_max):
        keep = select_assets(_abs_correlation(R0, g0), n_select)
        U, S, Vt = np.linalg.svd(R0[keep], full_matrices=False)
        u, s, v = U[:, 0], S[0], Vt[0]

        selected[k] = keep
        eigenvalues[k] = s ** 2
        loadings[k, keep] = u / s
        gamma[k] = u @ m0[keep] / s
        eta[:, k] = g0 @ v
        factors[k] = v

        Rv = R0 @ v
        g0 = g0 - np.outer(g0 @ v, v)
        m0 = m0 - Rv * gamma[k]
        R0 = R0 - np.outer(Rv, v)

    return SPCAPath(n_select, selected, eigenvalues, loadings, gamma, eta, factors)


def newey_west_cross(x: np.ndarray, y: np.ndarray, lags: int) -> np.ndarray:
    """Newey-West long-run cross-moment ``Pi_xy`` of the rows of ``x`` (``T x p``) and ``y``.

    ``(1/T) [sum_t x_t y_t' + sum_{s=1}^{L} (1 - s/(L+1)) sum_{t>=s} (x_t y_{t-s}' +
    x_{t-s} y_t')]``, uncentered: the inputs are moment conditions with mean zero.
    """
    T = x.shape[0]
    out = x.T @ y
    for s in range(1, lags + 1):
        weight = 1.0 - s / (lags + 1.0)
        out = out + weight * (x[s:].T @ y[:-s] + x[:-s].T @ y[s:])
    return out / T


@dataclass
class SPCAFit:
    """SPCA with ``K`` latent factors on one sample, and what the figures use from it.

    Monthly units throughout. ``risk_premium``, ``alpha`` and the inference arrays have one
    entry per observable factor; ``mimicking`` is ``d x N``; ``sdf`` is ``N``.
    """

    K: int
    n_select: int
    path: SPCAPath
    risk_premium: np.ndarray
    alpha: np.ndarray
    mimicking: np.ndarray
    sdf: np.ndarray
    r2: float
    sharpe: float
    n_assets_used: int
    lags: Optional[int] = None
    se: Optional[np.ndarray] = None
    tstat: Optional[np.ndarray] = None
    pvalue: Optional[np.ndarray] = None
    alpha_se: Optional[np.ndarray] = None
    wald: Optional[float] = None
    wald_pvalue: Optional[float] = None

    @property
    def eigenvalues(self) -> np.ndarray:
        """Eigenvalue ``s_k^2`` of each of the ``K`` steps."""
        return self.path.eigenvalues[: self.K]


def mimicking_and_sdf(R: np.ndarray, g: np.ndarray, B: np.ndarray):
    """Mimicking-portfolio weights (``d x N``) and SDF weights (``N``) from loadings ``B``.

    ``B`` (``K x N``) stacks the loadings of the latent factors; ``R`` and ``g`` are the
    returns the weights are estimated on.
    """
    T = R.shape[1]
    f = B @ R
    fbar = f - f.mean(axis=1, keepdims=True)
    gbar = g - g.mean(axis=1, keepdims=True)
    ff = fbar @ fbar.T
    mimicking = gbar @ fbar.T @ np.linalg.solve(ff, B)
    sdf = f.mean(axis=1) @ np.linalg.solve(ff / T, B)
    return mimicking, sdf


def spca_fit(R: np.ndarray, g: np.ndarray, n_select: int, K: int,
             variance: bool = True) -> SPCAFit:
    """SPCA estimates with ``K`` latent factors and ``N_0 = n_select``.

    ``R`` is ``N x T`` and ``g`` is ``d x T``, both monthly. ``r2`` is the in-sample
    time-series ``R^2`` of the mimicking portfolio, pooled over the observable factors;
    ``sharpe`` is the in-sample monthly Sharpe ratio ``|b' mu| / sqrt(b' Sigma b)`` of the
    SDF portfolio, with the sample covariance (divisor ``T - 1``); ``n_assets_used`` is the
    number of test assets selected at any of the ``K`` steps. With ``variance``, the
    Newey-West inference of the module docstring is added.
    """
    N, T = R.shape
    d = g.shape[0]
    path = spca_path(R, g, n_select, K)
    eta, gamma = path.eta, path.gamma
    risk_premium = eta @ gamma
    alpha = g.mean(axis=1) - risk_premium
    mimicking, sdf = mimicking_and_sdf(R, g, path.loadings)

    Rbar = R - R.mean(axis=1, keepdims=True)
    gbar = g - g.mean(axis=1, keepdims=True)
    r2 = 1.0 - np.sum((gbar - mimicking @ Rbar) ** 2) / np.sum(gbar ** 2)
    mu = R.mean(axis=1)
    sharpe = float(abs(sdf @ mu) / np.sqrt(sdf @ np.cov(R) @ sdf))

    fit = SPCAFit(K=K, n_select=n_select, path=path, risk_premium=risk_premium, alpha=alpha,
                  mimicking=mimicking, sdf=sdf, r2=float(r2), sharpe=sharpe,
                  n_assets_used=int(np.count_nonzero(sdf)))
    if not variance:
        return fit

    lags = newey_west_lags(T)
    V = path.factors.T                           # T x K, unit-norm columns
    W = (gbar - eta @ path.factors).T            # T x d, residual of g on the latent factors
    Z = np.einsum("tk,td->tkd", V, W).reshape(T, K * d)   # rows vec(w_t v_t'), column-major
    pi11 = newey_west_cross(Z, Z, lags)
    pi12 = newey_west_cross(Z, V, lags)
    pi22 = newey_west_cross(V, V, lags)
    pi13 = newey_west_cross(Z, W, lags)
    pi33 = newey_west_cross(W, W, lags)

    sigma_v_inv = np.linalg.inv(V.T @ V / T)
    M = np.kron(gamma[None, :] @ sigma_v_inv, np.eye(d))  # d x Kd
    avar = np.diag(M @ pi11 @ M.T + M @ pi12 @ eta.T + (M @ pi12 @ eta.T).T
                   + eta @ pi22 @ eta.T) / T
    avar_alpha = np.diag(M @ pi11 @ M.T - M @ pi13 - (M @ pi13).T + pi33) / T

    fit.lags = lags
    fit.se = np.sqrt(avar)
    fit.tstat = risk_premium / fit.se
    fit.pvalue = 2.0 * stats.t.cdf(-np.abs(fit.tstat), N - 2)
    fit.alpha_se = np.sqrt(avar_alpha)
    if d == 1:
        middle = sigma_v_inv @ pi11 @ sigma_v_inv
        fit.wald = (T * eta @ np.linalg.solve(middle, eta.T)).item()
        fit.wald_pvalue = float(stats.chi2.sf(fit.wald, K))
    return fit


# ======================================================================================
# Recursive out-of-sample evaluation
# ======================================================================================
@dataclass
class Recursive:
    """Recursive expanding-window evaluation of SPCA for one observable factor.

    Row ``i`` of every array refers to evaluation month ``months[i]``; column ``K - 1`` to
    ``K`` latent factors. ``target`` is ``g_t - gbar_{t-1}`` (``n x d``) and ``hedge_error``
    is ``g_t - ghat_t`` (``n x K x d``); ``sdf``
    holds the realized returns ``b_{t-1}' r_t`` and ``benchmark`` the realized returns of the
    mean-variance position in the observable factor. ``r2``, ``sharpe`` (both per ``K``) and
    ``benchmark_sharpe`` are the statistics of the module docstring.
    """

    months: np.ndarray
    target: np.ndarray
    hedge_error: np.ndarray
    sdf: np.ndarray
    benchmark: np.ndarray
    r2: np.ndarray
    sharpe: np.ndarray
    benchmark_sharpe: float


def _sharpe(returns: np.ndarray) -> np.ndarray:
    """Annualized Sharpe ratio of each column, standard deviation with divisor ``T - 1``.

    Undefined, and returned as ``nan``, with fewer than two months.
    """
    if len(returns) < 2:
        return np.full(returns.shape[1:], np.nan)
    return returns.mean(axis=0) / returns.std(axis=0, ddof=1) * np.sqrt(MONTHS)


def out_of_sample_recursive(R: np.ndarray, g: np.ndarray, n_select: int,
                            k_max: int = K_MAX, window: int = OOS_WINDOW) -> Recursive:
    """Price and hedge month ``t`` with SPCA estimated on months ``0 ... t-1`` only.

    ``R`` is ``N x T`` and ``g`` is ``d x T``, monthly. Every ``t`` from ``window`` to
    ``T - 1`` is an evaluation month. See the module docstring for the protocol and the
    definitions of the three statistics.
    """
    d, T = g.shape
    months = np.arange(window, T)
    target = np.zeros((len(months), d))
    error = np.zeros((len(months), k_max, d))
    sdf = np.zeros((len(months), k_max))
    benchmark = np.zeros(len(months))

    for i, t in enumerate(months):
        R_train, g_train = R[:, :t], g[:, :t]
        r_next, g_next = R[:, t], g[:, t]
        r_mean, g_mean = R_train.mean(axis=1), g_train.mean(axis=1)
        path = spca_path(R_train, g_train, n_select, k_max)
        target[i] = g_next - g_mean
        for K in range(1, k_max + 1):
            weights, sdf_weights = mimicking_and_sdf(R_train, g_train, path.loadings[:K])
            error[i, K - 1] = target[i] - weights @ (r_next - r_mean)
            sdf[i, K - 1] = sdf_weights @ r_next
        g_bar = g_train - g_mean[:, None]
        position = np.linalg.solve(g_bar @ g_bar.T / t, g_mean)
        benchmark[i] = position @ g_next

    r2 = 1.0 - (error ** 2).sum(axis=(0, 2)) / (target ** 2).sum()
    return Recursive(months=months, target=target, hedge_error=error, sdf=sdf,
                     benchmark=benchmark, r2=r2,
                     sharpe=_sharpe(sdf), benchmark_sharpe=float(_sharpe(benchmark)))


# ======================================================================================
# Explained variance
# ======================================================================================
def eigenvalue_shares(eigenvalues: np.ndarray) -> np.ndarray:
    """Each eigenvalue as a percentage of the sum of the eigenvalues given.

    The shares sum to 100 by construction: they describe how the variance captured by the
    first ``K`` components divides among them, not a share of total return variance. For
    SPCA the steps are extracted from different subsets of test assets, so a total-variance
    denominator common to all steps does not exist.
    """
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    return eigenvalues / eigenvalues.sum() * 100.0


def pca_eigenvalues(X: np.ndarray, k: int) -> np.ndarray:
    """The ``k`` largest eigenvalues of the sample covariance of ``X`` (``T x N``)."""
    return np.sort(np.linalg.eigvalsh(np.cov(X, rowvar=False)))[::-1][:k]


# ======================================================================================
# One observable factor, and the panel
# ======================================================================================
@dataclass
class FactorResult:
    """SPCA for one observable factor.

    ``fits[K]`` is estimated on the full sample with ``K`` latent factors and
    ``N_0 = n_select``; ``oos`` is the recursive evaluation; ``mean`` is the factor's
    full-sample average monthly return.
    """

    n_select: int
    fits: Dict[int, SPCAFit]
    oos: Recursive
    mean: float


def estimate_factor(R: np.ndarray, g: np.ndarray, k_max: int = K_MAX,
                    window: int = OOS_WINDOW, variance: bool = True,
                    n_select: Optional[int] = None) -> FactorResult:
    """Full-sample fits for ``K = 1 ... k_max`` and their recursive evaluation.

    ``R`` is ``N x T`` and ``g`` is ``d x T``, monthly. ``n_select`` defaults to the top
    decile of the test assets.
    """
    n_select = top_decile(R.shape[0]) if n_select is None else int(n_select)
    fits = {K: spca_fit(R, g, n_select, K, variance=variance) for K in range(1, k_max + 1)}
    oos = out_of_sample_recursive(R, g, n_select, k_max, window)
    return FactorResult(n_select=n_select, fits=fits, oos=oos, mean=float(g.mean()))


def _estimate_task(args):
    key, R, g, k_max, window, variance, n_select = args
    return key, estimate_factor(R, g, k_max, window, variance, n_select)


def estimate_panel(assets: Dict[str, pd.DataFrame], factors: Dict[str, pd.DataFrame],
                   names: Iterable[str], constructions: Sequence[str],
                   k_max: int = K_MAX, window: int = OOS_WINDOW, variance: bool = True,
                   n_select: Optional[int] = None, workers: int = 1
                   ) -> Dict[str, Dict[str, FactorResult]]:
    """``estimate_factor`` for every construction and every observable factor.

    ``assets[c]`` is the ``T x N`` frame of test assets of construction ``c`` and
    ``factors[c]`` the ``T x J`` frame of its high-minus-low returns, on the same months.
    Each factor is estimated against the test assets of its own construction. The factors
    are independent, so with ``workers > 1`` they are spread over that many processes; the
    result does not depend on the number of workers.
    """
    tasks = []
    for c in constructions:
        R = assets[c].to_numpy(dtype=float).T
        if not assets[c].index.equals(factors[c].index):
            raise ValueError(f"test assets and factors of {c} are on different months")
        if np.isnan(R).any() or factors[c].isna().to_numpy().any():
            raise ValueError(f"missing returns in {c}; SPCA needs a balanced panel")
        for name in names:
            g = factors[c][name].to_numpy(dtype=float)[None, :]
            tasks.append(((c, name), R, g, k_max, window, variance, n_select))

    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as pool:
            done: List = list(pool.map(_estimate_task, tasks, chunksize=1))
    else:
        done = [_estimate_task(task) for task in tasks]

    results: Dict[str, Dict[str, FactorResult]] = {c: {} for c in constructions}
    for (c, name), result in done:
        results[c][name] = result
    return results
