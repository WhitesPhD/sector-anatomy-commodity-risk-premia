"""Inference shared by the analysis scripts: the Newey-West bandwidth, the GRS test, the
Benjamini-Hochberg correction for multiple testing, and Driscoll-Kraay standard errors for
panels with few cross-sectional units.

The derivation of the GRS statistic, its assumptions and the rank handling are documented
in the docstring of ``08_benchmark_alphas.py``.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

__all__ = ["newey_west_lags", "independent_columns", "grs", "grs_full_rank", "verify_grs",
           "benjamini_hochberg", "driscoll_kraay"]

#: Relative tolerance on a column's norm after projecting out the columns already kept.
#: Set well above machine precision and well below the scale of genuine residual variation,
#: so that only exact linear dependence is treated as redundant.
RANK_TOL = 1e-8

#: Seed for the random recombination used by the GRS invariance self-check.
GRS_CHECK_SEED = 20260920


def newey_west_lags(n_obs: int) -> int:
    """Rule-of-thumb Newey-West bandwidth, ``floor(4 (T/100)^(2/9))``."""
    return int(np.floor(4.0 * (n_obs / 100.0) ** (2.0 / 9.0)))


def independent_columns(matrix: np.ndarray, tol: float = RANK_TOL) -> np.ndarray:
    """Indices of a maximal set of linearly independent columns, taken left to right.

    Modified Gram-Schmidt rather than a pivoted QR, because the order in which columns are
    considered must be fixed by the panel and not by the numerics: which member of an exactly
    redundant pair is kept is then reproducible and can be named.
    """
    keep: List[int] = []
    basis: List[np.ndarray] = []
    for j in range(matrix.shape[1]):
        vector = matrix[:, j].astype(float).copy()
        norm = np.linalg.norm(vector)
        if norm == 0.0:
            continue
        for direction in basis:
            vector -= direction * (direction @ vector)
        if np.linalg.norm(vector) / norm > tol:
            basis.append(vector / np.linalg.norm(vector))
            keep.append(j)
    return np.array(keep, dtype=int)


def grs(
    test: np.ndarray, factors: np.ndarray
) -> Tuple[float, float, int, int, int]:
    """Gibbons-Ross-Shanken statistic, its p-value and the dimensions it was computed at.

    ``test`` is T x N excess returns, ``factors`` is T x K. Returns
    ``(statistic, p_value, N, K, T)``; the statistic is ``nan`` when ``T <= N + K``, where
    the residual covariance matrix is singular by construction and the test is not defined.
    """
    n_obs, n_assets = test.shape
    n_factors = factors.shape[1]
    dof = n_obs - n_assets - n_factors
    if dof <= 0:
        return float("nan"), float("nan"), n_assets, n_factors, n_obs

    design = np.column_stack([np.ones(n_obs), factors])
    coef, *_ = np.linalg.lstsq(design, test, rcond=None)
    resid = test - design @ coef
    alpha = coef[0]

    sigma = resid.T @ resid / n_obs
    mean_f = factors.mean(axis=0)
    centered = factors - mean_f
    omega = centered.T @ centered / n_obs

    quad_alpha = float(alpha @ np.linalg.solve(sigma, alpha))
    sharpe_f = float(mean_f @ np.linalg.solve(omega, mean_f))
    statistic = (dof / n_assets) * quad_alpha / (1.0 + sharpe_f)
    return statistic, float(stats.f.sf(statistic, n_assets, dof)), n_assets, n_factors, n_obs


def grs_full_rank(
    test: pd.DataFrame, factors: pd.DataFrame
) -> Tuple[float, float, int, int, int, List[str]]:
    """GRS on a maximal linearly independent subset of the test assets.

    The subset is chosen on the regression residuals, which is the matrix the test's
    covariance is formed from, and the dropped columns are returned so that the reduction is
    visible in the log and in the caption.
    """
    design = sm.add_constant(factors).to_numpy()
    values = test.to_numpy()
    coef, *_ = np.linalg.lstsq(design, values, rcond=None)
    resid = values - design @ coef
    keep = independent_columns(resid)
    dropped = [c for i, c in enumerate(test.columns) if i not in set(keep.tolist())]
    statistic, p_value, n_assets, n_factors, n_obs = grs(values[:, keep], factors.to_numpy())
    return statistic, p_value, n_assets, n_factors, n_obs, dropped


def verify_grs(test: pd.DataFrame, factors: pd.DataFrame) -> None:
    """Check the implementation against two identities the definition implies."""
    one = test.iloc[:, [0]]
    statistic, p_value, _, n_factors, n_obs = grs(one.to_numpy(), factors.to_numpy())
    fit = sm.OLS(one.iloc[:, 0], sm.add_constant(factors)).fit()
    t_stat = fit.tvalues["const"]
    if not np.isclose(statistic, t_stat ** 2, rtol=1e-10):
        raise AssertionError(
            f"GRS with N=1 is {statistic:.10f}, squared OLS t is {t_stat ** 2:.10f}")
    p_from_t = 2.0 * stats.t.sf(abs(t_stat), n_obs - 1 - n_factors)
    if not np.isclose(p_value, p_from_t, rtol=1e-10):
        raise AssertionError(f"GRS p {p_value:.10f} against two-sided t p {p_from_t:.10f}")

    # A nonsingular recombination of the test assets leaves the statistic unchanged. The
    # block is taken from the independent columns, since the identity is about a change of
    # basis and says nothing about a set that has no basis of its own size.
    independent = independent_columns(test.to_numpy())[:8]
    block = test.to_numpy()[:, independent]
    rng = np.random.default_rng(GRS_CHECK_SEED)
    mixer = rng.standard_normal((block.shape[1], block.shape[1]))
    base = grs(block, factors.to_numpy())[0]
    mixed = grs(block @ mixer, factors.to_numpy())[0]
    if not np.isclose(base, mixed, rtol=1e-8):
        raise AssertionError(f"GRS not invariant to recombination: {base} vs {mixed}")
    print("  self-check: GRS equals the squared OLS t at N=1 and is invariant to "
          "recombination of the test assets")


def benjamini_hochberg(p_values: np.ndarray, q: float) -> np.ndarray:
    """Rejections under the Benjamini-Hochberg (1995) step-up procedure at level ``q``.

    With the ``m`` p-values ordered as ``p_(1) <= ... <= p_(m)``, the hypotheses with the
    ``k*`` smallest p-values are rejected, where ``k* = max{k : p_(k) <= k q / m}`` (none if
    no ``k`` qualifies). This controls the false discovery rate at ``q`` for independent or
    positively dependent tests. Missing p-values are not tests and are never rejected.
    Returns a boolean array in the order of ``p_values``.
    """
    p = np.asarray(p_values, dtype=float)
    reject = np.zeros(p.shape, dtype=bool)
    valid = ~np.isnan(p)
    m = int(valid.sum())
    if m == 0:
        return reject
    order = np.argsort(p[valid], kind="mergesort")
    ranked = p[valid][order]
    passing = np.nonzero(ranked <= q * np.arange(1, m + 1) / m)[0]
    if passing.size:
        chosen = np.zeros(m, dtype=bool)
        chosen[order[: passing[-1] + 1]] = True
        reject[valid] = chosen
    return reject


def driscoll_kraay(design: np.ndarray, residuals: np.ndarray, periods: np.ndarray,
                   lags: int) -> np.ndarray:
    """Driscoll-Kraay (1998) covariance matrix of pooled OLS coefficients.

    The scores ``x_it u_it`` are summed across units within each period, and a Newey-West
    (Bartlett) long-run covariance is taken of that time series, so the estimator is robust to
    arbitrary correlation across units and to serial correlation up to ``lags``. Unlike
    clustering by unit, it does not need many units. With one unit it reduces to the
    Newey-West estimator with the same lags. ``design`` is observations by regressors,
    ``residuals`` the OLS residuals and ``periods`` the period of each observation.
    """
    X = np.asarray(design, dtype=float)
    u = np.asarray(residuals, dtype=float)
    labels, index = np.unique(np.asarray(periods), return_inverse=True)
    scores = np.zeros((len(labels), X.shape[1]))
    np.add.at(scores, index, X * u[:, None])
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        gamma = scores[lag:].T @ scores[:-lag]
        meat += weight * (gamma + gamma.T)
    bread = np.linalg.inv(X.T @ X)
    return bread @ meat @ bread
