"""Realized moment and co-moment characteristics.

Each function implements the definition given in the Internet Appendix.

All functions take daily returns and return a daily-indexed frame of the characteristic
evaluated on a trailing window; the build converts to monthly.

Conventions, applied uniformly because the appendix's formulas are written this way:

* Moments are **population** moments, ``1/D * sum(...)``, with no sample bias correction.
  The appendix writes every formula with a ``1/D`` prefix.
* Realized variance is the raw second moment of returns and ``volatility`` is its square
  root.
* Windows are 252 trading days unless stated otherwise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

__all__ = [
    "realized_variance",
    "realized_volatility",
    "realized_skewness",
    "realized_kurtosis",
    "coskewness",
    "cokurtosis",
    "semi_deviation",
    "var_cornish_fisher",
]

WINDOW = 252


def _central_moments(returns: pd.DataFrame, window: int):
    """Population central moments 2, 3, 4 of each column on a trailing window.

    Computed from rolling raw moments rather than ``rolling().apply()`` so that the result
    is vectorized; verified against a direct windowed computation in
    ``tests/test_moments.py``.
    """
    m1 = returns.rolling(window).mean()
    r2 = (returns**2).rolling(window).mean()
    r3 = (returns**3).rolling(window).mean()
    r4 = (returns**4).rolling(window).mean()

    mu2 = r2 - m1**2
    mu3 = r3 - 3 * m1 * r2 + 2 * m1**3
    mu4 = r4 - 4 * m1 * r3 + 6 * m1**2 * r2 - 3 * m1**4
    return m1, mu2, mu3, mu4


def realized_variance(returns_daily: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """Realized variance: the second moment of daily returns over a trailing window.

    Amaya, Christoffersen, Jacobs and Vasquez (2015); Schneider, Wagner and Zechner (2020).
    The appendix defines realized variance as the second moment, which is the raw moment
    ``E[r^2]``, not the variance about the sample mean.
    """
    return (returns_daily**2).rolling(window).mean()


def realized_volatility(returns_daily: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """Realized volatility: the square root of realized variance.
    """
    return np.sqrt(realized_variance(returns_daily, window))


def realized_skewness(returns_daily: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """Standardized third moment of daily returns, ``(1/D) sum (r - mu)^3 / sigma^3``.

    Amaya et al. (2015).
    """
    _, mu2, mu3, _ = _central_moments(returns_daily, window)
    return mu3 / mu2.pow(1.5)


def realized_kurtosis(returns_daily: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """Realized excess kurtosis, ``(1/D) sum (r - mu)^4 / sigma^4 - 3``.

    Amaya et al. (2015).
    """
    _, mu2, _, mu4 = _central_moments(returns_daily, window)
    return mu4 / mu2.pow(2) - 3.0


def _cross_comoment(
    returns_daily: pd.DataFrame,
    benchmark: pd.Series,
    power: int,
    window: int,
) -> pd.DataFrame:
    """``E[(r_i - mu_i) (r_m - mu_m)^power]`` on a trailing window, per column.

    Expanded into rolling raw moments so that the whole panel is evaluated at once.
    """
    if power not in (2, 3):
        raise ValueError("power must be 2 or 3")

    bmk = benchmark.reindex(returns_daily.index)
    mi = returns_daily.rolling(window).mean()
    mm = bmk.rolling(window).mean()

    def roll(frame):
        return frame.rolling(window).mean()

    if power == 2:
        # E[a b^2] = E[r_i r_m^2] - 2 mu_m E[r_i r_m] - mu_i E[r_m^2] + 2 mu_i mu_m^2
        e_irm2 = roll(returns_daily.mul(bmk**2, axis=0))
        e_irm = roll(returns_daily.mul(bmk, axis=0))
        e_rm2 = roll(bmk**2)
        return (
            e_irm2
            .sub(2 * e_irm.mul(mm, axis=0))
            .sub(mi.mul(e_rm2, axis=0))
            .add(2 * mi.mul(mm**2, axis=0))
        )

    # power == 3
    # E[a b^3] = E[r_i r_m^3] - 3 mu_m E[r_i r_m^2] + 3 mu_m^2 E[r_i r_m]
    #            - mu_i E[r_m^3] + 3 mu_i mu_m E[r_m^2] - 3 mu_i mu_m^3
    e_irm3 = roll(returns_daily.mul(bmk**3, axis=0))
    e_irm2 = roll(returns_daily.mul(bmk**2, axis=0))
    e_irm = roll(returns_daily.mul(bmk, axis=0))
    e_rm3 = roll(bmk**3)
    e_rm2 = roll(bmk**2)
    return (
        e_irm3
        .sub(3 * e_irm2.mul(mm, axis=0))
        .add(3 * e_irm.mul(mm**2, axis=0))
        .sub(mi.mul(e_rm3, axis=0))
        .add(3 * mi.mul(mm * e_rm2, axis=0))
        .sub(3 * mi.mul(mm**3, axis=0))
    )


def coskewness(
    returns_daily: pd.DataFrame,
    benchmark: pd.Series,
    window: int = WINDOW,
) -> pd.DataFrame:
    """Co-skewness, ``E[(r_i - mu_i)(r_m - mu_m)^2] / (sigma_i * sigma_m^2)``.

    Harvey and Siddique (2000), as stated in the appendix.
    """
    bmk = benchmark.reindex(returns_daily.index)
    _, mu2_i, _, _ = _central_moments(returns_daily, window)
    var_m = (bmk**2).rolling(window).mean() - bmk.rolling(window).mean() ** 2
    num = _cross_comoment(returns_daily, bmk, power=2, window=window)
    return num.div(np.sqrt(mu2_i).mul(var_m, axis=0))


def cokurtosis(
    returns_daily: pd.DataFrame,
    benchmark: pd.Series,
    window: int = WINDOW,
) -> pd.DataFrame:
    """Co-kurtosis, ``E[(r_i - mu_i)(r_m - mu_m)^3] / (sigma_i * sigma_m^3)``.

    Dittmar (2002); Ang, Chen and Xing (2006), as stated in the appendix.
    """
    bmk = benchmark.reindex(returns_daily.index)
    _, mu2_i, _, _ = _central_moments(returns_daily, window)
    var_m = (bmk**2).rolling(window).mean() - bmk.rolling(window).mean() ** 2
    num = _cross_comoment(returns_daily, bmk, power=3, window=window)
    return num.div(np.sqrt(mu2_i).mul(var_m.pow(1.5), axis=0))


def semi_deviation(returns_daily: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """``sqrt( (1/N-) sum_{r <= 0} r^2 )`` on a trailing window.

    Post and van Vliet (2006), as stated in the appendix: the root mean square of
    non-positive returns.
    """
    squared = returns_daily.where(returns_daily <= 0) ** 2
    return np.sqrt(squared.rolling(window, min_periods=1).mean())


def var_cornish_fisher(
    returns_daily: pd.DataFrame,
    window: int = WINDOW,
    cutoff: float = 0.05,
) -> pd.DataFrame:
    """Cornish-Fisher Value-at-Risk, ``-(mu + z_CF * sigma)``.

    Fuss, Adams and Kaiser (2010), as stated in the appendix, with

    ``z_CF = z + (z^2-1)s/6 + (z^3-3z)k_ex/24 - (2z^3-5z)s^2/36``
    """
    m1, mu2, mu3, mu4 = _central_moments(returns_daily, window)
    sigma = np.sqrt(mu2)
    skew = mu3 / mu2.pow(1.5)
    excess_kurt = mu4 / mu2.pow(2) - 3.0

    z = norm.ppf(cutoff)
    z_cf = (
        z
        + (z**2 - 1) * skew / 6
        + (z**3 - 3 * z) * excess_kurt / 24
        - (2 * z**3 - 5 * z) * skew.pow(2) / 36
    )
    return -(m1 + z_cf * sigma)
