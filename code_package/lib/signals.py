"""Momentum, reversal and activity characteristics.

Definitions follow the Internet Appendix. Monthly characteristics are computed on
monthly returns; each window is stated in the function that uses it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingOLS

__all__ = [
    "momentum",
    "short_term_reversal",
    "intermediate_momentum",
    "long_term_reversal",
    "change_in_6m_momentum",
    "basis_momentum",
    "residual_momentum",
    "coefficient_of_variation",
    "growth_rate_open_interest",
    "information_discreteness",
]

TRADING_DAYS_PER_MONTH = 21
MOMENTUM_HORIZONS = (3, 6, 9, 12, 24, 36, 60)


def _gross_product(returns: pd.DataFrame, window: int) -> pd.DataFrame:
    return (1.0 + returns).rolling(window).apply(np.prod, raw=True)


def momentum(returns_monthly: pd.DataFrame, months: int) -> pd.DataFrame:
    """Cumulative return over the prior ``months`` months.

    Jegadeesh and Titman (1993); Szymanowska et al. (2014); Sakkas and Tessaromatis (2020).
    The window ends at month t; the portfolio sort applies a further one-month
    implementation lag.
    """
    return _gross_product(returns_monthly, months) - 1.0


def short_term_reversal(returns_monthly: pd.DataFrame) -> pd.DataFrame:
    """Return of the prior month.

    Cheng, Hameed, Subrahmanyam and Titman (2017).
    """
    return returns_monthly.shift(1)


def intermediate_momentum(returns_monthly: pd.DataFrame) -> pd.DataFrame:
    """Cumulative return from month t-12 to t-7 inclusive, six months.

    Novy-Marx (2012).
    """
    return _gross_product(returns_monthly, 6).shift(7) - 1.0


def long_term_reversal(returns_monthly: pd.DataFrame) -> pd.DataFrame:
    """Ratio of 36-month to 60-month cumulative returns, minus one.

    De Bondt and Thaler (1985). Both cumulative returns end at t, so the ratio reduces to
    the cumulative return index 60 months back over the index 36 months back.
    """
    index = (1.0 + returns_monthly).cumprod()
    return index.shift(60) / index.shift(36) - 1.0


def change_in_6m_momentum(returns_monthly: pd.DataFrame) -> pd.DataFrame:
    """Recent six-month cumulative return minus the prior six-month cumulative return.

    Gettleman and Marks (2006).
    """
    recent = _gross_product(returns_monthly, 6)
    prior = recent.shift(6)
    return recent - prior


def basis_momentum(
    returns_monthly: pd.DataFrame,
    returns_second_monthly: pd.DataFrame,
    months: int = 12,
) -> pd.DataFrame:
    """Difference between 12-month momentum in first- and second-nearby contracts.

    Boons and Prado (2019).
    """
    common = returns_monthly.columns.intersection(returns_second_monthly.columns)
    first = _gross_product(returns_monthly[common], months)
    second = _gross_product(returns_second_monthly[common], months)
    return first - second


def residual_momentum(
    returns_daily: pd.DataFrame,
    benchmark_daily: pd.Series,
    months: int,
    estimation_window: int = 252 * 3,
) -> pd.DataFrame:
    """Compounded market-model residuals over the last ``months`` of each window.

    Blitz, Huij and Martens (2011). The market model is estimated over a three-year rolling
    window; six months is 126 trading days and twelve months 252.
    """
    horizon = 252 if months == 12 else months * TRADING_DAYS_PER_MONTH
    bmk = pd.Series(benchmark_daily).reindex(returns_daily.index).astype(float)

    out = {}
    for name in returns_daily.columns:
        frame = pd.concat(
            [returns_daily[name].rename("y"), bmk.rename("mkt")], axis=1
        ).dropna()
        if len(frame) < estimation_window:
            out[name] = pd.Series(np.nan, index=returns_daily.index)
            continue

        exog = sm.add_constant(frame[["mkt"]])
        params = RollingOLS(frame["y"], exog, window=estimation_window).fit().params

        y = frame["y"].to_numpy()
        m = frame["mkt"].to_numpy()
        alpha = params["const"].to_numpy()
        beta = params["mkt"].to_numpy()

        values = np.full(len(frame), np.nan)
        for t in range(estimation_window - 1, len(frame)):
            if not np.isfinite(alpha[t]):
                continue
            lo = t - horizon + 1
            if lo < 0:
                continue
            resid = y[lo : t + 1] - alpha[t] - beta[t] * m[lo : t + 1]
            values[t] = np.prod(1.0 + resid) - 1.0

        out[name] = pd.Series(values, index=frame.index).reindex(returns_daily.index)
    return pd.DataFrame(out)


def coefficient_of_variation(returns_monthly: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """Return variance over the absolute mean return, computed over 60 months.

    Chordia, Subrahmanyam and Anshuman (2001); Szymanowska et al. (2014).
    """
    variance = returns_monthly.rolling(window).var()
    mean = returns_monthly.rolling(window).mean().abs()
    return variance / mean


def growth_rate_open_interest(
    open_interest_monthly: pd.DataFrame,
    price_monthly: pd.DataFrame,
) -> pd.DataFrame:
    """Month-to-month change in dollar open interest, ``oi_t * F_t - oi_{t-1} * F_{t-1}``.

    Hong and Yogo (2012).
    """
    common = open_interest_monthly.columns.intersection(price_monthly.columns)
    oi = open_interest_monthly[common]
    px = price_monthly[common].reindex(oi.index)
    return (oi * px).diff()


def information_discreteness(returns_daily: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    """``sign(CR) * (%neg - %pos)`` over a trailing three-month window.

    Huang, Huang and Lin (2022). ``CR`` is the cumulative return over the window, and the
    two percentages are the shares of days with strictly negative and strictly positive
    returns; days with no price change fall into neither.
    """
    cumulative = _gross_product(returns_daily, window) - 1.0

    observed = returns_daily.notna().rolling(window).sum()
    positive = (returns_daily > 0).where(returns_daily.notna()).rolling(window).sum()
    negative = (returns_daily < 0).where(returns_daily.notna()).rolling(window).sum()

    pct_pos = 100.0 * positive / observed
    pct_neg = 100.0 * negative / observed
    return np.sign(cumulative) * (pct_neg - pct_pos)
