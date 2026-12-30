"""Beta characteristics estimated against macro shocks and the market.

Definitions follow the Internet Appendix.

Unexpected inflation and the unexpected VIX change are residuals from an AR(1). The AR(1)
is estimated on an **expanding window**, so the residual at date t uses only observations
up to and including t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.regression.rolling import RollingOLS
import statsmodels.api as sm

__all__ = [
    "expanding_ar1_residual",
    "inflation_beta",
    "vix_beta",
    "betting_against_beta",
]

MIN_AR_OBS = 36
BETA_WINDOW = 60


def expanding_ar1_residual(series: pd.Series, min_obs: int = MIN_AR_OBS) -> pd.Series:
    """Residual of an AR(1) fitted on an expanding window.

    At each date the model ``x_t = c + phi * x_{t-1} + e_t`` is estimated on every
    observation available up to and including that date, and the residual for that date is
    returned. Dates with fewer than ``min_obs`` usable observations return NaN.
    """
    x = pd.Series(series).astype(float)
    lagged = x.shift(1)
    out = pd.Series(np.nan, index=x.index, dtype=float)

    valid = x.notna() & lagged.notna()
    positions = np.flatnonzero(valid.to_numpy())
    if positions.size == 0:
        return out

    y_all = x.to_numpy()
    l_all = lagged.to_numpy()
    for stop in range(min_obs, positions.size + 1):
        idx = positions[:stop]
        y = y_all[idx]
        z = l_all[idx]
        design = np.column_stack([np.ones_like(z), z])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        t = idx[-1]
        out.iloc[t] = y_all[t] - (coef[0] + coef[1] * l_all[t])
    return out


def _rolling_slope(
    returns_monthly: pd.DataFrame,
    regressors: pd.DataFrame,
    target: str,
    window: int = BETA_WINDOW,
) -> pd.DataFrame:
    """Rolling OLS of each commodity's return on ``regressors``; return one slope column."""
    out = {}
    for name in returns_monthly.columns:
        frame = pd.concat([returns_monthly[name].rename("y"), regressors], axis=1).dropna()
        if len(frame) < window:
            out[name] = pd.Series(np.nan, index=returns_monthly.index)
            continue
        exog = sm.add_constant(frame[regressors.columns])
        fitted = RollingOLS(frame["y"], exog, window=window).fit()
        out[name] = fitted.params[target].reindex(returns_monthly.index)
    return pd.DataFrame(out)


def inflation_beta(
    returns_monthly: pd.DataFrame,
    cpi_monthly: pd.Series,
    window: int = BETA_WINDOW,
) -> pd.DataFrame:
    """Slope on unexpected inflation from a 60-month rolling regression.

    Szymanowska, de Roon, Nijman and van den Goorbergh (2014), as stated in the appendix:
    ``r_{i,t} = alpha + beta^CPI * dCPI_t + e``, with unexpected inflation the residual of
    an AR(1) fitted to **monthly** CPI inflation.
    """
    shock = expanding_ar1_residual(cpi_monthly).rename("cpi_shock")
    return _rolling_slope(returns_monthly, shock.to_frame(), "cpi_shock", window)


def vix_beta(
    returns_monthly: pd.DataFrame,
    benchmark_monthly: pd.Series,
    vix_monthly: pd.Series,
    window: int = BETA_WINDOW,
) -> pd.DataFrame:
    """Slope on the unexpected VIX change, controlling for the market.

    Ang, Hodrick, Xing and Zhang (2009), as stated in the appendix:
    ``r_{i,t} = alpha + beta^MKT * r_{m,t} + beta^VIX * dVIX_t + e`` over 60 months, with
    ``dVIX`` the residual of an AR(1) fitted to the change in VIX.
    """
    dvix = pd.Series(vix_monthly).astype(float).diff()
    shock = expanding_ar1_residual(dvix).rename("vix_shock")
    regressors = pd.concat(
        [pd.Series(benchmark_monthly).rename("mkt"), shock], axis=1
    )
    return _rolling_slope(returns_monthly, regressors, "vix_shock", window)


def betting_against_beta(
    returns_daily: pd.DataFrame,
    benchmark_daily: pd.Series,
    vol_window: int = 252,
    corr_window: int = 750,
    weight: float = 0.6,
    prior: float = 1.0,
) -> pd.DataFrame:
    """Shrunk time-series beta, ``w * rho * sigma_i / sigma_m + (1 - w) * beta_XS``.

    Frazzini and Pedersen (2014); Asness, Frazzini, Gormsen and Pedersen (2020):
    volatilities from ``vol_window``-day rolling windows of daily **log** returns,
    correlations from ``corr_window``-day rolling windows of overlapping three-day log
    returns, and shrinkage toward a cross-sectional prior of ``prior`` with weight
    ``weight``.
    """
    bmk = pd.Series(benchmark_daily).reindex(returns_daily.index).astype(float)

    log_i = np.log1p(returns_daily)
    log_m = np.log1p(bmk)

    sigma_i = log_i.rolling(vol_window).std(ddof=0)
    sigma_m = log_m.rolling(vol_window).std(ddof=0)

    three_day_i = log_i.rolling(3).sum()
    three_day_m = log_m.rolling(3).sum()
    rho = three_day_i.rolling(corr_window).corr(three_day_m)

    beta_ts = rho.mul(sigma_i.div(sigma_m, axis=0))
    return weight * beta_ts + (1.0 - weight) * prior
