"""Characteristics estimated from rolling market-model regressions.

Unless stated otherwise the estimation window is 252 trading days and the market is the
equal-weighted average return across the cross-section.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingOLS

__all__ = [
    "capm_alpha",
    "market_beta",
    "usd_beta",
    "dimson_beta",
    "downside_beta",
    "idiosyncratic_volatility",
    "idiosyncratic_skewness",
    "market_correlation",
    "betting_against_correlation",
    "price_delay",
]

WINDOW = 252
DIMSON_MAX_LAG = 21
DIMSON_STEP = 5
CORR_WINDOW = 750


def _sliding(values: np.ndarray, window: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(values, window)


def _paired(series: pd.Series, market: pd.Series) -> pd.DataFrame:
    return pd.concat([series.rename("y"), market.rename("mkt")], axis=1).dropna()


def _rolling_market_model(returns_daily, market_daily, window, extract):
    """Apply ``extract`` to each commodity's rolling market model."""
    market = pd.Series(market_daily).reindex(returns_daily.index).astype(float)
    out = {}
    for name in returns_daily.columns:
        frame = _paired(returns_daily[name], market)
        if len(frame) < window:
            out[name] = pd.Series(np.nan, index=returns_daily.index)
            continue
        exog = sm.add_constant(frame[["mkt"]])
        fitted = RollingOLS(frame["y"], exog, window=window).fit()
        out[name] = extract(frame, fitted).reindex(returns_daily.index)
    return pd.DataFrame(out)


def capm_alpha(returns_daily, market_daily, window: int = WINDOW) -> pd.DataFrame:
    """Intercept of a rolling regression of returns on the equal-weighted benchmark."""
    return _rolling_market_model(
        returns_daily, market_daily, window, lambda frame, fit: fit.params["const"]
    )


def market_beta(returns_daily, market_daily, window: int = WINDOW) -> pd.DataFrame:
    """Slope of a rolling regression of returns on the equal-weighted benchmark.

    Fama and MacBeth (1973). The estimation window is 252 trading days, one year.
    """
    return _rolling_market_model(
        returns_daily, market_daily, window, lambda frame, fit: fit.params["mkt"]
    )


def usd_beta(returns_monthly, usd_level_monthly, window: int = 60) -> pd.DataFrame:
    """Slope on the lagged change in the US dollar index, over 60 months.

    Szymanowska et al. (2014). Dollar changes are lagged one month to avoid
    contemporaneous correlation.
    """
    # fill_method=None: a gap in the dollar index gives a missing change, not one carried
    # across the gap from the last observed level.
    shock = (pd.Series(usd_level_monthly).astype(float)
             .pct_change(fill_method=None).shift(1).rename("usd"))
    out = {}
    for name in returns_monthly.columns:
        frame = pd.concat([returns_monthly[name].rename("y"), shock], axis=1).dropna()
        if len(frame) < window:
            out[name] = pd.Series(np.nan, index=returns_monthly.index)
            continue
        exog = sm.add_constant(frame[["usd"]])
        fitted = RollingOLS(frame["y"], exog, window=window).fit()
        out[name] = fitted.params["usd"].reindex(returns_monthly.index)
    return pd.DataFrame(out)


def dimson_beta(
    returns_daily,
    market_daily,
    window: int = WINDOW,
    max_lag: int = DIMSON_MAX_LAG,
    step: int = DIMSON_STEP,
) -> pd.DataFrame:
    """Sum of slopes on the market return and its leads and lags.

    Dimson (1979). Leads and lags are sampled at 5-day intervals out to 21 trading days,
    so the regression carries the contemporaneous market return plus four lags and four
    leads. The value dated at day ``d`` is estimated on the window ending ``L`` trading days
    earlier, ``L`` being the longest lead (20 with the defaults), so that its furthest lead
    is the market return of day ``d`` and no return after ``d`` enters it.
    """
    market = pd.Series(market_daily).reindex(returns_daily.index).astype(float)
    offsets = list(range(step, max_lag + 1, step))

    out = {}
    for name in returns_daily.columns:
        frame = pd.DataFrame({"y": returns_daily[name], "mkt": market})
        for k in offsets:
            frame[f"lag{k}"] = frame["mkt"].shift(k)
            frame[f"lead{k}"] = frame["mkt"].shift(-k)
        frame = frame.dropna()
        if len(frame) < window:
            out[name] = pd.Series(np.nan, index=returns_daily.index)
            continue
        regressors = ["mkt"] + [f"lag{k}" for k in offsets] + [f"lead{k}" for k in offsets]
        exog = sm.add_constant(frame[regressors])
        fitted = RollingOLS(frame["y"], exog, window=window).fit()
        estimate = fitted.params[regressors].sum(axis=1).reindex(returns_daily.index)
        out[name] = estimate.shift(max(offsets))
    return pd.DataFrame(out)


def downside_beta(
    returns_daily,
    market_daily,
    window: int = WINDOW,
    min_downside_days: int = 20,
) -> pd.DataFrame:
    """Market beta conditional on negative market returns.

    Ang, Chen and Xing (2006): ``cov(r_i, r_m | r_m < 0) / var(r_m | r_m < 0)`` over a
    252-day window, requiring at least ``min_downside_days`` such days.
    """
    market = pd.Series(market_daily).reindex(returns_daily.index).astype(float)

    out = {}
    for name in returns_daily.columns:
        frame = _paired(returns_daily[name], market)
        values = pd.Series(np.nan, index=frame.index, dtype=float)
        if len(frame) >= window:
            y = _sliding(frame["y"].to_numpy(), window)
            m = _sliding(frame["mkt"].to_numpy(), window)
            mask = m < 0
            count = mask.sum(axis=1)

            ym = np.where(mask, y, np.nan)
            mm = np.where(mask, m, np.nan)
            with np.errstate(invalid="ignore"):
                y_bar = np.nanmean(ym, axis=1, keepdims=True)
                m_bar = np.nanmean(mm, axis=1, keepdims=True)
                cov = np.nansum((ym - y_bar) * (mm - m_bar), axis=1) / (count - 1)
                var = np.nansum((mm - m_bar) ** 2, axis=1) / (count - 1)
                beta = np.where((count >= min_downside_days) & (var > 0), cov / var, np.nan)
            values.iloc[window - 1 :] = beta
        out[name] = values.reindex(returns_daily.index)
    return pd.DataFrame(out)


def idiosyncratic_volatility(returns_daily, market_daily, window: int = WINDOW) -> pd.DataFrame:
    """Standard deviation of market-model residuals over a 252-day window.

    Ang et al. (2009). Computed as ``sqrt((1 - R^2) * Var(y))``, which is the residual
    standard deviation of an OLS fit exactly.
    """

    def extract(frame, fit):
        var_y = frame["y"].rolling(window).var(ddof=0)
        return np.sqrt((1.0 - fit.rsquared) * var_y)

    return _rolling_market_model(returns_daily, market_daily, window, extract)


def idiosyncratic_skewness(returns_daily, market_daily, window: int = WINDOW) -> pd.DataFrame:
    """Skewness of market-model residuals over a 252-day window.

    Yao, Zhang and Zhang (2019).
    """
    market = pd.Series(market_daily).reindex(returns_daily.index).astype(float)

    out = {}
    for name in returns_daily.columns:
        frame = _paired(returns_daily[name], market)
        values = pd.Series(np.nan, index=frame.index, dtype=float)
        if len(frame) >= window:
            exog = sm.add_constant(frame[["mkt"]])
            fitted = RollingOLS(frame["y"], exog, window=window).fit()
            alpha = fitted.params["const"].to_numpy()
            beta = fitted.params["mkt"].to_numpy()

            y = _sliding(frame["y"].to_numpy(), window)
            m = _sliding(frame["mkt"].to_numpy(), window)
            a = alpha[window - 1 :][:, None]
            b = beta[window - 1 :][:, None]
            resid = y - a - b * m

            centred = resid - resid.mean(axis=1, keepdims=True)
            mu2 = (centred**2).mean(axis=1)
            mu3 = (centred**3).mean(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                values.iloc[window - 1 :] = mu3 / np.power(mu2, 1.5)
        out[name] = values.reindex(returns_daily.index)
    return pd.DataFrame(out)


def market_correlation(returns_daily, market_daily, window: int = CORR_WINDOW) -> pd.DataFrame:
    """Correlation between commodity and benchmark returns over a 750-day window.

    Pollet and Wilson (2010).
    """
    market = pd.Series(market_daily).reindex(returns_daily.index).astype(float)
    return returns_daily.rolling(window).corr(market)


def betting_against_correlation(
    returns_daily,
    market_daily,
    window: int = CORR_WINDOW,
    overlap: int = 3,
) -> pd.DataFrame:
    """Correlation with the benchmark from overlapping three-day log returns.

    Asness, Frazzini, Gormsen and Pedersen (2020), estimated over a 750-day window.
    """
    market = pd.Series(market_daily).reindex(returns_daily.index).astype(float)
    three_day_i = np.log1p(returns_daily).rolling(overlap).sum()
    three_day_m = np.log1p(market).rolling(overlap).sum()
    return three_day_i.rolling(window).corr(three_day_m)


def price_delay(
    returns_daily,
    market_daily,
    window: int = WINDOW,
    max_lag: int = DIMSON_MAX_LAG,
    step: int = DIMSON_STEP,
) -> pd.DataFrame:
    """``1 - R^2(restricted) / R^2(unrestricted)``.

    Hou and Moskowitz (2005); Lin, Tang and Xiao (2014). The unrestricted model adds four
    lags of the market return, sampled at 5-day intervals, to the contemporaneous term;
    the restricted model carries the contemporaneous term alone.
    """
    market = pd.Series(market_daily).reindex(returns_daily.index).astype(float)
    offsets = list(range(step, max_lag + 1, step))

    out = {}
    for name in returns_daily.columns:
        frame = pd.DataFrame({"y": returns_daily[name], "mkt": market})
        for k in offsets:
            frame[f"lag{k}"] = frame["mkt"].shift(k)
        frame = frame.dropna()
        if len(frame) < window:
            out[name] = pd.Series(np.nan, index=returns_daily.index)
            continue

        unrestricted = ["mkt"] + [f"lag{k}" for k in offsets]
        r2_u = RollingOLS(
            frame["y"], sm.add_constant(frame[unrestricted]), window=window
        ).fit().rsquared
        r2_r = RollingOLS(
            frame["y"], sm.add_constant(frame[["mkt"]]), window=window
        ).fit().rsquared

        with np.errstate(invalid="ignore", divide="ignore"):
            delay = 1.0 - (r2_r / r2_u).where(r2_u > 0)
        out[name] = delay.reindex(returns_daily.index)
    return pd.DataFrame(out)
