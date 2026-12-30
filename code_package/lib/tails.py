"""Tail-risk characteristics: `tail_risk` and `system_tail_risk`.

Definitions follow the Internet Appendix. Both use a 252-day trailing window on
daily returns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["tail_risk", "systematic_tail_risk"]

WINDOW = 252
TAIL_PERCENTILE = 10
EXTREME_EVENTS = 25


def _sliding(values: np.ndarray, window: int) -> np.ndarray:
    """Read-only sliding windows, shape (n - window + 1, window)."""
    return np.lib.stride_tricks.sliding_window_view(values, window)


def tail_risk(
    returns_daily: pd.DataFrame,
    window: int = WINDOW,
    percentile: int = TAIL_PERCENTILE,
) -> pd.DataFrame:
    """Hill estimator of left-tail heaviness, ``(1/K) sum ln(r_k / u)``.

    Kelly and Jiang (2014), as stated in the appendix: ``u`` is the 10th percentile of the
    window and ``r_k`` are the returns at or below it. Both are negative, so each ratio
    exceeds one and the estimator is positive.
    """
    out = {}
    for name in returns_daily.columns:
        series = returns_daily[name].dropna()
        values = pd.Series(np.nan, index=series.index, dtype=float)
        if len(series) >= window:
            win = _sliding(series.to_numpy(), window)
            threshold = np.percentile(win, percentile, axis=1)
            tail = np.where(win <= threshold[:, None], win, np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratios = np.log(tail / threshold[:, None])
            values.iloc[window - 1 :] = np.nanmean(ratios, axis=1)
        out[name] = values.reindex(returns_daily.index)
    return pd.DataFrame(out)


def systematic_tail_risk(
    returns_daily: pd.DataFrame,
    benchmark_daily: pd.Series,
    window: int = WINDOW,
    k: int = EXTREME_EVENTS,
) -> pd.DataFrame:
    """Tail beta, ``tau(k/n) * (VaR_i(k/n) / VaR_m(k/n))^(1/alpha_m)``.

    van Oordt and Zhou (2016), as stated in the appendix, using the 25 most extreme market
    events within a 252-day window. ``alpha_m`` is the market tail index from the Hill
    estimator, ``tau`` the share of the asset's ``k`` worst losses that coincide with the
    market's, and each VaR is the empirical loss at the ``k/n`` level.
    """
    bmk = pd.Series(benchmark_daily).reindex(returns_daily.index).astype(float)

    out = {}
    for name in returns_daily.columns:
        paired = pd.concat(
            [returns_daily[name].rename("asset"), bmk.rename("market")], axis=1
        ).dropna()
        values = pd.Series(np.nan, index=paired.index, dtype=float)

        if len(paired) >= window:
            asset_loss = _sliding(-paired["asset"].to_numpy(), window)
            market_loss = _sliding(-paired["market"].to_numpy(), window)

            asset_sorted = np.sort(asset_loss, axis=1)[:, ::-1]
            market_sorted = np.sort(market_loss, axis=1)[:, ::-1]

            var_asset = asset_sorted[:, k]
            var_market = market_sorted[:, k]

            with np.errstate(divide="ignore", invalid="ignore"):
                logs = np.log(market_sorted[:, :k]) - np.log(var_market)[:, None]
            logs = np.where(np.isfinite(logs), logs, 0.0)
            sum_logs = logs.sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                alpha_market = np.where(sum_logs > 0, k / sum_logs, np.nan)

            co_exceed = (
                (asset_loss >= var_asset[:, None]) & (market_loss >= var_market[:, None])
            ).sum(axis=1)
            tau = co_exceed / k

            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(var_market > 0, var_asset / var_market, np.nan)
                beta = tau * np.power(ratio, 1.0 / alpha_market)

            values.iloc[window - 1 :] = np.where(np.isfinite(beta), beta, np.nan)

        out[name] = values.reindex(returns_daily.index)
    return pd.DataFrame(out)
