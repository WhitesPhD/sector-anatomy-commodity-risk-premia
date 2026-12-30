"""Trading-frictions characteristics: turnover, volume and illiquidity.

Definitions follow the Internet Appendix.

Volume inputs
-------------
Trading volume is the daily aggregate volume in contracts. Weekly and monthly volume are
formed by summing daily volume.

Open interest is total open interest, weekly and at month end. Both volume and open
interest are aggregated across contract months.

Dollar volume is settlement price times volume times the contract size recorded in
``config/contract_units.yaml``. Commodities without a recorded contract size carry no
dollar-volume characteristics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yaml
from statsmodels.regression.rolling import RollingOLS

__all__ = [
    "load_contract_units",
    "weekly_volume",
    "monthly_volume",
    "dollar_volume_daily",
    "turnover",
    "abnormal_turnover",
    "dollar_trading_volume",
    "de_trended_turnover",
    "volume_trend",
    "volume_volatility",
    "coefficient_of_variation_turnover",
    "coefficient_of_variation_dollar_volume",
    "illiquidity",
    "zero_trading_days",
    "momentum_high_volume",
]


def load_contract_units() -> Dict[str, Optional[float]]:
    path = Path(__file__).resolve().parents[1] / "config" / "contract_units.yaml"
    with open(path) as handle:
        return yaml.full_load(handle)["units_per_contract"]


def weekly_volume(volume_daily: pd.DataFrame) -> pd.DataFrame:
    """Total contracts traded each week, on the Sunday-anchored grid of the weekly inputs."""
    return volume_daily.resample("W").sum(min_count=1)


def monthly_volume(volume_daily: pd.DataFrame) -> pd.DataFrame:
    """Total contracts traded each calendar month."""
    return volume_daily.resample("ME").sum(min_count=1)


def dollar_volume_daily(
    price_daily: pd.DataFrame,
    volume_daily: pd.DataFrame,
    units: Optional[Dict[str, Optional[float]]] = None,
) -> pd.DataFrame:
    """Dollars traded each day: price x contracts x units per contract."""
    units = load_contract_units() if units is None else units
    common = price_daily.columns.intersection(volume_daily.columns)
    out = {}
    for name in common:
        size = units.get(name)
        if size is None:
            continue
        out[name] = price_daily[name] * volume_daily[name] * float(size)
    return pd.DataFrame(out, index=volume_daily.index)


def _log_turnover(volume: pd.DataFrame, open_interest: pd.DataFrame) -> pd.DataFrame:
    common = volume.columns.intersection(open_interest.columns)
    oi = open_interest[common].reindex(volume.index)
    ratio = volume[common] / oi
    return np.log(ratio.where(ratio > 0))


def turnover(
    volume_weekly: pd.DataFrame,
    open_interest_weekly: pd.DataFrame,
    weeks: int = 12,
) -> pd.DataFrame:
    """``ln(vol / oi)``, averaged over twelve weeks.

    Amihud and Mendelson (1986).
    """
    return _log_turnover(volume_weekly, open_interest_weekly).rolling(weeks).mean()


def abnormal_turnover(
    volume_weekly: pd.DataFrame,
    open_interest_weekly: pd.DataFrame,
    returns_weekly: pd.DataFrame,
    window: int = 52,
) -> pd.DataFrame:
    """Residual of log turnover from its own dynamics and return terms, 52-week window.

    Connolly and Stivers (2003):
    ``to_t = g0 + sum_{k=1..6} g_k to_{t-k} + g7|r_t| + g8 d_t|r_t| + g9|r_{t-1}| +
    g10 d_{t-1}|r_{t-1}| + e_t`` with ``d_t = 1`` when ``r_t < 0``. The characteristic is
    the residual for the most recent week of each window.
    """
    to = _log_turnover(volume_weekly, open_interest_weekly)
    out = {}
    for name in to.columns:
        if name not in returns_weekly.columns:
            continue
        r = returns_weekly[name].reindex(to.index)
        frame = pd.DataFrame({"to": to[name]})
        for k in range(1, 7):
            frame[f"to_lag{k}"] = frame["to"].shift(k)
        frame["abs_r"] = r.abs()
        frame["neg_abs_r"] = (r < 0).astype(float) * r.abs()
        frame["abs_r_lag1"] = frame["abs_r"].shift(1)
        frame["neg_abs_r_lag1"] = frame["neg_abs_r"].shift(1)
        frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
        if len(frame) < window:
            out[name] = pd.Series(np.nan, index=to.index)
            continue
        regressors = [c for c in frame.columns if c != "to"]
        exog = sm.add_constant(frame[regressors])
        params = RollingOLS(frame["to"], exog, window=window).fit().params
        fitted = (exog * params).sum(axis=1).where(params.notna().all(axis=1))
        out[name] = (frame["to"] - fitted).reindex(to.index)
    return pd.DataFrame(out)


def dollar_trading_volume(dollar_volume_monthly: pd.DataFrame) -> pd.DataFrame:
    """Log of total monthly dollar trading volume.

    Chordia, Subrahmanyam and Anshuman (2001).
    """
    return np.log(dollar_volume_monthly.where(dollar_volume_monthly > 0))


def de_trended_turnover(
    volume_monthly: pd.DataFrame,
    open_interest_monthly: pd.DataFrame,
    months: int = 12,
) -> pd.DataFrame:
    """Current log turnover minus its average over the previous twelve months.

    Chen, Hong and Stein (2001): ``to_t - (1/12) sum_{j=1..12} to_{t-j}``.
    """
    to = _log_turnover(volume_monthly, open_interest_monthly)
    return to - to.shift(1).rolling(months).mean()


def volume_trend(volume_monthly: pd.DataFrame, months: int = 6) -> pd.DataFrame:
    """Six-month momentum in trading volume, ``prod_{s=t-5..t}(1 + %dvol_s) - 1``.

    Gallant, Rossi and Tauchen (1992).
    """
    # fill_method=None: a month with no reported volume yields a missing growth rate rather
    # than one measured against the last observed month, so no growth observation spans a
    # gap in the volume series.
    growth = volume_monthly.pct_change(fill_method=None)
    return (1.0 + growth).rolling(months).apply(np.prod, raw=True) - 1.0


def volume_volatility(volume_monthly: pd.DataFrame, months: int = 36) -> pd.DataFrame:
    """Log standard deviation of monthly trading volume over 36 months.

    Chordia, Subrahmanyam and Anshuman (2001).
    """
    sd = volume_monthly.rolling(months).std(ddof=0)
    return np.log(sd.where(sd > 0))


def _log_cv(series: pd.DataFrame, months: int) -> pd.DataFrame:
    ratio = series.rolling(months).var() / series.rolling(months).mean().abs()
    return np.log(ratio.where(ratio > 0))


def coefficient_of_variation_turnover(
    volume_monthly: pd.DataFrame,
    open_interest_monthly: pd.DataFrame,
    months: int = 36,
) -> pd.DataFrame:
    """``ln( V(to) / |mean(to)| )`` over 36 months, with ``to`` the log turnover.

    Chordia, Subrahmanyam and Anshuman (2001).
    """
    return _log_cv(_log_turnover(volume_monthly, open_interest_monthly), months)


def coefficient_of_variation_dollar_volume(
    dollar_volume_monthly: pd.DataFrame,
    months: int = 36,
) -> pd.DataFrame:
    """``ln( V(%d$vol) / |mean(%d$vol)| )`` over 36 months.

    Chordia, Subrahmanyam and Anshuman (2001).
    """
    # fill_method=None for the same reason as in volume_trend: no growth rate across a gap.
    return _log_cv(dollar_volume_monthly.pct_change(fill_method=None), months)


def _price_impact_daily(returns_daily, dollar_volume):
    common = returns_daily.columns.intersection(dollar_volume.columns)
    dvol = dollar_volume[common].reindex(returns_daily.index)
    return returns_daily[common].abs() / dvol.where(dvol > 0)


def illiquidity(returns_daily: pd.DataFrame, dollar_volume: pd.DataFrame) -> pd.DataFrame:
    """Monthly average of ``|r| / $vol x 10^6``.

    Amihud (2002).
    """
    return (_price_impact_daily(returns_daily, dollar_volume) * 1e6).resample("ME").mean()


def zero_trading_days(volume_daily: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    """Turnover-adjusted count of zero-volume days over the prior year.

    Liu (2006), as stated in the appendix:
    ``[#zero-volume days + (1/vol_sum)/deflator] x 252/NoTD`` with
    ``deflator = 2 x vol_sum / 10^6`` and ``NoTD`` the number of days with non-missing
    volume in the window.
    """
    observed = volume_daily.notna().rolling(window).sum()
    zeros = (volume_daily == 0).where(volume_daily.notna()).rolling(window).sum()
    vol_sum = volume_daily.rolling(window, min_periods=1).sum()
    deflator = 2.0 * vol_sum / 1e6
    adjustment = (1.0 / vol_sum.where(vol_sum > 0)) / deflator
    return (zeros + adjustment) * window / observed.where(observed > 0)


def momentum_high_volume(
    returns_monthly: pd.DataFrame,
    volume_monthly: pd.DataFrame,
    months: int = 9,
) -> pd.DataFrame:
    """Nine-month cumulative return divided by average monthly trading volume.

    Lee and Swaminathan (2000).
    """
    common = returns_monthly.columns.intersection(volume_monthly.columns)
    momentum = (1.0 + returns_monthly[common]).rolling(months).apply(np.prod, raw=True) - 1.0
    average_volume = volume_monthly[common].reindex(returns_monthly.index).rolling(months).mean()
    return momentum / average_volume.where(average_volume > 0)
