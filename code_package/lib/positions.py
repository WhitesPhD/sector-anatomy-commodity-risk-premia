"""Characteristics built from CFTC trader positions.

Definitions follow the Internet Appendix. All three average a weekly series over
the past twelve weeks, so the averaging is applied on the weekly grid and the result is
converted to monthly afterwards.

The weekly inputs are the ``HP_weekly``, ``SP_weekly`` and ``NL_weekly`` groups of the raw
HDF store (``Commodity_HDFStore.h5``). ``HP_weekly`` and ``SP_weekly`` hold the weekly
ratios, which are only averaged here.
"""

from __future__ import annotations

import pandas as pd

__all__ = ["hedging_pressure", "speculative_pressure", "net_trading"]

AVERAGING_WEEKS = 12


def hedging_pressure(hp_weekly: pd.DataFrame, weeks: int = AVERAGING_WEEKS) -> pd.DataFrame:
    """Hedgers' net short position over their total, averaged over twelve weeks.

    Basu and Miffre (2013).
    """
    return hp_weekly.rolling(weeks).mean()


def speculative_pressure(sp_weekly: pd.DataFrame, weeks: int = AVERAGING_WEEKS) -> pd.DataFrame:
    """Non-commercial traders' net long position over their total, averaged over twelve weeks.

    Fan, Fernandez-Perez, Fuertes and Miffre (2020).
    """
    return sp_weekly.rolling(weeks).mean()


def net_trading(
    net_long_weekly: pd.DataFrame,
    open_interest_weekly: pd.DataFrame,
    weeks: int = AVERAGING_WEEKS,
) -> pd.DataFrame:
    """Change in net long positions over lagged open interest, averaged over twelve weeks.

    Kang, Rouwenhorst and Tang (2020).
    """
    common = net_long_weekly.columns.intersection(open_interest_weekly.columns)
    change = net_long_weekly[common].diff()
    lagged_oi = open_interest_weekly[common].shift(1)
    ratio = (change / lagged_oi).replace([float("inf"), float("-inf")], pd.NA)
    return ratio.astype(float).rolling(weeks).mean()
