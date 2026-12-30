"""Recession months, the one dating used by every business-cycle result in the paper.

A month is a recession month if FRED's daily recession indicator ``USRECD`` equals one on
at least one day of that month.
"""

from __future__ import annotations

import pandas as pd

from .raw_inputs import load_recession_indicator

__all__ = ["recession_months"]


def recession_months() -> pd.PeriodIndex:
    """Months in which ``USRECD`` equals one on at least one day."""
    daily = load_recession_indicator()
    monthly = daily.groupby(daily.index.to_period("M")).max()
    return pd.PeriodIndex(monthly.index[monthly > 0], freq="M")
