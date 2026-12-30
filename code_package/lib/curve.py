"""Price-based characteristics: the futures curve and price-level signals.

Covers `basis`, `rel_basis`, `value`, `seasonality` and `weeks_52high`.

Price input
-----------
Every definition in the Internet Appendix that involves ``F`` names the price of a
nearby futures contract. That is the quoted settlement price of the contract, which is what
``Data/commodity_panel.h5`` holds under ``/prices``.

Maturity gaps
-------------
`rel_basis` divides each curve segment by its maturity gap. Those gaps are not constant:
delivery cycles are irregular and differ across commodities. The gap between consecutive
nearby contracts at any date follows from the commodity's delivery months, as listed in the
Internet Appendix table of commodity futures, and the calendar month. See
:data:`DELIVERY_MONTHS`.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "DELIVERY_MONTHS",
    "maturity_gap_months",
    "basis",
    "relative_basis",
    "value",
    "seasonality",
    "weeks_52_high",
]

ALL_MONTHS = tuple(range(1, 13))

#: Delivery months per commodity, as listed in the Internet Appendix table of commodity
#: futures.
DELIVERY_MONTHS: Dict[str, Sequence[int]] = {
    # Energy
    "Brent Crude Oil": ALL_MONTHS,
    "Gasoline": ALL_MONTHS,
    "WTI Crude Oil": ALL_MONTHS,
    "Heating Oil": ALL_MONTHS,
    "Natural Gas": ALL_MONTHS,
    "Propane": ALL_MONTHS,
    "Unlead. Gasoline": ALL_MONTHS,
    # Grains & Oilseeds
    "Canola": (1, 3, 5, 7, 11),
    "Palm Oil": ALL_MONTHS,
    "Butter": ALL_MONTHS,
    "Cheese": ALL_MONTHS,
    "Oats": (3, 5, 7, 9, 12),
    "Rough Rice": (1, 3, 5, 7, 9, 11),
    "Corn": (3, 5, 7, 9, 12),
    "Soybean Meal": (1, 3, 5, 7, 8, 9, 10, 12),
    "Soybean Oil": (1, 3, 5, 7, 8, 9, 10, 12),
    "Soybeans": (1, 3, 5, 7, 8, 9, 11),
    "Wheat (SRW)": (2, 3, 5, 7, 9, 12),
    "Wheat (HRW)": (3, 5, 7, 9, 12),
    "Barley": (4, 5, 6, 7),
    "Cottonseed": (4, 5, 6, 7),
    # Livestock
    "Feeder Cattle": (1, 4, 5, 8, 9, 11),
    "Lean Hogs": (2, 4, 5, 6, 7, 8, 10, 12),
    "Live Cattle": (2, 4, 6, 8, 10, 12),
    "Pork Bellies": (2, 3, 10, 11, 12),
    # Metals
    "Aluminium": ALL_MONTHS,
    "Cobalt": ALL_MONTHS,
    "Copper": (3, 5, 7, 9, 12),
    "Gold": (2, 4, 6, 8, 10, 12),
    "Palladium": (3, 6, 9, 12),
    "Platinum": (1, 4, 7, 10),
    "Silver": (3, 5, 7, 9, 12),
    "Iron Ore": ALL_MONTHS,
    "Lead": ALL_MONTHS,
    "Nickel": ALL_MONTHS,
    "Tin": ALL_MONTHS,
    "Zinc": ALL_MONTHS,
    # Softs
    "Cocoa": (3, 5, 7, 9, 12),
    "Coffee": (3, 5, 7, 9, 12),
    "Cotton": (3, 5, 7, 10, 12),
    "Orange Juice": (1, 3, 5, 7, 9, 11),
    "Sugar": (3, 5, 7, 10),
    "Ethanol": ALL_MONTHS,
    "Lumber": (1, 3, 5, 7, 9, 11),
    "Milk": ALL_MONTHS,
    "Rubber": ALL_MONTHS,
}


def _next_delivery_offsets(month: int, cycle: Sequence[int], count: int = 3) -> list:
    """Months from ``month`` to each of the next ``count`` delivery months in ``cycle``."""
    cycle = sorted(set(int(m) for m in cycle))
    offsets = []
    year_shift = 0
    while len(offsets) < count:
        for m in cycle:
            target = m + 12 * year_shift
            if target >= month:
                offsets.append(target - month)
                if len(offsets) == count:
                    break
        year_shift += 1
        if year_shift > count + 2:  # defensive; cannot trigger for a non-empty cycle
            break
    return offsets[:count]


def maturity_gap_months(index: pd.DatetimeIndex, commodity: str) -> pd.DataFrame:
    """Gaps ``T2 - T1`` and ``T3 - T2`` in months, for each date.

    Derived from the commodity's delivery cycle and the calendar month of each date. A
    contract trading all twelve months has constant gaps of one; Gold, trading six delivery
    months, has constant gaps of two; irregular cycles such as Soybeans alternate.

    Gaps are assigned by calendar month, not by the roll date of the nearby contract, so
    near a roll the sequence can be shifted by one position within the cycle.
    """
    cycle = DELIVERY_MONTHS.get(commodity)
    if cycle is None:
        raise KeyError(f"no delivery cycle recorded for {commodity!r}")

    cache = {}
    g1 = np.empty(len(index))
    g2 = np.empty(len(index))
    for i, ts in enumerate(index):
        m = ts.month
        if m not in cache:
            off = _next_delivery_offsets(m, cycle, count=3)
            cache[m] = (off[1] - off[0], off[2] - off[1])
        g1[i], g2[i] = cache[m]
    return pd.DataFrame({"gap_1_2": g1, "gap_2_3": g2}, index=index)


def basis(price_1st: pd.DataFrame, price_2nd: pd.DataFrame) -> pd.DataFrame:
    """``ln(F2 / F1)``, the log spread between first- and second-nearby prices.

    Erb and Harvey (2006); Szymanowska et al. (2014), as stated in the appendix.
    """
    return np.log(price_2nd) - np.log(price_1st)


def relative_basis(
    price_1st: pd.DataFrame,
    price_2nd: pd.DataFrame,
    price_3rd: pd.DataFrame,
) -> pd.DataFrame:
    """``(lnF1 - lnF2)/(T2 - T1) - (lnF2 - lnF3)/(T3 - T2)``.

    Gu, Kurov and Wolfe (2019), as stated in the appendix: the difference between the slope
    of the near and far ends of the futures curve, each slope expressed per unit of
    maturity.
    """
    common = price_1st.columns.intersection(price_2nd.columns).intersection(price_3rd.columns)
    near = np.log(price_1st[common]) - np.log(price_2nd[common])
    far = np.log(price_2nd[common]) - np.log(price_3rd[common])

    out = {}
    for name in common:
        gaps = maturity_gap_months(price_1st.index, name)
        out[name] = near[name] / gaps["gap_1_2"] - far[name] / gaps["gap_2_3"]
    return pd.DataFrame(out, index=price_1st.index)


def value(price_monthly: pd.DataFrame) -> pd.DataFrame:
    """``ln(mean(F[t-66 : t-55]) / F_t)``, the log ratio of historical to current price.

    Asness, Moskowitz and Pedersen (2013), as stated in the appendix: the average
    first-nearby price from 4.5 to 5.5 years prior, relative to the current price.
    """
    historical = price_monthly.shift(55).rolling(12).mean()
    return np.log(historical / price_monthly)


def seasonality(price_monthly: pd.DataFrame) -> pd.DataFrame:
    """``F_t / mean(F[t-11 : t]) - 1``, price relative to its trailing 12-month average.
    """
    return price_monthly / price_monthly.rolling(12).mean() - 1.0


def weeks_52_high(price_weekly: pd.DataFrame) -> pd.DataFrame:
    """``F_t / max(F over the trailing 52 weeks)``.

    George and Hwang (2004), as stated in the appendix.
    """
    return price_weekly / price_weekly.rolling(52).max()
