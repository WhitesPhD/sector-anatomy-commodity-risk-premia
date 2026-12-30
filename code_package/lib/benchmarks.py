"""Benchmark factor models.

Both benchmarks are built from the unadjusted characteristics. ``WITH_MARKET`` adds the
equal-weighted commodity market factor to each. Used by ``08_benchmark_alphas.py``,
``07_effective_dimension.py``, ``24_pseudo_sectors.py`` and ``31_model_checks.py``.
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

__all__ = ["BENCHMARKS", "WITH_MARKET", "ALL_BENCHMARKS", "MARKET", "market_factor",
           "benchmark_factors"]

#: Benchmark factor sets, named by the characteristic that carries each factor. ``mom_12`` is
#: the twelve-month cumulative return; the sort applies a further one-month lag, so the
#: signal held in month t spans t-12 to t-1.
BENCHMARKS: Dict[str, List[str]] = {
    "3-factor": ["mom_12", "basis", "basis_mom"],
    "5-factor": ["mom_12", "basis", "basis_mom", "value", "hedging_press"],
}

#: Name of the commodity market factor in a factor frame.
MARKET = "MKT"

#: The two benchmarks with the market factor added.
WITH_MARKET: Dict[str, List[str]] = {
    "4-factor": BENCHMARKS["3-factor"] + [MARKET],
    "6-factor": BENCHMARKS["5-factor"] + [MARKET],
}

ALL_BENCHMARKS: Dict[str, List[str]] = {**BENCHMARKS, **WITH_MARKET}


def market_factor(returns: pd.DataFrame) -> pd.Series:
    """Equal-weighted average return of the commodities with a return in each month."""
    return returns.mean(axis=1, skipna=True).rename(MARKET)


def benchmark_factors(hml_unadjusted: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """Every benchmark factor as one frame: the unadjusted HML returns and ``MKT``.

    Characteristics that are not benchmark factors are dropped; the frame is indexed like
    ``hml_unadjusted``.
    """
    names = sorted({f for factors in ALL_BENCHMARKS.values() for f in factors} - {MARKET})
    frame = hml_unadjusted[names].copy()
    frame[MARKET] = market_factor(returns).reindex(frame.index)
    return frame
