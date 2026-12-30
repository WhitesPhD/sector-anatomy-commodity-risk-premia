"""Exposure-weighted factors and pricing tests of the model of Appendix A.

Used by ``31_model_checks.py`` (Table IA.23).

A factor holds, at month ``t``, weights proportional to one component of hedgers' exposure,
scaled so that gross exposure (the sum of absolute weights) is 2, over month ``t+1``. For the
sector-adjusted component, which sums to zero within every sector, this is unit gross long and
unit gross short exposure; the sector-wide and total components need not be long-short.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import decomposition as dec, portfolios as pf
from .benchmarks import MARKET, market_factor
from .inference import grs_full_rank, newey_west_lags

COMPONENTS = ("adjusted", "wide", "total")
MONTHS = 12
PCT = 100
FACTORS = {"F_W": "wide", "F_A": "adjusted", "F_U": "total"}
DESIGNS = {
    "sector_adjusted": ("F_A", [("F", ["F_A"]), ("F_MKT", ["F_A", MARKET]), ("MKT", [MARKET])]),
    "sector_wide": ("F_W", [("F", ["F_W"]), ("F_MKT", ["F_W", MARKET]), ("MKT", [MARKET])]),
    "unadjusted": ("F_U", [("F", ["F_U"]), ("F_MKT", ["F_U", MARKET]),
                           ("WA", ["F_W", "F_A"]), ("WA_MKT", ["F_W", "F_A", MARKET]),
                           ("MKT", [MARKET])]),
}


def net_positions(positions: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Net position over open interest, months by commodities."""
    return positions.pivot(index="date", columns="commodity", values=f"{prefix}_Net_OI")


def mean_test(series: pd.Series) -> Dict[str, float]:
    """Mean of a monthly series with a Newey-West ``t``-statistic."""
    y = series.dropna()
    fit = sm.OLS(y.to_numpy(), np.ones(len(y))).fit(
        cov_type="HAC", cov_kwds={"maxlags": newey_west_lags(len(y))})
    return {"mean": float(y.mean()), "t": float(fit.tvalues[0]), "months": len(y),
            "lags": newey_west_lags(len(y))}


def scale_gross(weights: pd.DataFrame) -> pd.DataFrame:
    """Scale each month's weights so that the sum of absolute weights is 2."""
    scale = weights.abs().sum(axis=1) / 2
    return weights.div(scale.where(scale > 0), axis=0)


def component_weights(exposure: pd.DataFrame, sectors: Dict[str, str],
                      component: str = "adjusted") -> pd.DataFrame:
    """Weights proportional to one component of exposure, scaled by ``scale_gross``.

    ``component`` is ``"adjusted"`` (deviation from the sector mean), ``"wide"`` (the sector
    mean, constant within sector) or ``"total"`` (the exposure itself).
    """
    if component not in COMPONENTS:
        raise ValueError(f"component must be one of {COMPONENTS}, got {component!r}")
    total, wide, adjusted = dec.decompose(exposure, sectors, restandardize=False)
    chosen = {"adjusted": adjusted, "wide": wide, "total": total}[component]
    return scale_gross(chosen)


def factor_return(returns: pd.DataFrame, weights: pd.DataFrame, name: str = "F") -> pd.Series:
    """Return of the weighted portfolio over the month after the weights are formed."""
    return pf.linear_returns(returns, weights).rename(name)


def price(assets: pd.DataFrame, factors: pd.DataFrame) -> Dict[str, object]:
    """Time-series regressions of the test assets on the factors.

    Returns the GRS statistic and ``p``-value (on a maximal linearly independent subset of
    the assets), the number of assets and months used, the assets dropped for that subset,
    and the medians across assets of ``|alpha|`` (monthly, in the units of the returns) and
    of the regression ``R^2``.
    """
    stat, p, n, k, t, dropped = grs_full_rank(assets, factors)
    design = sm.add_constant(factors).to_numpy()
    coef, *_ = np.linalg.lstsq(design, assets.to_numpy(), rcond=None)
    resid = assets.to_numpy() - design @ coef
    r2 = 1 - resid.var(axis=0) / assets.to_numpy().var(axis=0)
    return {"grs": stat, "p": p, "n": n, "k": k, "t": t, "dropped": dropped,
            "alpha": float(np.median(np.abs(coef[0]))), "r2": float(np.median(r2))}


def aligned(assets: pd.DataFrame, factors: pd.DataFrame, window: slice,
            required: Sequence[str]) -> pd.DataFrame:
    """Assets and factors on the months of ``window`` where ``required`` factors exist,
    keeping only assets observed in every such month."""
    frame = pd.concat([factors, assets], axis=1).loc[window]
    frame = frame.dropna(subset=list(required)).dropna(axis=1, how="any")
    return frame


def exposure_factors(exposure: pd.DataFrame, returns: pd.DataFrame,
                     sectors: Dict[str, str]) -> pd.DataFrame:
    """``F_W``, ``F_A``, ``F_U`` and the market factor, months by factors."""
    frames = [factor_return(returns, component_weights(exposure, sectors, c), n)
              for n, c in FACTORS.items()]
    return pd.concat([*frames, market_factor(returns)], axis=1)


def channel_tests(exposure: pd.DataFrame, data: dict, drop=()) -> Dict[str, object]:
    """Corollary 2 on each channel for one exposure measure.

    ``data`` holds ``returns``, ``test`` (a dict of the three HML panels), ``window`` and
    ``sectors``. For each test-asset panel the matching factor is priced alone, with the
    market factor and against the market factor alone, and the unadjusted panel also on the
    two-component model. Alphas are annualized in percent and ``R^2`` is in percent.
    """
    factors = exposure_factors(exposure, data["returns"], data["sectors"])
    out: Dict[str, object] = {}
    for key, (main, specs) in DESIGNS.items():
        assets = data["test"][key].drop(columns=list(drop))
        frame = aligned(assets, factors, data["window"], factors.columns)
        test_assets = frame.drop(columns=factors.columns)
        block = {"factor": mean_test(frame[main]), "first": frame.index.min(),
                 "last": frame.index.max(), "assets": test_assets.shape[1],
                 "months": len(frame)}
        for tag, cols in specs:
            result = price(test_assets, frame[cols])
            result["alpha"] *= MONTHS * PCT
            result["r2"] *= PCT
            block[tag] = result
        out[key] = block
    return out
