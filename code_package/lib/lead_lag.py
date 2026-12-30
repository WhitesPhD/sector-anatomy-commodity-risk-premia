"""Lead-lag between the sector-adjusted and sector-wide channels of momentum.

The estimation behind ``25_lead_lag.py`` (``Table_lead_lag.tex``) and the lead-lag panel of
``Table_momentum_mechanisms.tex``, written by ``26_slow_moving_capital.py``. The
specifications are documented in the docstring of ``25_lead_lag.py``.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from lib import decomposition as dec, portfolios as pf
from lib.inference import driscoll_kraay, newey_west_lags
from lib.raw_inputs import project_root

__all__ = ["MOMENTUM_FAMILY", "HEADLINE", "HORIZONS", "SHOWN", "LEVEL", "load",
           "portfolio_predictive", "sector_series", "sector_predictive"]

PANEL = "commodity_panel.h5"

#: The momentum and residual-momentum characteristics, and the headline member.
MOMENTUM_FAMILY: Tuple[str, ...] = ("mom_2_1", "mom_3", "mom_6", "mom_9", "mom_12", "mom_12_7",
                                    "mom_24", "mom_36", "mom_60", "resid_mom_6m",
                                    "resid_mom_12m")
HEADLINE = "mom_12"

#: Forecast horizons, in months, and those shown in the table.
HORIZONS = tuple(range(1, 13))
SHOWN = (1, 2, 3, 6, 12)
LEVEL = 0.05


def load() -> dict:
    with pd.HDFStore(project_root() / "Data" / PANEL, "r") as store:
        sample = store.select("/meta/sample").set_index("sample").loc["main"]
        start, end = pd.Timestamp(sample["start"]), pd.Timestamp(sample["end"])
        window = slice(start, end)
        tercile = {c: store.select(f"/hml/{c}").loc[window]
                   for c in ("sector_wide", "sector_adjusted")}
        linear = {c: store.select(f"/hml_linear/{c}").loc[window]
                  for c in ("sector_wide", "sector_adjusted")}
        returns = store.select("/returns/monthly")
        first = start - pd.offsets.MonthEnd(1)
        signals = {n: store.select(f"/characteristics/{n}").loc[first:end]
                   for n in MOMENTUM_FAMILY}
    return {"tercile": tercile, "linear": linear, "returns": returns, "signals": signals,
            "window": window, "signs": pf.load_signs(), "sectors": dec.load_sectors()}


def lags_for(h: int, n_obs: int) -> int:
    return max(h, newey_west_lags(n_obs))


def portfolio_predictive(sw: pd.Series, sa: pd.Series, h: int) -> Dict[str, float]:
    """b_h of r^SW_{t+h} on r^SA_t, controlling for r^SW_t, with Newey-West errors."""
    frame = pd.DataFrame({"y": sw.shift(-h), "sa": sa, "sw": sw}).dropna()
    fit = sm.OLS(frame["y"], sm.add_constant(frame[["sa", "sw"]])).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags_for(h, len(frame))})
    return {"b": float(fit.params["sa"]), "t": float(fit.tvalues["sa"]),
            "p": float(fit.pvalues["sa"]), "n": len(frame)}


def sector_series(data: dict, name: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """``x_{s,t}`` and ``R_{s,t}``, months by sectors, over the main sample."""
    returns, sectors = data["returns"], data["sectors"]
    weights = pf.linear_weights(data["signals"][name], sectors,
                                sign=data["signs"][name])["sector_adjusted"]
    held = weights.shift(1).reindex(index=returns.index, columns=returns.columns)
    labels = pd.Series(sectors).reindex(returns.columns)
    x = (held * returns).T.groupby(labels).sum(min_count=1).T
    R = returns.T.groupby(labels).mean().T
    window = data["window"]
    return x.loc[window], R.loc[window]


def sector_predictive(x: pd.DataFrame, R: pd.DataFrame, h: int) -> Dict[str, float]:
    """b_h of R_{s,t+h} on x_{s,t}, with R_{s,t} and sector effects; Driscoll-Kraay errors."""
    rows = []
    for s in x.columns:
        frame = pd.DataFrame({"y": R[s].shift(-h), "x": x[s], "r": R[s]}).dropna()
        frame["sector"] = s
        frame["period"] = frame.index
        rows.append(frame)
    panel = pd.concat(rows)
    dummies = pd.get_dummies(panel["sector"], dtype=float)
    design = pd.concat([panel[["x", "r"]], dummies], axis=1)
    X = design.to_numpy()
    coef, *_ = np.linalg.lstsq(X, panel["y"].to_numpy(), rcond=None)
    resid = panel["y"].to_numpy() - X @ coef
    n_periods = panel["period"].nunique()
    cov = driscoll_kraay(X, resid, panel["period"].to_numpy(), lags_for(h, n_periods))
    t = coef[0] / np.sqrt(cov[0, 0])
    return {"b": float(coef[0]), "t": float(t),
            "p": float(2 * stats.norm.sf(abs(t))), "n": len(panel)}
