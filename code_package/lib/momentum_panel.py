"""Commodity-month panels and fixed-effects regressions for the momentum tests.

Shared by ``26_slow_moving_capital.py`` and ``28_momentum_frictions.py``. A panel row is a
commodity ``i`` in signal month ``t``: the next-month return ``r_{i,t+1}``, the sector-wide and
sector-adjusted components of the momentum signal (``lib.decomposition``, rank-standardized and
oriented by the characteristic's sign), and any further regressors aligned to the same
commodity-months.

Proxies
-------
Each proxy of the interaction tests is a monthly commodity-level series, oriented so that
higher values mean more friction and standardized across commodities each month
(``standardize``). ``PROXY_SOURCES`` records where each one comes from:

``illiq``, ``zero_days``, ``basis``, ``delay``
    The characteristic of that name, as stored.
``inverse_oi``
    ``-log`` of month-end open interest (``/liquidity/open_interest_monthly``).
``info_continuity``
    Minus information discreteness (``info_discret``): the sign is reversed so that higher
    values mean more friction.

Estimation
----------
``fit_fe`` is OLS with sector and month fixed effects and standard errors clustered by
commodity and by month (Cameron, Gelbach and Miller 2011). When the two-way covariance of the
coefficients of interest is not positive semi-definite, it falls back to clustering by month.
If LAPACK's divide-and-conquer SVD fails to converge, the same pseudo-inverse is computed with
its standard driver (``_ols``).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.linalg
import statsmodels.api as sm

from lib import decomposition as dec, portfolios as pf
from lib.raw_inputs import project_root

PANEL = "commodity_panel.h5"

#: Proxy key -> (stored characteristic, orientation). ``None`` marks inverse open interest.
PROXY_SOURCES: Dict[str, Tuple[Optional[str], float]] = {
    "illiq": ("illiq", 1.0),
    "zero_days": ("zero_days", 1.0),
    "inverse_oi": (None, 1.0),
    "basis": ("basis", 1.0),
    "delay": ("delay", 1.0),
    "info_continuity": ("info_discret", -1.0),
}


def load_inputs(momentum: str, proxies: Iterable[str],
                characteristics: Iterable[str] = ()) -> dict:
    """Returns, the momentum signal, the proxies and further characteristics, signal months.

    Signals run from the month before the main sample starts to the month before it ends, so
    that the next-month return covers the main sample.
    """
    with pd.HDFStore(project_root() / "Data" / PANEL, "r") as store:
        sample = store.select("/meta/sample").set_index("sample").loc["main"]
        start, end = pd.Timestamp(sample["start"]), pd.Timestamp(sample["end"])
        signal_window = slice(start - pd.offsets.MonthEnd(1), end - pd.offsets.MonthEnd(1))
        returns = store.select("/returns/monthly")
        signal = store.select(f"/characteristics/{momentum}").loc[signal_window]
        loaded = {}
        for key in proxies:
            source, orientation = PROXY_SOURCES[key]
            if source is None:
                oi = store.select("/liquidity/open_interest_monthly").loc[signal_window]
                loaded[key] = -np.log(oi.where(oi > 0))
            else:
                loaded[key] = store.select(f"/characteristics/{source}").loc[signal_window]
                if orientation < 0:
                    loaded[key] = -loaded[key]
        extra = {name: store.select(f"/characteristics/{name}").loc[signal_window]
                 for name in characteristics}
    return {"returns": returns, "momentum": signal, "proxies": loaded,
            "characteristics": extra, "signal_window": signal_window,
            "sectors": dec.load_sectors(), "sign": pf.load_signs()[momentum]}


def standardize(frame: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional z-score each month over the commodities with a value."""
    return frame.sub(frame.mean(axis=1), axis=0).div(frame.std(axis=1, ddof=1), axis=0)


def build_panel(data: dict, extra: Optional[Dict[str, pd.DataFrame]] = None,
                zscore: Iterable[str] = ()) -> pd.DataFrame:
    """Long panel of next-month returns, both momentum components and ``extra`` regressors.

    ``extra`` maps a column name to a months-by-commodities frame; it is aligned to the
    momentum signal, and the names listed in ``zscore`` are then standardized across
    commodities each month. Rows with any missing value are dropped.
    """
    _, wide, adjusted = dec.decompose(data["momentum"], data["sectors"])
    wide, adjusted = wide * data["sign"], adjusted * data["sign"]
    nxt = data["returns"].shift(-1).reindex(index=adjusted.index, columns=adjusted.columns)
    columns = {"r": nxt.stack(future_stack=True), "sa": adjusted.stack(future_stack=True),
               "sw": wide.stack(future_stack=True)}
    zscore = set(zscore)
    for name, frame in (extra or {}).items():
        aligned = frame.reindex(index=adjusted.index, columns=adjusted.columns)
        if name in zscore:
            aligned = standardize(aligned)
        columns[name] = aligned.stack(future_stack=True)
    panel = pd.DataFrame(columns).dropna()
    panel.index.names = ["month", "commodity"]
    panel = panel.reset_index()
    panel["sector"] = panel["commodity"].map(data["sectors"])
    return panel


def _ols(y: pd.Series, design: pd.DataFrame, **fit_kwargs):
    """OLS through statsmodels' pseudo-inverse.

    LAPACK's divide-and-conquer SVD (``gesdd``), which the pseudo-inverse uses, occasionally
    fails to converge on large dummy designs that are well conditioned. The pseudo-inverse is
    then computed with the standard driver (``gesvd``), with the cutoff of statsmodels'
    ``pinv_extended``, and passed to the model, so the estimates and every covariance built
    on them are those of the default fit.
    """
    try:
        return sm.OLS(y, design).fit(**fit_kwargs)
    except np.linalg.LinAlgError:
        model = sm.OLS(y, design)
        u, s, vt = scipy.linalg.svd(model.wexog, full_matrices=False, lapack_driver="gesvd")
        inverse = np.where(s > 1e-15 * s.max(), 1.0 / s, 0.0)
        model.pinv_wexog = vt.T @ (inverse[:, None] * u.T)
        model.normalized_cov_params = model.pinv_wexog @ model.pinv_wexog.T
        model.wexog_singular_values = s
        model.rank = int(np.linalg.matrix_rank(np.diag(s)))
        return model.fit(**fit_kwargs)


def fit_fe(panel: pd.DataFrame, regressors: List[str]):
    """OLS with sector and month fixed effects, two-way clustered by commodity and month.

    Returns the fitted result and whether the two-way covariance of ``regressors`` was
    positive semi-definite; if it was not, the result uses month clustering instead.
    """
    months = pd.get_dummies(panel["month"], prefix="m", dtype=float)
    sectors = pd.get_dummies(panel["sector"], prefix="s", drop_first=True, dtype=float)
    design = pd.concat([panel[regressors], months, sectors], axis=1)
    groups = np.column_stack([pd.factorize(panel["commodity"])[0],
                              pd.factorize(panel["month"])[0]])
    result = _ols(panel["r"], design, cov_type="cluster", cov_kwds={"groups": groups})
    cov = result.cov_params().loc[regressors, regressors]
    psd = bool(np.all(np.linalg.eigvalsh(cov.to_numpy()) >= -1e-14))
    if not psd:
        result = _ols(panel["r"], design, cov_type="cluster", cov_kwds={"groups": groups[:, 1]})
    return result, psd


def interaction_panel(data: dict, proxy: str) -> pd.DataFrame:
    """Panel for one proxy: the standardized proxy ``x`` and its interactions with both signals."""
    panel = build_panel(data, {"x": data["proxies"][proxy]}, zscore=("x",))
    for signal in ("sa", "sw"):
        panel[f"{signal}_x"] = panel[signal] * panel["x"]
    return panel


def interaction_test(data: dict, proxy: str) -> Dict[str, float]:
    """Interaction coefficients of one proxy with each momentum component, and their contrast.

    ``g_sa`` and ``g_sw`` come from separate regressions of the next-month return on one
    momentum component, its interaction with the proxy and the proxy; the contrast
    ``g_sa - g_sw`` from the regression with both components and both interactions.
    """
    panel = interaction_panel(data, proxy)
    out = {"n": len(panel),
           "first": panel["month"].min(), "last": panel["month"].max()}
    for tag, regressors in (("sa", ["sa", "sa_x", "x"]), ("sw", ["sw", "sw_x", "x"])):
        result, psd = fit_fe(panel, regressors)
        out[f"g_{tag}"] = float(result.params[f"{tag}_x"])
        out[f"t_{tag}"] = float(result.tvalues[f"{tag}_x"])
        out[f"p_{tag}"] = float(result.pvalues[f"{tag}_x"])
    names = ["sa", "sw", "sa_x", "sw_x", "x"]
    result, psd = fit_fe(panel, names)
    diff = np.array([0.0, 0.0, 1.0, -1.0, 0.0])
    cov = result.cov_params().loc[names, names].to_numpy()
    estimate = float(diff @ result.params[names].to_numpy())
    se = float(np.sqrt(diff @ cov @ diff))
    out.update({"diff": estimate, "t_diff": estimate / se})
    return out
