"""Tests of the model's assumptions and of its pricing implications.

Within-sector dispersion in recessions
    For each main-sample characteristic, the monthly cross-sectional variance of its
    sector-adjusted component and that variance as a share of the characteristic's total
    cross-sectional variance, both on the characteristic's own scale (``lib.decomposition``
    without the rank transform, since ranks have a fixed dispersion); and the monthly
    cross-sectional variance of the sector-adjusted component of net
    Producer/Merchant/Processor/User positions over open interest, the deviation from the
    sector mean. Each series, in logs, is regressed on a recession indicator
    (``lib.business_cycle``) and a linear trend, with Newey-West standard errors (5 lags).

Returns on hedging positions
    The pooled panel regression

        r_{i,t+1} = a + b_W NP^W_{s(i),t} + b_A NP^A_{i,t} + e_{i,t+1},

    where ``NP^W`` is the sector mean of net Producer/Merchant/Processor/User positions over
    open interest and ``NP^A`` the deviation from it, with returns in percent per month.
    Driscoll-Kraay standard errors (``lib.inference.driscoll_kraay``, 5 lags), robust to
    correlation across commodities; ``b_W - b_A`` is tested with the same covariance matrix.

Positions are net positions over open interest, not contract counts. Writes
``Table_model_assumptions`` to ``Latex/TablesNew/``. Nothing here is stochastic.

Run from anywhere::

    python code_package/27_model_assumptions.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import decomposition as dec, tables as tb  # noqa: E402
from lib.business_cycle import recession_months  # noqa: E402
from lib.inference import driscoll_kraay  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402

PANEL = "commodity_panel.h5"
POSITIONS = "cftc_monthly_positions.csv"
HEDGERS = "ProdMerc_Net_OI"
LAGS = 5
LEVEL = 0.05


def recession_indicator(index: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(index.to_period("M").isin(recession_months()).astype(float), index=index)


def cycle_regression(series: pd.Series) -> Dict[str, float]:
    """Log of a positive series on a recession indicator and a linear trend, Newey-West."""
    y = np.log(series.dropna())
    y = y[np.isfinite(y)]
    frame = pd.DataFrame({"y": y, "recession": recession_indicator(y.index),
                          "trend": np.arange(len(y)) / 120.0})
    fit = sm.OLS(frame["y"], sm.add_constant(frame[["recession", "trend"]])).fit(
        cov_type="HAC", cov_kwds={"maxlags": LAGS})
    return {"b": float(fit.params["recession"]), "t": float(fit.tvalues["recession"]),
            "p": float(fit.pvalues["recession"]), "months": len(frame),
            "recession_months": int(frame["recession"].sum())}


def signal_dispersion(names, window: slice, sectors) -> pd.DataFrame:
    """Recession coefficients for the within-sector dispersion of each characteristic."""
    rows = {}
    with pd.HDFStore(project_root() / "Data" / PANEL, "r") as store:
        for name in names:
            raw = store.select(f"/characteristics/{name}").loc[window]
            base, _, adjusted = dec.decompose(raw, sectors, restandardize=False)
            within = adjusted.var(axis=1, ddof=0)
            share = within / base.var(axis=1, ddof=0)
            level = cycle_regression(within.where(within > 0))
            ratio = cycle_regression(share.where(share > 0))
            rows[name] = {"b": level["b"], "p": level["p"],
                          "b_share": ratio["b"], "p_share": ratio["p"],
                          "months": level["months"], "recession_months": level["recession_months"]}
    return pd.DataFrame(rows).T


def position_components(positions: pd.DataFrame) -> pd.DataFrame:
    """Net PMPU positions over open interest and their sector-wide and sector-adjusted parts."""
    frame = positions[["date", "commodity", "sector", HEDGERS]].dropna().copy()
    frame["NP_W"] = frame.groupby(["date", "sector"])[HEDGERS].transform("mean")
    frame["NP_A"] = frame[HEDGERS] - frame["NP_W"]
    return frame


def predictive(components: pd.DataFrame, returns: pd.DataFrame) -> Dict[str, float]:
    """b_W and b_A of next-month returns on the two components, Driscoll-Kraay errors."""
    nxt = returns.shift(-1).stack(future_stack=True).rename("r").reset_index()
    nxt.columns = ["date", "commodity", "r"]
    panel = components.merge(nxt, on=["date", "commodity"], how="inner").dropna(
        subset=["r", "NP_W", "NP_A"])
    X = np.column_stack([np.ones(len(panel)), panel["NP_W"], panel["NP_A"]])
    y = panel["r"].to_numpy() * 100
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    cov = driscoll_kraay(X, resid, panel["date"].to_numpy(), LAGS)
    se = np.sqrt(np.diag(cov))
    diff = np.array([0.0, 1.0, -1.0])
    d, d_se = float(diff @ coef), float(np.sqrt(diff @ cov @ diff))
    out = {"b_W": coef[1], "t_W": coef[1] / se[1], "b_A": coef[2], "t_A": coef[2] / se[2],
           "diff": d, "t_diff": d / d_se, "n": len(panel), "months": panel["date"].nunique(),
           "commodities": panel["commodity"].nunique(),
           "first": panel["date"].min(), "last": panel["date"].max()}
    for key in ("W", "A", "diff"):
        t = out[f"t_{key}"]
        out[f"p_{key}"] = float(2 * stats.norm.sf(abs(t)))
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v)
            for k, v in out.items()}


def write_table(signals: pd.DataFrame, pmpu: Dict[str, float], pred: Dict[str, float]) -> Path:
    n = len(signals)
    neg = int(((signals["b"] < 0) & (signals["p"] < LEVEL)).sum())
    pos = int(((signals["b"] > 0) & (signals["p"] < LEVEL)).sum())
    neg_s = int(((signals["b_share"] < 0) & (signals["p_share"] < LEVEL)).sum())
    pos_s = int(((signals["b_share"] > 0) & (signals["p_share"] < LEVEL)).sum())
    caption = (
        "Panel~A tests whether the within-sector dispersion of characteristics and of hedging "
        "positions compresses in recessions. For each of the "
        f"{n} main-sample characteristics, the log of the monthly cross-sectional variance "
        "of its sector-adjusted component, computed on the characteristic's own scale, and "
        "the log of its within-sector share of cross-sectional variance are regressed on a "
        "recession indicator (FRED USRECD) and a linear trend; the table reports the median "
        "recession coefficient and the number of characteristics with a coefficient "
        "significantly negative or positive at the 5\\% level (Newey--West, 5 lags). The last "
        "row repeats the regression for the cross-sectional variance of the sector-adjusted "
        "component of net Producer/Merchant/Processor/User positions over open interest "
        f"({pmpu['months']} months, {pmpu['recession_months']} in recession), with its "
        "$t$-statistic in parentheses. Panel~B reports $b_W$ and $b_A$ from "
        "$r_{i,t+1} = a + b_W NP^{W}_{s(i),t} + b_A NP^{A}_{i,t} + e_{i,t+1}$, where $NP^W$ "
        "and $NP^A$ are the sector-wide and sector-adjusted components of net "
        "Producer/Merchant/Processor/User positions over open interest and returns are in "
        "percent per month, with Driscoll--Kraay $t$-statistics (5 lags) in parentheses; "
        f"{pred['n']:,} commodity-months, {pred['commodities']} commodities, "
        f"{pred['first']:%B %Y} to {pred['last']:%B %Y}."
    )
    table = tb.Table("lccc", caption=caption, label="tab:model_assumptions",
                     title="Tests of the model's assumptions and pricing implications.")
    table.panel("Panel A: Within-sector dispersion in recessions")
    table.header(["", "Median coefficient", "Negative, significant", "Positive, significant"])
    table.rule()
    table.row("Characteristics, dispersion", [signals["b"].median(), tb.count(neg, n),
                                              tb.count(pos, n)], dp=3)
    table.row("Characteristics, within-sector share",
              [signals["b_share"].median(), tb.count(neg_s, n), tb.count(pos_s, n)], dp=3)
    table.row("Hedging positions, dispersion",
              [f"{pmpu['b']:.3f} ({pmpu['t']:.2f})", "", ""])
    table.rule()
    table.panel("Panel B: Returns on hedging positions")
    table.header(["", "$b_W$", "$b_A$", "$b_W - b_A$"])
    table.rule()
    table.row("Coefficient", [pred["b_W"], pred["b_A"], pred["diff"]], dp=3)
    table.row("", [f"({pred['t_W']:.2f})", f"({pred['t_A']:.2f})", f"({pred['t_diff']:.2f})"])
    path = tb.tables_dir() / "Table_model_assumptions.tex"
    path.write_text(tb.resized(table.render(script=Path(__file__).name)))
    return path


def main() -> int:
    root = project_root()
    with pd.HDFStore(root / "Data" / PANEL, "r") as store:
        sample = store.select("/meta/sample").set_index("sample").loc["main"]
        members = store.select("/meta/membership").astype(bool)
        returns = store.select("/returns/monthly")
    start, end = pd.Timestamp(sample["start"]), pd.Timestamp(sample["end"])
    window = slice(start - pd.offsets.MonthEnd(1), end - pd.offsets.MonthEnd(1))
    names = sorted(members.index[members["main"]])
    sectors = dec.load_sectors()

    signals = signal_dispersion(names, window, sectors)
    print(f"WITHIN-SECTOR DISPERSION OF CHARACTERISTICS: {len(signals)} characteristics, "
          f"{int(signals['months'].max())} signal months, "
          f"{int(signals['recession_months'].max())} in recession")

    positions = pd.read_csv(root / "Data" / POSITIONS, parse_dates=["date"])
    positions["date"] = positions["date"] + pd.offsets.MonthEnd(0)
    components = position_components(positions)
    dispersion = components.groupby("date")["NP_A"].var(ddof=0)
    pmpu = cycle_regression(dispersion.where(dispersion > 0))
    print(f"\nWITHIN-SECTOR DISPERSION OF NET PMPU POSITIONS: {pmpu['months']} months, "
          f"{pmpu['recession_months']} in recession; recession coefficient {pmpu['b']:.3f} "
          f"(t {pmpu['t']:.2f}, p {pmpu['p']:.3f})")

    pred = predictive(components, returns)
    print(f"\nRETURNS ON HEDGING POSITIONS: {pred['n']:,} commodity-months, "
          f"{pred['commodities']} commodities, {pred['first']:%Y-%m} to {pred['last']:%Y-%m}")
    print(f"  b_W {pred['b_W']:.3f} (t {pred['t_W']:.2f}, p {pred['p_W']:.3f})   "
          f"b_A {pred['b_A']:.3f} (t {pred['t_A']:.2f}, p {pred['p_A']:.3f})   "
          f"b_W - b_A {pred['diff']:.3f} (t {pred['t_diff']:.2f}, p {pred['p_diff']:.3f})")
    print("  returns in percent per month; positions over open interest")

    path = write_table(signals, pmpu, pred)
    print(f"\nwrote {path.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
