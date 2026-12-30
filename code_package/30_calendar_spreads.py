"""Calendar-spread returns and the linear-weight decomposition.

The spread return of commodity ``i`` is the return on a long second-nearby position financed
by a short first-nearby position,

    s_{i,t} = r^{(2)}_{i,t} - r^{(1)}_{i,t},

from ``/returns/second_monthly`` and ``/returns/monthly``. For each main-sample
characteristic, the linear-weight portfolios (``lib.portfolios.linear_weights``, the
weights of ``03_build_portfolios.py``) are applied to spread returns, and the variance of
the unadjusted spread return is split as in ``23_linear_decomposition.py``,

    theta_SW = [Var(s_SW) + Cov(s_SW, s_SA)] / Var(s_U).

The comparison with nearby returns uses the commodity-months that carry both returns: the
nearby portfolios are recomputed with the same weights on first-nearby returns restricted to
those commodity-months, so that the two shares describe the same positions.

Mean spread returns by construction are reported with Newey-West t-statistics.

Check: without the restriction, the nearby portfolios reproduce ``/hml_linear``.

Writes ``Table_calendar_spreads`` to ``Latex/TablesNew/``. Nothing here is stochastic.

Run from anywhere::

    python code_package/30_calendar_spreads.py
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

from lib import decomposition as dec, portfolios as pf, tables as tb  # noqa: E402
from lib.inference import newey_west_lags  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402

PANEL = "commodity_panel.h5"
CONSTRUCTIONS = ("unadjusted", "sector_wide", "sector_adjusted")
#: The characteristics built from the futures curve, and their names in the table.
CURVE = {"basis": "Basis", "basis_mom": "Basis-momentum", "rel_basis": "Relative basis"}
MONTHS = 12
PCT = 100
LEVEL = 0.05
#: Tolerance of the check against the stored linear-weight returns.
TOLERANCE = 1e-10


def load() -> dict:
    with pd.HDFStore(project_root() / "Data" / PANEL, "r") as store:
        sample = store.select("/meta/sample").set_index("sample").loc["main"]
        members = store.select("/meta/membership").astype(bool)
        window = slice(pd.Timestamp(sample["start"]), pd.Timestamp(sample["end"]))
        first = store.select("/returns/monthly")
        second = store.select("/returns/second_monthly")
        names = sorted(members.index[members["main"]])
        signals = {n: store.select(f"/characteristics/{n}") for n in names}
        stored = {c: store.select(f"/hml_linear/{c}") for c in CONSTRUCTIONS}
    second = second.reindex(index=first.index, columns=first.columns)
    spread = second - first
    return {"first": first, "spread": spread, "matched": first.where(spread.notna()),
            "names": names, "signals": signals, "stored": stored, "window": window,
            "sectors": dec.load_sectors(), "signs": pf.load_signs()}


def theta(frame: pd.DataFrame) -> float:
    """Sector-wide share of the variance of the unadjusted return."""
    frame = frame.dropna()
    cov = np.cov(frame["sector_wide"], frame["sector_adjusted"], ddof=1)[0, 1]
    return float((frame["sector_wide"].var(ddof=1) + cov) / frame["unadjusted"].var(ddof=1))


def mean_test(series: pd.Series) -> Dict[str, float]:
    """Annualized mean in percent and its Newey-West t-statistic."""
    y = series.dropna()
    fit = sm.OLS(y.to_numpy(), np.ones(len(y))).fit(
        cov_type="HAC", cov_kwds={"maxlags": newey_west_lags(len(y))})
    return {"mean": float(y.mean() * MONTHS * PCT), "t": float(fit.tvalues[0])}


def decompose(data: dict) -> tuple:
    """Per characteristic: shares for matched nearby and spread returns, and spread means."""
    rows, gap = {}, 0.0
    for name in data["names"]:
        weights = pf.linear_weights(data["signals"][name], data["sectors"],
                                    sign=data["signs"][name])
        nearby, matched, spread = {}, {}, {}
        for c, w in weights.items():
            full = pf.linear_returns(data["first"], w).loc[data["window"]]
            stored = data["stored"][c][name].loc[data["window"]]
            gap = max(gap, float((full - stored).abs().max()))
            matched[c] = pf.linear_returns(data["matched"], w).loc[data["window"]]
            spread[c] = pf.linear_returns(data["spread"], w).loc[data["window"]]
            nearby[c] = full
        row = {"theta_nearby": theta(pd.DataFrame(nearby)),
               "theta_matched": theta(pd.DataFrame(matched)),
               "theta_spread": theta(pd.DataFrame(spread)),
               "months_spread": int(pd.DataFrame(spread).dropna().shape[0])}
        for c in CONSTRUCTIONS:
            test = mean_test(spread[c])
            row[f"mean_{c}"], row[f"t_{c}"] = test["mean"], test["t"]
        rows[name] = row
    return pd.DataFrame(rows).T, gap


def write_table(d: pd.DataFrame, coverage: pd.Series) -> Path:
    n = len(d)
    z = stats.norm.ppf(1 - LEVEL / 2)
    higher = int((d["theta_spread"] > d["theta_matched"]).sum())
    caption = (
        "Linear-weight portfolios of Table~3 of the main text applied to calendar-spread "
        "returns, $s_{i,t} = r^{(2)}_{i,t} - r^{(1)}_{i,t}$, the return on a long "
        "second-nearby position financed by a short first-nearby position. $\\theta^{SW} = "
        "[\\mathrm{Var}(s^{SW}) + \\mathrm{Cov}(s^{SW}, s^{SA})]/\\mathrm{Var}(s^{U})$ is the "
        "sector-wide share of the variance of the unadjusted spread return, and the nearby "
        "shares are recomputed with the same weights on first-nearby returns of the "
        "commodity-months that carry both returns. Panel~A reports medians across the "
        f"{n} main-sample characteristics; Panel~B the three characteristics built from the "
        "futures curve. Means are annualized, in percent, with Newey--West $t$-statistics "
        f"in parentheses. Commodities with spread returns per month: {int(coverage.min())} "
        f"to {int(coverage.max())}. Sample: March 1987 to June 2024."
    )
    table = tb.Table("lcccc", caption=caption, label="tab:calendar_spreads",
                     title="Calendar-spread returns.")
    table.panel("Panel A: All characteristics")
    table.header(["", "Nearby", "Spread", "", ""])
    table.rule()
    table.row("$\\theta^{SW}$, median", [d["theta_matched"].median(),
                                          d["theta_spread"].median(), "", ""])
    table.row("$\\theta^{SW}$ higher for spread returns", ["", tb.count(higher, n), "", ""])
    table.rule()
    table.header(["", "Unadjusted", "Sector-wide", "Sector-adjusted", ""])
    table.rule()
    table.row("Mean spread return (\\% p.a.), median",
              [*(d[f"mean_{c}"].median() for c in CONSTRUCTIONS), ""])
    table.row("Mean significant at 5\\%", [
        *(tb.count(int((d[f"t_{c}"].abs() > z).sum()), n) for c in CONSTRUCTIONS), ""])
    table.rule()
    table.panel("Panel B: Curve characteristics")
    table.header(["", "$\\theta^{SW}$ nearby", "$\\theta^{SW}$ spread",
                  "Mean, sector-wide", "Mean, sector-adjusted"])
    table.rule()
    for name, name_label in CURVE.items():
        r = d.loc[name]
        table.row(name_label, [r["theta_matched"], r["theta_spread"],
                                r["mean_sector_wide"], r["mean_sector_adjusted"]])
        table.row("", ["", "", f"({r['t_sector_wide']:.2f})",
                       f"({r['t_sector_adjusted']:.2f})"])
    path = tb.tables_dir() / "Table_calendar_spreads.tex"
    path.write_text(tb.resized(table.render(script=Path(__file__).name)))
    return path


def main() -> int:
    data = load()
    coverage = data["spread"].loc[data["window"]].notna().sum(axis=1)
    d, gap = decompose(data)
    print(f"check: largest |nearby - stored /hml_linear| {gap:.1e} "
          f"({'passed' if gap < TOLERANCE else 'FAILED'})")
    if gap >= TOLERANCE:
        raise RuntimeError("linear-weight nearby returns do not reproduce /hml_linear")

    higher = int((d["theta_spread"] > d["theta_matched"]).sum())
    print(f"\nmedian theta_SW: nearby (all commodity-months) {d['theta_nearby'].median():.3f}; "
          f"nearby (matched) {d['theta_matched'].median():.3f}; spread "
          f"{d['theta_spread'].median():.3f}")
    print(f"theta_SW higher for spread returns: {higher} of {len(d)}")
    for c in CONSTRUCTIONS:
        sig = int((d[f"t_{c}"].abs() > stats.norm.ppf(1 - LEVEL / 2)).sum())
        print(f"  spread mean, {c:15s}: median {d[f'mean_{c}'].median():6.2f}% a year, "
              f"significant at 5% for {sig} of {len(d)}")
    print("\ncurve characteristics:")
    for name in CURVE:
        r = d.loc[name]
        print(f"  {name:10s} theta nearby {r['theta_matched']:.3f}  spread {r['theta_spread']:.3f}"
              f"   mean SW {r['mean_sector_wide']:6.2f} (t {r['t_sector_wide']:5.2f})  "
              f"SA {r['mean_sector_adjusted']:6.2f} (t {r['t_sector_adjusted']:5.2f})")
    path = write_table(d, coverage)
    print(f"\nwrote {path.relative_to(project_root())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
