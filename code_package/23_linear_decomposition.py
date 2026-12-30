"""Risk premiums of the three constructions and the linear-weight decomposition.

The tercile portfolios of the three constructions hold different commodities, so the
unadjusted high-minus-low return is not a combination of its sector-wide and sector-adjusted
counterparts, and the spanning regressions of ``04_spanning.py`` compare three related
strategies rather than split one return. This script uses the linear-weight portfolios built
by ``03_build_portfolios.py`` (``lib.portfolios.linear_weights``), in which each commodity is
held in proportion to its rank-standardized signal and

    r_U = r_SW + r_SA

holds month by month. The variance of the unadjusted return then splits exactly,

    Var(r_U) = Var(r_SW) + Var(r_SA) + 2 Cov(r_SW, r_SA),

and the share attributed to the sector-wide component is

    theta_SW = [Var(r_SW) + Cov(r_SW, r_SA)] / Var(r_U),   theta_SA = 1 - theta_SW,

each component taking its own variance and half the covariance. A share can fall outside
[0, 1] when the covariance is negative and large.

Computed for each of the main-sample characteristics, over the main sample: the annualized
mean, Newey-West t-statistic and Sharpe ratio of each tercile high-minus-low portfolio and of
each linear-weight portfolio; the two shares; the correlation between the two components; and
the univariate R-squared of the unadjusted return on each component, under linear weights and,
for comparison, under the tercile construction. The number of characteristics with
``theta_SW > theta_SA`` is tested against one half with an exact two-sided binomial test.

Writes ``Table_premiums_decomposition`` (summary) and ``Table_linear_decomposition_detail``
(one row per characteristic) to ``Latex/TablesNew/``.

Run from anywhere::

    python code_package/23_linear_decomposition.py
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

from lib import tables as tb  # noqa: E402
from lib.inference import newey_west_lags  # noqa: E402
from lib.labels import CHARACTERISTIC_LABELS  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402

PANEL = "commodity_panel.h5"
CONSTRUCTIONS = ("unadjusted", "sector_wide", "sector_adjusted")
TITLES = {"unadjusted": "Unadjusted", "sector_wide": "Sector-wide",
          "sector_adjusted": "Sector-adjusted"}
MONTHS = 12
PCT = 100
LEVEL = 0.05


def load() -> tuple:
    """Linear-weight and tercile HML returns of the main-sample characteristics."""
    with pd.HDFStore(project_root() / "Data" / PANEL, "r") as store:
        sample = store.select("/meta/sample").set_index("sample").loc["main"]
        members = store.select("/meta/membership").astype(bool)
        window = slice(pd.Timestamp(sample["start"]), pd.Timestamp(sample["end"]))
        linear = {c: store.select(f"/hml_linear/{c}").loc[window] for c in CONSTRUCTIONS}
        tercile = {c: store.select(f"/hml/{c}").loc[window] for c in CONSTRUCTIONS}
    names = [n for n in members.index[members["main"]] if n in linear["unadjusted"].columns]
    return linear, tercile, sorted(names), window


def mean_test(series: pd.Series) -> Dict[str, float]:
    """Annualized mean in percent, its Newey-West t-statistic, and the Sharpe ratio."""
    y = series.dropna()
    fit = sm.OLS(y.to_numpy(), np.ones(len(y))).fit(
        cov_type="HAC", cov_kwds={"maxlags": newey_west_lags(len(y))})
    return {"mean": float(y.mean() * MONTHS * PCT), "t": float(fit.tvalues[0]),
            "sharpe": float(y.mean() / y.std(ddof=1) * np.sqrt(MONTHS))}


def decompose(linear: dict, tercile: dict, names) -> pd.DataFrame:
    """One row per characteristic: shares, correlations, R-squared and premiums."""
    rows = {}
    for name in names:
        frame = pd.DataFrame({c: linear[c][name] for c in CONSTRUCTIONS}).dropna()
        u, sw, sa = (frame[c] for c in CONSTRUCTIONS)
        cov = np.cov(sw, sa, ddof=1)[0, 1]
        theta_sw = (sw.var(ddof=1) + cov) / u.var(ddof=1)
        terc = pd.DataFrame({c: tercile[c][name] for c in CONSTRUCTIONS}).dropna()
        row = {
            "months": len(frame),
            "theta_sw": theta_sw,
            "theta_sa": 1 - theta_sw,
            "corr": sw.corr(sa),
            "r2_sw": u.corr(sw) ** 2,
            "r2_sa": u.corr(sa) ** 2,
            "r2_sw_tercile": terc["unadjusted"].corr(terc["sector_wide"]) ** 2,
            "r2_sa_tercile": terc["unadjusted"].corr(terc["sector_adjusted"]) ** 2,
        }
        for c in CONSTRUCTIONS:
            test = mean_test(frame[c])
            row.update({f"{k}_{c}": v for k, v in test.items()})
            test = mean_test(terc[c])
            row.update({f"tercile_{k}_{c}": v for k, v in test.items()})
        rows[name] = row
    return pd.DataFrame(rows).T.astype(float)


def premium_rows(table: tb.Table, d: pd.DataFrame, prefix: str) -> None:
    """Median mean return, median Sharpe ratio and count of significant means."""
    n = len(d)
    table.row("Mean return (\\% p.a.), median",
              [d[f"{prefix}mean_{c}"].median() for c in CONSTRUCTIONS])
    table.row("Sharpe ratio, median", [d[f"{prefix}sharpe_{c}"].median() for c in CONSTRUCTIONS])
    table.row("Mean significant at 5\\%", [
        tb.count(int((d[f"{prefix}t_{c}"].abs() > stats.norm.ppf(1 - LEVEL / 2)).sum()), n)
        for c in CONSTRUCTIONS])


def summary_table(d: pd.DataFrame, window: slice) -> tb.Table:
    n = len(d)
    larger = int((d["theta_sw"] > d["theta_sa"]).sum())
    caption = (
        "Panel~A reports, for the tercile high-minus-low portfolios of each construction, the "
        f"median across the {n} main-sample characteristics of the annualized mean return and "
        "Sharpe ratio, and the number of characteristics whose mean is significant at the 5\\% "
        "level with Newey--West standard errors. Panel~B reports the same statistics for "
        "characteristic-managed portfolios in which every commodity is held in proportion to "
        "its rank-standardized signal, $w_{i,t} = \\tilde z_{i,t}/c_t$, with "
        "$\\tilde z_{i,t} = \\tilde S_{i,t} + \\tilde\\upsilon_{i,t}$ split into its sector mean "
        "and the deviation from it, and one scaling constant $c_t = \\tfrac{1}{2}\\sum_i "
        "|\\tilde z_{i,t}|$ for the three constructions. Under these linear weights the "
        "unadjusted return is the sum of the sector-wide and sector-adjusted returns, "
        "$r^{U}_{t+1} = r^{SW}_{t+1} + r^{SA}_{t+1}$, so that for each characteristic the "
        "mean returns of the two components add up to that of the unadjusted portfolio; the "
        "medians across characteristics need not. The tercile portfolios hold different "
        "commodities in the three constructions, each one dollar long and one dollar short, so "
        "their mean returns do not add up. Because the linear-weight components share the "
        "scaling of the unadjusted portfolio, the component mean returns are scaled differently "
        "in the two panels; their Sharpe ratios do not depend on the scale. Panel~C splits the "
        "variance of the unadjusted linear-weight return, "
        "$\\theta^{SW} = [\\mathrm{Var}(r^{SW}) + \\mathrm{Cov}(r^{SW}, r^{SA})]/"
        "\\mathrm{Var}(r^{U})$ and $\\theta^{SA} = 1 - \\theta^{SW}$, and reports the median "
        "correlation between the two components and the median univariate $R^2$ of the "
        "unadjusted return on each component, under linear weights and under the tercile "
        f"construction. Sample: {window.start:%B %Y} to {window.stop:%B %Y}, "
        f"{int(d['months'].max())} months."
    )
    table = tb.Table("lccc", caption=caption, label="tab:premiums_decomposition",
                     title="Risk premiums and the decomposition of the unadjusted return.")
    table.header(["", "Unadjusted", "Sector-wide", "Sector-adjusted"])
    table.rule()
    table.panel("Panel A: Tercile portfolios")
    premium_rows(table, d, "tercile_")
    table.rule()
    table.panel("Panel B: Linear-weight portfolios")
    premium_rows(table, d, "")
    table.rule()
    table.panel("Panel C: Decomposition of the unadjusted return")
    table.row("Variance share $\\theta$, median",
              ["", d["theta_sw"].median(), d["theta_sa"].median()])
    table.row("Larger variance share", ["", tb.count(larger, n), tb.count(n - larger, n)])
    table.row("Correlation of the components, median",
              ["", f"\\multicolumn{{2}}{{c}}{{{tb.num(d['corr'].median())}}}"])
    table.row("Univariate $R^2$, linear weights, median",
              ["", d["r2_sw"].median(), d["r2_sa"].median()])
    table.row("Univariate $R^2$, terciles, median",
              ["", d["r2_sw_tercile"].median(), d["r2_sa_tercile"].median()])
    return table


def detail_table(d: pd.DataFrame, window: slice) -> tb.Table:
    caption = (
        "For each main-sample characteristic, the linear-weight decomposition of "
        "Table~3 of the main text: the sector-wide share $\\theta^{SW}$ of the "
        "variance of the unadjusted return, the correlation between the sector-wide and "
        "sector-adjusted returns, the univariate $R^2$ of the unadjusted return on each "
        "component under linear weights and under the tercile construction, and the "
        "annualized mean return of each linear-weight portfolio in percent. "
        f"Sample: {window.start:%B %Y} to {window.stop:%B %Y}, "
        f"{int(d['months'].max())} months."
    )
    table = tb.Table("lccccccccc", caption=caption, label="tab:linear_decomposition_detail",
                     title="Linear-weight decomposition by characteristic.", size="scriptsize",
                     placement="p")
    table.group([("", 3), ("$R^2$, linear", 2), ("$R^2$, terciles", 2),
                 ("Mean return (\\% p.a.)", 3)])
    table.header(["", "$\\theta^{SW}$", "Corr.", "SW", "SA", "SW", "SA", "U", "SW", "SA"])
    table.rule()
    for name, row in d.sort_index(key=lambda s: s.map(CHARACTERISTIC_LABELS)).iterrows():
        label = CHARACTERISTIC_LABELS[name].replace("_", "\\_")
        table.row(label, [row["theta_sw"], row["corr"], row["r2_sw"], row["r2_sa"],
                          row["r2_sw_tercile"], row["r2_sa_tercile"],
                          row["mean_unadjusted"], row["mean_sector_wide"],
                          row["mean_sector_adjusted"]])
    return table


def main() -> int:
    linear, tercile, names, window = load()
    d = decompose(linear, tercile, names)
    n = len(d)
    larger = int((d["theta_sw"] > d["theta_sa"]).sum())
    p_binomial = stats.binomtest(larger, n, 0.5, alternative="two-sided").pvalue
    gap = max((linear["unadjusted"][names] - linear["sector_wide"][names]
               - linear["sector_adjusted"][names]).abs().max())

    print(f"main sample: {n} characteristics, {window.start:%Y-%m} to {window.stop:%Y-%m}")
    print(f"additivity: largest |r_U - r_SW - r_SA| {gap:.1e}\n")

    print("VARIANCE DECOMPOSITION OF THE UNADJUSTED RETURN")
    print(d[["theta_sw", "theta_sa", "corr"]].median().rename("median").round(3).to_string())
    print(f"  theta_SW > theta_SA: {larger} of {n} ({larger / n:.0%}), exact two-sided "
          f"binomial p = {p_binomial:.4f}")

    print("\nUNIVARIATE R-SQUARED OF THE UNADJUSTED RETURN, median")
    print(f"  {'':12s} {'on SW':>8s} {'on SA':>8s} {'SW > SA':>9s}")
    for tag, a, b in (("linear", "r2_sw", "r2_sa"),
                      ("terciles", "r2_sw_tercile", "r2_sa_tercile")):
        print(f"  {tag:12s} {d[a].median():8.3f} {d[b].median():8.3f} "
              f"{int((d[a] > d[b]).sum()):5d} of {n}")

    for title, prefix in (("TERCILE PORTFOLIOS", "tercile_"), ("LINEAR-WEIGHT PORTFOLIOS", "")):
        print(f"\n{title}, across characteristics")
        print(f"  {'':16s} {'median mean':>12s} {'median SR':>10s} {'|t| > 1.96':>11s}")
        for c in CONSTRUCTIONS:
            print(f"  {TITLES[c]:16s} {d[f'{prefix}mean_{c}'].median():12.2f} "
                  f"{d[f'{prefix}sharpe_{c}'].median():10.2f} "
                  f"{int((d[f'{prefix}t_{c}'].abs() > 1.96).sum()):6d} of {n}")

    print("\nPER CHARACTERISTIC")
    show = d[["theta_sw", "corr", "r2_sw", "r2_sa", "r2_sw_tercile", "r2_sa_tercile",
              "mean_unadjusted", "mean_sector_wide", "mean_sector_adjusted"]]
    print(show.rename(index=CHARACTERISTIC_LABELS).sort_index().round(3).to_string())

    out = tb.tables_dir()
    script = Path(__file__).name
    for filename, table in (("Table_premiums_decomposition.tex", summary_table(d, window)),
                            ("Table_linear_decomposition_detail.tex", detail_table(d, window))):
        path = out / filename
        path.write_text(table.render(script))
        print(f"\nwrote {path.relative_to(project_root())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
