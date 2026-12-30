"""Reverse spanning: the decomposed HML returns regressed on the unadjusted HML return.

``04_spanning.py`` regresses the unadjusted high-minus-low return on its sector-wide and
sector-adjusted components. This script runs the regressions in the reverse direction. For
each characteristic in the main sample, read from ``Data/commodity_panel.h5`` (``/hml/*`` and
``/meta/membership``), the sector-wide and the sector-adjusted HML returns are each regressed
on the unadjusted HML return of the same characteristic,

    r_{c,t} = alpha_c + beta_c r_{U,t} + e_{c,t},    c in {sector-wide, sector-adjusted},

and three quantities are reported:

* the intercepts, annualized in percent, with Newey-West t-statistics at the bandwidth
  ``floor(4 (T/100)^(2/9))``;
* the Gibbons-Ross-Shanken test that both intercepts are zero, with the two components as
  test assets and the unadjusted return as the single factor (N = 2, K = 1);
* annualized Sharpe ratios: of the unadjusted strategy, and of the in-sample tangency
  portfolios of the two components and of all three strategies,
  ``sqrt(12 mu' Sigma^{-1} mu)`` with the sample mean and covariance of monthly returns.

Two tables are written to ``Latex/TablesNew/``: ``Table_reverse_spanning.tex`` summarizes
across characteristics and ``Table_reverse_spanning_detail.tex`` reports each
characteristic.

Orientation
-----------
A sign flip negates all three constructions of a characteristic together. The absolute
intercepts, their absolute t-statistics, R-squared, the GRS statistic and the tangency
Sharpe ratios are unchanged by it; the signed intercepts and the signed Sharpe ratio of the
unadjusted strategy are not. The comparison of the tangency Sharpe ratio with the unadjusted
strategy is therefore made against the absolute value of the latter, so that it does not
depend on the sign convention. The tangency portfolio of all three strategies contains the
unadjusted strategy, so its Sharpe ratio is at least the absolute unadjusted one by
construction.

What is estimated and what is assumed
-------------------------------------
Intercepts and slopes are OLS; their standard errors are HAC. The GRS statistic assumes
jointly normal, homoskedastic and serially uncorrelated residuals and uses the
maximum-likelihood residual covariance (see ``lib/inference.py`` and the docstring of
``08_benchmark_alphas.py``). The tangency Sharpe ratios are in-sample and carry no test of
their difference from the unadjusted Sharpe ratio.

Each characteristic is estimated on the months in which all three of its HML returns are
observed, so T can differ across characteristics; the caption states the range.

Run from anywhere::

    python code_package/14_reverse_spanning.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import tables as tb  # noqa: E402
from lib.inference import grs, newey_west_lags, verify_grs  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402

PANEL = "commodity_panel.h5"
SAMPLE = ("1987-03-31", "2024-06-30")
CONSTRUCTIONS = ("unadjusted", "sector_wide", "sector_adjusted")
MONTHS = 12
MIN_OBS = 60
CRITICAL = {"5%": (1.96, 0.05), "10%": (1.645, 0.10)}


# --------------------------------------------------------------------------------------
# Estimation
# --------------------------------------------------------------------------------------


def tangency_sharpe(returns: pd.DataFrame) -> float:
    """Annualized in-sample Sharpe ratio of the tangency portfolio of monthly returns."""
    mean = returns.mean().to_numpy()
    cov = returns.cov().to_numpy()
    return float(np.sqrt(MONTHS * mean @ np.linalg.solve(cov, mean)))


def sharpe(returns: pd.Series) -> float:
    """Annualized Sharpe ratio of one monthly return series, signed."""
    return float(returns.mean() / returns.std() * np.sqrt(MONTHS))


def reverse_spanning(frame: pd.DataFrame) -> Dict[str, float]:
    """All statistics for one characteristic.

    ``frame`` holds the columns ``U``, ``SW`` and ``SA`` over the months in which all three
    are observed.
    """
    n_obs = len(frame)
    lags = newey_west_lags(n_obs)
    exog = sm.add_constant(frame[["U"]])
    out: Dict[str, float] = {"T": n_obs, "lags": lags}
    for component in ("SW", "SA"):
        fit = sm.OLS(frame[component], exog).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        out[f"alpha_{component}"] = fit.params["const"] * MONTHS * 100.0
        out[f"t_{component}"] = fit.tvalues["const"]
        out[f"r2_{component}"] = fit.rsquared
    out["grs"], out["grs_p"] = grs(frame[["SW", "SA"]].to_numpy(), frame[["U"]].to_numpy())[:2]
    out["sr_U"] = sharpe(frame["U"])
    out["sr_pair"] = tangency_sharpe(frame[["SW", "SA"]])
    out["sr_all"] = tangency_sharpe(frame[["U", "SW", "SA"]])
    return out


def load() -> tuple[Dict[str, pd.DataFrame], List[str]]:
    """Main-sample HML returns for the three constructions, over ``SAMPLE``.

    Characteristics are ordered by their ``paper_name`` in
    ``config/characteristic_signs.yaml``.
    """
    path = project_root() / "Data" / PANEL
    with pd.HDFStore(path, "r") as store:
        members = store.select("/meta/membership").astype(bool)
        hml = {c: store.select(f"/hml/{c}").loc[SAMPLE[0]:SAMPLE[1]] for c in CONSTRUCTIONS}
    config = Path(__file__).resolve().parent / "config" / "characteristic_signs.yaml"
    with open(config) as handle:
        paper_name = {k: v["paper_name"] for k, v in yaml.safe_load(handle).items()}
    names = [n for n in members.index[members["main"]] if n in hml["unadjusted"].columns]
    names.sort(key=lambda n: paper_name.get(n, n).lower())
    return hml, names


# --------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------


def sample_note(d: pd.DataFrame) -> str:
    """The estimation window, with any characteristic observed on fewer months."""
    full = int(d["T"].max())
    short = d[d["T"] < full]
    note = f"Sample: March 1987 to June 2024 ($T={full}$"
    if len(short):
        items = ", ".join(f"{int(t)} for {tex(n)}" for n, t in short["T"].items())
        note += f"; {items}"
    return note + f"); {len(d)} characteristics."


def tex(name: str) -> str:
    return name.replace("_", r"\_")


def summary_table(d: pd.DataFrame) -> tb.Table:
    n = len(d)
    frac = lambda k: f"{int(k)}/{n}"  # noqa: E731
    lags = sorted(d["lags"].unique())
    caption = (
        "Panel~A reports summary statistics from spanning regressions of each sector-wide "
        "and sector-adjusted HML return on the unadjusted HML return of the same "
        "characteristic---the direction opposite to Figure~1 of the main text. "
        "Alphas are annualized, in percent, with Newey--West $t$-statistics "
        f"($\\lfloor 4(T/100)^{{2/9}}\\rfloor = {', '.join(str(int(x)) for x in lags)}$ lags); "
        "the joint column reports \\citet{gibbons1989test} tests of both intercepts per "
        "characteristic. Panel~B compares the absolute annualized Sharpe ratio of each "
        "unadjusted strategy with the in-sample tangency portfolio of its two decomposed "
        "components, and of all three strategies. " + sample_note(d)
    )
    t = tb.Table("lccc", caption=caption, label="tab:reversed_spanning",
                 title="Reverse spanning regressions.")
    t.panel("Panel A: Spanning regressions of decomposed returns on the own unadjusted return")
    t.header(["", "Sector-wide", "Sector-adjusted", "Joint (GRS)"])
    t.rule()
    t.row("Median $\\alpha$ (\\% p.a.)",
          [d.alpha_SW.median(), d.alpha_SA.median(), "---"])
    t.row("Median $|\\alpha|$ (\\% p.a.)",
          [d.alpha_SW.abs().median(), d.alpha_SA.abs().median(), "---"])
    for level, (crit, p_cut) in CRITICAL.items():
        t.row(f"\\# significant at {level.replace('%', chr(92) + '%')}", [
            frac((d.t_SW.abs() > crit).sum()),
            frac((d.t_SA.abs() > crit).sum()),
            frac((d.grs_p < p_cut).sum()),
        ])
    t.row("Median $R^2$", [d.r2_SW.median(), d.r2_SA.median(), "---"])
    t.rule()
    t.panel("Panel B: Attainable Sharpe ratios (annualized)")
    t.raw_row(["", "Median", r"\multicolumn{2}{c}{\# exceeding $|$SR(unadjusted)$|$}"])
    t.rule()
    absolute = d.sr_U.abs()
    t.raw_row(["$|$SR(unadjusted)$|$", tb.num(absolute.median()),
               r"\multicolumn{2}{c}{---}"])
    for label, col in [("SR(sector-wide, sector-adjusted)", "sr_pair"),
                       ("SR(all three)", "sr_all")]:
        t.raw_row([label, tb.num(d[col].median()),
                   f"\\multicolumn{{2}}{{c}}{{{frac((d[col] > absolute).sum())}}}"])
    return t


def detail_table(d: pd.DataFrame) -> tb.Table:
    caption = (
        "For each characteristic, the table reports the annualized intercept (\\% p.a.) and "
        "Newey--West $t$-statistic from regressing the sector-wide (SW) and sector-adjusted "
        "(SA) HML return on the unadjusted HML return, the $p$-value of the "
        "\\citet{gibbons1989test} joint test of both intercepts, the annualized Sharpe ratio "
        "of the unadjusted strategy, and the in-sample tangency Sharpe ratios of the "
        "decomposed pair and of all three strategies. " + sample_note(d)
    )
    t = tb.Table("lrrrrrrrr", caption=caption, label="tab:reversed_spanning_detail",
                 title="Reverse spanning tests: characteristic-level results.",
                 placement="t!", arraystretch=0.92, size="scriptsize")
    t.group([("", 1), ("SW on Unadj.", 2), ("SA on Unadj.", 2), ("", 1), ("", 1),
             ("", 1), ("", 1)])
    t.header(["Characteristic", "$\\alpha$", "$t(\\alpha)$", "$\\alpha$", "$t(\\alpha)$",
              "GRS $p$", "SR$_{U}$", "SR$_{SW,SA}$", "SR$_{all}$"])
    t.rule()
    for name, r in d.iterrows():
        t.row(tex(name), [r.alpha_SW, r.t_SW, r.alpha_SA, r.t_SA, r.grs_p,
                          r.sr_U, r.sr_pair, r.sr_all])
    return t


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------


def main() -> int:
    hml, names = load()
    print(f"main sample: {len(names)} characteristics, {SAMPLE[0][:7]} to {SAMPLE[1][:7]}")

    rows = {}
    for n in names:
        frame = pd.concat([hml["unadjusted"][n].rename("U"),
                           hml["sector_wide"][n].rename("SW"),
                           hml["sector_adjusted"][n].rename("SA")], axis=1).dropna()
        if len(frame) < MIN_OBS:
            continue
        if n == names[0]:
            verify_grs(frame[["SW", "SA"]], frame[["U"]])
        rows[n] = reverse_spanning(frame)
    d = pd.DataFrame(rows).T

    print(f"\nT from {int(d['T'].min())} to {int(d['T'].max())} months, "
          f"Newey-West lags {sorted(int(x) for x in d['lags'].unique())}")
    print("\nsummary across characteristics")
    print(f"  median |alpha|, sector-wide / sector-adjusted : "
          f"{d.alpha_SW.abs().median():.2f} / {d.alpha_SA.abs().median():.2f}")
    print(f"  intercepts significant at 5%, SW / SA          : "
          f"{(d.t_SW.abs() > 1.96).sum()} / {(d.t_SA.abs() > 1.96).sum()} of {len(d)}")
    print(f"  GRS rejects at 5%                              : "
          f"{(d.grs_p < 0.05).sum()} of {len(d)}")
    print(f"  tangency pair beats |SR unadjusted|            : "
          f"{(d.sr_pair > d.sr_U.abs()).sum()} of {len(d)} "
          f"(median {d.sr_pair.median():.2f} against {d.sr_U.abs().median():.2f})")

    out = tb.tables_dir()
    summary_table(d).write(out / "Table_reverse_spanning.tex", script="14_reverse_spanning.py")
    detail_table(d).write(out / "Table_reverse_spanning_detail.tex",
                          script="14_reverse_spanning.py")
    print("\nwritten to Latex/TablesNew: Table_reverse_spanning.tex, "
          "Table_reverse_spanning_detail.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
