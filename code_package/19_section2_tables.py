"""Two tables: sector structure in expected returns, and a weights example.

Writes, from ``Data/commodity_panel.h5`` alone,

``Table_panel_regressions``
    Panel regressions of commodity excess returns on five lagged characteristics (momentum,
    hedging pressure, basis, basis-momentum and value), sector fixed effects, and
    sector-characteristic interactions.

``Table_example_weights``
    A stylized cross-section of 15 commodities in three sectors, showing the weights that an
    equal-weighted sector portfolio, a within-sector momentum sort and the sector-wide
    momentum sort assign to each commodity.

What is estimated
-----------------
Three nested pooled OLS regressions on the same commodity-month observations,

    Model 1   xr_{i,t+1} = a + b'z_{i,t} + e
    Model 2   Model 1 + sector indicators (Energy is the base sector)
    Model 3   Model 2 + interactions of each sector indicator with each characteristic

reported through their R-squared, adjusted R-squared, and a joint test of the regressors
each model adds to the one before it (four sector indicators, then 20 interactions). Panel B
of ``Table_panel_regressions`` splits the Model 3 R-squared into the share reached by Model 1
and the increments of Models 2 and 3.

Inference. The tests allow for arbitrary dependence within commodity: the statistic is a Wald
test with a covariance clustered by commodity (CR1 small-sample factor). Its p-value is taken
from a wild cluster bootstrap (Cameron, Gelbach and Miller, 2008): the null is imposed, the
restricted residuals are multiplied by Rademacher weights drawn once per commodity, and the
p-value is the share of bootstrap statistics at least as large as the observed one.

Printed to the console: the variant of Model 3 in which the sector indicators are replaced by
sector-by-month fixed effects, estimated by the within transformation, with the R-squared the
interactions add and the same bootstrap test of the interactions.

What is assumed
---------------
* Timing. Characteristic values observed at the end of month ``t`` explain the excess return
  of month ``t+1``. The sample is defined by the return month, March 1987 to June 2024, as
  for the portfolio sorts, so the characteristics run from February 1987 to May 2024.
* Standardization. Each characteristic is rank-standardized across the commodities that
  carry it in a month, ``rank/(N+1) - 0.5`` (``lib.decomposition.rank_standardize``), before
  any observation is dropped for a missing return or a missing companion characteristic.
  No sector decomposition enters this regression.
* Orientation. Characteristics enter in their raw orientation, without the signs of
  ``config/characteristic_signs.yaml``. The rank transform is antisymmetric, so a sign flip
  negates the corresponding slopes and leaves every tabulated statistic unchanged.
* Momentum is ``mom_12``, the cumulative return over the twelve months ending at ``t``.
* Sectors are the five of ``config/const.yaml`` (``lib.decomposition.load_sectors``).
* Observations are kept only when the return and all five characteristics are available,
  so the three models share one sample and the tests are nested.

The weights example uses hypothetical momentum values, set out in ``EXAMPLE`` below; only the
sector averages and the weights are computed. The sector-wide weights come from the tercile
sort of ``lib.portfolios`` applied to the sector-average signal of ``lib.decomposition``, and
the within-sector weights from the same sort applied to the energy commodities alone.

The bootstrap draws are generated from ``SEED``, so every run gives the same p-values.

Run from anywhere::

    python code_package/19_section2_tables.py
"""

from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import decomposition as dec, portfolios as pf, tables as tb  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402

PANEL = "commodity_panel.h5"
SAMPLE = ("1987-03-31", "2024-06-30")

#: The five predictors, in the order the caption lists them.
PREDICTORS: Tuple[Tuple[str, str], ...] = (
    ("mom_12", "Momentum"),
    ("hedging_press", "Hedging pressure"),
    ("basis", "Basis"),
    ("basis_mom", "Basis-momentum"),
    ("value", "Value"),
)

#: Base sector; its indicator and interactions are omitted.
BASE_SECTOR = "Energy"

#: Wild cluster bootstrap: number of draws and seed.
BOOT_DRAWS = 9999
SEED = 20260923

#: Stylized momentum signals of the weights example: panel name, displayed name, value.
#: Hypothetical numbers chosen for exposition, not observed values.
EXAMPLE: Tuple[Tuple[str, str, float], ...] = (
    ("WTI Crude Oil", "WTI Crude", 0.45),
    ("Brent Crude Oil", "Brent", 0.40),
    ("Heating Oil", "Heating Oil", 0.30),
    ("Natural Gas", "Natural Gas", 0.25),
    ("Gasoline", "Gasoline", 0.20),
    ("Corn", "Corn", 0.12),
    ("Soybeans", "Soybeans", 0.08),
    ("Wheat (SRW)", "Wheat", 0.02),
    ("Oats", "Oats", -0.02),
    ("Rough Rice", "Rice", 0.00),
    ("Copper", "Copper", -0.05),
    ("Aluminium", "Aluminum", -0.12),
    ("Gold", "Gold", -0.20),
    ("Silver", "Silver", -0.25),
    ("Zinc", "Zinc", -0.28),
)
EXAMPLE_CHARACTERISTIC = "mom_12"
EXAMPLE_SECTOR = "Energy"

_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
          "ten")


def _words(n: int) -> str:
    """A count as a word in running text when it is ten or less."""
    return _WORDS[n] if 0 <= n < len(_WORDS) else str(n)


# ======================================================================================
# Panel regression
# ======================================================================================
def build_panel(store: pd.HDFStore, sectors: Dict[str, str]) -> pd.DataFrame:
    """Long panel of next-month returns and standardized characteristics.

    One row per commodity and return month, kept only when the return and all five
    characteristics are available.
    """
    returns = store.select("/returns/monthly")
    calendar = returns.index
    lo, hi = SAMPLE

    columns = {"xr": returns.loc[lo:hi].stack(future_stack=True)}
    for name, _ in PREDICTORS:
        raw = store.select(f"/characteristics/{name}").reindex(calendar)
        # standardized at t, then moved to the row of the return month t+1
        held = dec.rank_standardize(raw).shift(1).loc[lo:hi]
        columns[name] = held.stack(future_stack=True)

    panel = pd.DataFrame(columns).dropna()
    panel.index = panel.index.set_names(["date", "commodity"])
    panel = panel.reset_index()
    unknown = sorted(set(panel["commodity"]) - set(sectors))
    if unknown:
        raise KeyError(f"no sector recorded for {unknown}")
    panel["sector"] = panel["commodity"].map(sectors)
    return panel


def design(panel: pd.DataFrame) -> Tuple[Dict[str, pd.DataFrame], List[str], List[str]]:
    """Regressor matrices of the three nested models."""
    names = [n for n, _ in PREDICTORS]
    others = sorted(s for s in panel["sector"].unique() if s != BASE_SECTOR)
    dummies = pd.DataFrame(
        {f"D[{s}]": (panel["sector"] == s).astype(float) for s in others}, index=panel.index)
    interactions = pd.DataFrame(
        {f"{n}:D[{s}]": panel[n] * dummies[f"D[{s}]"] for n in names for s in others},
        index=panel.index)
    base = sm.add_constant(panel[names].astype(float))
    models = {
        "pooled": base,
        "sector_fe": pd.concat([base, dummies], axis=1),
        "interactions": pd.concat([base, dummies, interactions], axis=1),
    }
    return models, list(dummies.columns), list(interactions.columns)


def cluster_wald(X: np.ndarray, resid: np.ndarray, groups: np.ndarray,
                 tested: np.ndarray, beta: np.ndarray) -> float:
    """Wald statistic for ``beta[tested] = 0`` with a covariance clustered by ``groups``.

    The sandwich estimator with the CR1 factor ``G/(G-1) (N-1)/(N-K)``.
    """
    n_obs, k = X.shape
    n_groups = int(groups.max()) + 1
    scores = np.zeros((n_groups, k))
    np.add.at(scores, groups, X * resid[:, None])
    bread = np.linalg.inv(X.T @ X)
    factor = n_groups / (n_groups - 1) * (n_obs - 1) / (n_obs - k)
    cov = factor * bread @ (scores.T @ scores) @ bread
    b = beta[tested]
    return float(b @ np.linalg.solve(cov[np.ix_(tested, tested)], b))


def wild_cluster_bootstrap(y: np.ndarray, X_restricted: np.ndarray, X_full: np.ndarray,
                           groups: np.ndarray, draws: int, seed: int) -> Tuple[float, float]:
    """Clustered Wald test of the columns ``X_full`` adds to ``X_restricted``, bootstrap p.

    ``X_full`` must hold ``X_restricted`` in its first columns. The null is imposed by
    generating each bootstrap sample from the restricted fit, with the restricted residuals
    of each cluster multiplied by one Rademacher weight.
    """
    tested = np.arange(X_restricted.shape[1], X_full.shape[1])
    beta = np.linalg.lstsq(X_full, y, rcond=None)[0]
    observed = cluster_wald(X_full, y - X_full @ beta, groups, tested, beta)

    beta_r = np.linalg.lstsq(X_restricted, y, rcond=None)[0]
    fitted_r = X_restricted @ beta_r
    resid_r = y - fitted_r
    projector = np.linalg.inv(X_full.T @ X_full) @ X_full.T
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(draws):
        weights = rng.choice([-1.0, 1.0], size=int(groups.max()) + 1)
        y_star = fitted_r + resid_r * weights[groups]
        b_star = projector @ y_star
        exceed += cluster_wald(X_full, y_star - X_full @ b_star, groups, tested,
                               b_star) >= observed
    return observed, (exceed + 1) / (draws + 1)


def sector_time_fe(panel: pd.DataFrame, interactions: pd.DataFrame) -> Dict[str, float]:
    """Model 3 with sector-by-month fixed effects in place of the sector indicators.

    Estimated by demeaning within sector-month cells. The characteristics stay identified
    from within-cell variation; the interactions are tested with the same clustered Wald
    statistic and wild cluster bootstrap as in the table.
    """
    names = [n for n, _ in PREDICTORS]
    cell = panel["sector"] + "|" + panel["date"].astype(str)
    n_cells = cell.nunique()

    def within(frame: pd.DataFrame) -> pd.DataFrame:
        return frame - frame.groupby(cell).transform("mean")

    y = within(panel[["xr"]])["xr"]
    Xr = within(panel[names])
    Xu = pd.concat([Xr, within(interactions)], axis=1)
    commodity = pd.factorize(panel["commodity"])[0]
    wald, p_boot = wild_cluster_bootstrap(y.to_numpy(), Xr.to_numpy(), Xu.to_numpy(),
                                          commodity, BOOT_DRAWS, SEED)
    rest = sm.OLS(y, Xr).fit()
    unre = sm.OLS(y, Xu).fit()
    tss = ((panel["xr"] - panel["xr"].mean()) ** 2).sum()
    return {
        "cells": n_cells,
        "r2_increment": (rest.ssr - unre.ssr) / tss,
        "wald": wald,
        "p_boot": p_boot,
    }


def table_panel_regression(panel: pd.DataFrame):
    models, dummies, interactions = design(panel)
    y = panel["xr"]
    fits = {k: sm.OLS(y, X).fit() for k, X in models.items()}
    commodity = pd.factorize(panel["commodity"])[0]
    arrays = {k: X.to_numpy(dtype=float) for k, X in models.items()}
    boot_fe = wild_cluster_bootstrap(y.to_numpy(), arrays["pooled"], arrays["sector_fe"],
                                     commodity, BOOT_DRAWS, SEED)
    boot_int = wild_cluster_bootstrap(y.to_numpy(), arrays["sector_fe"],
                                      arrays["interactions"], commodity, BOOT_DRAWS, SEED)

    r2 = [fits[k].rsquared for k in ("pooled", "sector_fe", "interactions")]
    shares = [r2[0] / r2[2], (r2[1] - r2[0]) / r2[2], (r2[2] - r2[1]) / r2[2]]

    n_obs = len(panel)
    n_comm = panel["commodity"].nunique()
    n_months = panel["date"].nunique()
    labels = ", ".join(label.lower() for _, label in PREDICTORS[:-1])
    table = tb.Table(
        "lrrr",
        title="Panel regressions with sector fixed effects and interactions.",
        caption=(
            "This table reports panel regressions of monthly commodity excess returns on "
            "characteristics, sector fixed effects, and their interactions. Model~1 (Pooled "
            f"OLS) includes only the characteristics ({labels}, and "
            f"{PREDICTORS[-1][1].lower()}), each rank-standardized across commodities to "
            "$[-0.5, 0.5]$ and measured at the end of the month before the return. Model~2 "
            f"(Sector FE) adds indicators for {_words(len(dummies))} of the "
            f"{_words(len(dummies) + 1)} sectors, with {BASE_SECTOR} as the base sector. Model~3 "
            "(FE + Interactions) adds the sector-characteristic interactions. The Wald "
            "statistics test jointly the regressors each model adds to the preceding one, the "
            f"{_words(len(dummies))} sector indicators in Model~2 and the {len(interactions)} "
            "interactions in Model~3, with a covariance matrix clustered by commodity; their "
            "$p$-values are from a wild cluster bootstrap by commodity with "
            f"{BOOT_DRAWS:,} draws. "
            "Panel~B reports the share of the Model~3 $R^2$ attained by the characteristics "
            "alone, and the shares added by the sector indicators and by the interactions. "
            f"The sample comprises {n_obs:,} commodity-month observations on {n_comm} "
            f"commodities over {n_months} return months, March 1987 to June 2024."
        ),
        label="tab:panel regression",
        arraystretch=1.0,
    )
    table.header(["", "Pooled OLS", "Sector FE", "FE + Interactions"])
    table.rule()
    table.raw(r"\multicolumn{4}{l}{\textbf{Panel A}: Fit statistics} \\[3pt]")
    table.row(r"$R^2$ (\%)", [v * 100 for v in r2], dp=2)
    table.row(r"Adjusted $R^2$ (\%)",
              [fits[k].rsquared_adj * 100 for k in ("pooled", "sector_fe", "interactions")],
              dp=2)
    table.row(r"Wald statistic", [None, boot_fe[0], boot_int[0]], dp=2)
    table.row(r"Bootstrap $p$-value", [None, boot_fe[1], boot_int[1]], dp=3)
    table.space()
    table.raw(r"\multicolumn{4}{l}{\textbf{Panel B}: Variance decomposition} \\[3pt]")
    table.row(r"Share of total $R^2$ (\%)", [v * 100 for v in shares], dp=1)

    detail = {
        "fits": fits, "shares": shares,
        "boot_fe": boot_fe, "boot_int": boot_int,
        "dummies": dummies, "interactions": interactions, "models": models,
    }
    return table, detail


def report_panel(panel: pd.DataFrame, detail: dict) -> None:
    fits, models = detail["fits"], detail["models"]
    print(f"PANEL REGRESSION — {len(panel):,} commodity-months, "
          f"{panel['commodity'].nunique()} commodities, {panel['date'].nunique()} months, "
          f"{panel['date'].min():%Y-%m} to {panel['date'].max():%Y-%m} (return months)")
    print(f"  {'':22s} {'Pooled':>9s} {'Sector FE':>10s} {'FE+Int':>9s}")
    keys = ("pooled", "sector_fe", "interactions")
    print(f"  {'parameters':22s} " + " ".join(f"{int(fits[k].df_model) + 1:9d}" for k in keys))
    print(f"  {'R2 (%)':22s} " + " ".join(f"{fits[k].rsquared * 100:9.3f}" for k in keys))
    print(f"  {'adj. R2 (%)':22s} " + " ".join(f"{fits[k].rsquared_adj * 100:9.3f}" for k in keys))
    for tag, (w, p) in (("sector indicators", detail["boot_fe"]),
                        ("interactions", detail["boot_int"])):
        print(f"  Wald clustered by commodity, {tag:17s} {w:8.2f}, wild cluster bootstrap "
              f"p = {p:.4f} ({BOOT_DRAWS:,} draws)")
    print("  share of Model 3 R2 (%): characteristics {:.1f}, sector FE {:.1f}, "
          "interactions {:.1f}".format(*(s * 100 for s in detail["shares"])))
    print(f"  Model 3 R2 / Model 1 R2 = "
          f"{fits['interactions'].rsquared / fits['pooled'].rsquared:.2f}; "
          f"Model 3 R2 / Model 2 R2 = "
          f"{fits['interactions'].rsquared / fits['sector_fe'].rsquared:.2f}")

    interactions = models["interactions"][detail["interactions"]]
    fe = sector_time_fe(panel, interactions)
    print(f"\n  Model 3 with sector-by-month fixed effects ({fe['cells']:,} cells)")
    print(f"    interactions, Wald clustered by commodity {fe['wald']:.2f}, wild cluster "
          f"bootstrap p = {fe['p_boot']:.4f} ({BOOT_DRAWS:,} draws)")
    increment = fits["interactions"].rsquared - fits["sector_fe"].rsquared
    print(f"    R2 added by the interactions: {fe['r2_increment'] * 100:.3f} pp with "
          f"sector-by-month effects, {increment * 100:.3f} pp with sector indicators")


# ======================================================================================
# Weights example
# ======================================================================================
def _weight(w: Fraction) -> str:
    if w == 0:
        return r"$\cdot$"
    sign = "+" if w > 0 else "-"
    w = abs(w)
    return f"${sign}{w.numerator}$" if w.denominator == 1 else \
        f"${sign}{w.numerator}/{w.denominator}$"


def _long_short(ranks: pd.Series) -> Dict[str, Fraction]:
    """Equal weights, long the top tercile and short the bottom one."""
    top = ranks.index[ranks == ranks.max()]
    bottom = ranks.index[ranks == ranks.min()]
    weights = {c: Fraction(0) for c in ranks.index}
    for c in top:
        weights[c] += Fraction(1, len(top))
    for c in bottom:
        weights[c] -= Fraction(1, len(bottom))
    return weights


def table_example_weights():
    sectors_all = dec.load_sectors()
    names = [n for n, _, _ in EXAMPLE]
    sectors = {n: sectors_all[n] for n in names}
    display = {n: d for n, d, _ in EXAMPLE}
    sign = pf.load_signs()[EXAMPLE_CHARACTERISTIC]

    signal = pd.DataFrame([[v for _, _, v in EXAMPLE]], columns=names,
                          index=pd.DatetimeIndex(["2000-01-31"]))
    _, wide, _ = dec.decompose(signal, sectors, restandardize=False)
    average = wide.iloc[0]

    members = [n for n in names if sectors[n] == EXAMPLE_SECTOR]
    ew = {n: (Fraction(1, len(members)) if n in members else Fraction(0)) for n in names}

    within_ranks = pf.tercile_ranks(signal[members] * sign, min_assets=len(members)).iloc[0]
    within = {n: Fraction(0) for n in names}
    within.update(_long_short(within_ranks))

    wide_ranks = pf.tercile_ranks(wide * sign).iloc[0]
    sector_wide = _long_short(wide_ranks)

    n_long = sum(1 for n in members if within[n] > 0)
    n_short = sum(1 for n in members if within[n] < 0)
    order = list(dict.fromkeys(sectors[n] for n in names))
    table = tb.Table(
        "llcccccc",
        title="Example of sector portfolio weights.",
        caption=(
            f"Portfolio weights for a hypothetical cross-section of {len(names)} commodities "
            f"in {_words(len(order))} sectors at time $t$; ``$\\cdot$'' denotes no position. "
            "\\textit{EW Energy}: equal-weighted long-only energy portfolio. "
            "\\textit{Energy Mom.}: within-sector momentum, a tercile sort of the energy "
            f"commodities alone (long the top {_words(n_long)}, short the bottom "
            f"{_words(n_short)}). "
            "\\textit{Sector-Wide}: sector-wide momentum from our decomposition, a tercile "
            "sort of all commodities on their sector-average momentum (long the top sector, "
            "short the bottom sector)."
        ),
        label="tab:weights_comparison",
        arraystretch=1.1,
    )
    table.group([("", 2), ("Momentum", 2), ("", 1), ("Portfolio Weights", 3)])
    table.header(["Sector", "Commodity", "Raw", r"Sect.\ Avg.", "",
                  "EW Energy", "Energy Mom.", "Sector-Wide"])
    for sector in order:
        table.rule()
        rows = [n for n in names if sectors[n] == sector]
        for k, n in enumerate(rows):
            first = k == 0
            label = sector.replace("&", r"\&")
            cells = [
                f"\\multirow{{{len(rows)}}}{{*}}{{{label}}}" if first else "",
                display[n],
                f"${signal.iloc[0][n]:+.2f}$",
                f"\\multirow{{{len(rows)}}}{{*}}{{${average[n]:+.2f}$}}" if first else "",
                "",
                _weight(ew[n]), _weight(within[n]), _weight(sector_wide[n]),
            ]
            table.raw_row(cells)
    table.rule()
    net = [sum(w.values(), Fraction(0)) for w in (ew, within, sector_wide)]
    table.raw_row([r"\multicolumn{5}{l}{Net exposure}", *(_weight(v).replace(
        r"$\cdot$", "$0$") for v in net)])

    detail = {"average": average, "ew": ew, "within": within, "sector_wide": sector_wide,
              "sectors": sectors, "names": names, "display": display}
    return table, detail


def report_example(detail: dict) -> None:
    print("\nWEIGHTS EXAMPLE — hypothetical momentum signals")
    print(f"  {'commodity':12s} {'sector':18s} {'avg':>6s} {'EW':>6s} {'within':>7s} "
          f"{'wide':>6s}")
    for n in detail["names"]:
        print(f"  {detail['display'][n]:12s} {detail['sectors'][n]:18s} "
              f"{detail['average'][n]:+6.2f} {str(detail['ew'][n]):>6s} "
              f"{str(detail['within'][n]):>7s} {str(detail['sector_wide'][n]):>6s}")


# ======================================================================================
def main() -> int:
    path = project_root() / "Data" / PANEL
    sectors = dec.load_sectors()
    with pd.HDFStore(path, "r") as store:
        panel = build_panel(store, sectors)

    panel_table, detail = table_panel_regression(panel)
    report_panel(panel, detail)

    weights_table, example = table_example_weights()
    report_example(example)

    out = tb.tables_dir()
    script = Path(__file__).name
    written = panel_table.write(out / "Table_panel_regressions.tex", script=script)
    print(f"\nwritten: {written.relative_to(project_root())}")
    target = out / "Table_example_weights.tex"
    target.write_text(tb.resized(weights_table.render(script)))
    print(f"written: {target.relative_to(project_root())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
