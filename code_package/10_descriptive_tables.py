"""Descriptive tables of the sector decomposition.

Produces, from ``Data/commodity_panel.h5`` alone,

``Table_variance_decomposition``
    The between-sector share of each characteristic's monthly cross-sectional variance, and
    the R-squared of the unadjusted high-minus-low return on each of its two components.

``Table_common_test_assets``
    Pricing performance of RP-PCA factors extracted from the tercile portfolios of each
    construction, when all three price the same cross-section, the unadjusted tercile
    portfolios.

``Table_individual_commodities``
    Regressions of each commodity's monthly excess return on the five high-minus-low
    factors of each construction.

``Table_individual_commodities_bh``
    The significance counts of ``Table_individual_commodities`` after the Benjamini-Hochberg
    correction (``lib.inference.benjamini_hochberg``), jointly over all commodity-by-factor
    tests of a construction and separately for each factor.

Nothing here is stochastic, so no seed is needed; the eigen-decomposition, the OLS fits and
the quantiles are all deterministic given the panel.

Scale of the variance shares
----------------------------
``lib.decomposition`` applies the projection to the characteristic on its own scale and ranks
afterwards, which is what the portfolios are built from. The variance shares of
``Table_variance_decomposition`` are computed on the rank-standardized characteristic
(``rank_first=True``), so that they are comparable across characteristics measured in
different units.

Run from anywhere::

    python code_package/10_descriptive_tables.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import decomposition as dec, tables as tb  # noqa: E402
from lib.common_pricing import price, rp_pca  # noqa: E402
from lib.inference import benjamini_hochberg, newey_west_lags  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402

PANEL = "commodity_panel.h5"
SAMPLE = ("1987-03-31", "2024-06-30")
CONSTRUCTIONS = ("unadjusted", "sector_wide", "sector_adjusted")
LEGS = ("P1", "P2", "P3")

#: The five characteristics of ``Table_variance_decomposition``, in its row order and with its
#: labels. ``mom_12`` is the cumulative return over the twelve months ending at the signal
#: month, and the sort applies a further one-month lag, so for a holding month $h$ the signal
#: spans months $h-12$ to $h-1$, with no skip month.
HEADLINE: Tuple[Tuple[str, str], ...] = (
    ("mom_12", "Momentum (12 months)"),
    ("hedging_press", "Hedging pressure"),
    ("value", "Value"),
    ("basis", "Basis"),
    ("basis_mom", "Basis-momentum"),
)

#: Column order of the significant-loadings panel of ``Table_individual_commodities``, which
#: differs from the row order of ``Table_variance_decomposition``.
FACTOR_ORDER: Tuple[Tuple[str, str], ...] = (
    ("mom_12", "Momentum"),
    ("hedging_press", "Hedging-Pressure"),
    ("basis", "Basis"),
    ("basis_mom", "Basis-Momentum"),
    ("value", "Value"),
)

#: RP-PCA penalty weight of ``Table_common_test_assets``, and the largest number of factors it reports.
OMEGA = 30.0
K_MAX = 8

#: Tables wider than the text block at their natural size, scaled to the text width.
WIDE_TABLES = ("Table_individual_commodities", "Table_individual_commodities_bh")

#: Newey-West lag for the individual-commodity loadings: the rule of thumb
#: floor(4 (T/100)^(2/9)) at the main-sample length T = 448.
NW_LAGS = newey_west_lags(448)

#: Months of return history a commodity needs to enter the individual-commodity regressions.
MIN_OBS = 60

MONTHS = 12


# ======================================================================================
# Panel access
# ======================================================================================
def load(store: pd.HDFStore) -> Dict[str, object]:
    """Everything the three tables read, restricted to the main sample."""
    members = store.select("/meta/membership").astype(bool)
    names = [n for n in members.index[members["main"]]]
    lo, hi = SAMPLE
    return {
        "names": names,
        "returns": store.select("/returns/monthly").loc[lo:hi],
        "hml": {c: store.select(f"/hml/{c}").loc[lo:hi] for c in CONSTRUCTIONS},
        "test_assets": {c: _stack_legs(store, c, names) for c in CONSTRUCTIONS},
        "signals": {n: store.select(f"/characteristics/{n}").loc[lo:hi]
                    for n, _ in HEADLINE},
    }


def _stack_legs(store: pd.HDFStore, construction: str, names: Sequence[str]) -> pd.DataFrame:
    """The 3 x ``len(names)`` tercile portfolios of one construction, in a fixed order.

    Column order is identical across the three constructions, which the pricing step
    depends on: a loading estimated on the sector-wide panel is applied to the unadjusted
    portfolio built from the same characteristic and the same tercile.
    """
    legs = {leg: store.select(f"/test_assets/{construction}_{leg}") for leg in LEGS}
    columns = {f"{n}_{leg}": legs[leg][n] for n in names for leg in LEGS}
    lo, hi = SAMPLE
    return pd.DataFrame(columns).loc[lo:hi]


# ======================================================================================
# Table: variance decomposition and return comovement
# ======================================================================================
def signal_shares(signal: pd.DataFrame, rank_first: bool) -> Dict[str, float]:
    """Median and quartiles of the monthly between-sector variance share."""
    shares = dec.variance_shares(signal, rank_first=rank_first)["share_sector_wide"].dropna()
    return {
        "median": float(shares.median()),
        "p25": float(shares.quantile(0.25)),
        "p75": float(shares.quantile(0.75)),
        "months": int(shares.size),
    }


def comovement(hml: Dict[str, pd.DataFrame], name: str) -> Dict[str, float]:
    """Univariate R-squared of the unadjusted return on each component, and their split."""
    frame = pd.concat(
        [hml["unadjusted"][name].rename("y"),
         hml["sector_wide"][name].rename("sw"),
         hml["sector_adjusted"][name].rename("sa")],
        axis=1,
    ).dropna()
    r2 = {}
    for key in ("sw", "sa"):
        fit = sm.OLS(frame["y"], sm.add_constant(frame[[key]])).fit()
        r2[key] = float(fit.rsquared)
    total = r2["sw"] + r2["sa"]
    return {"r2_sw": r2["sw"], "r2_sa": r2["sa"],
            "share": r2["sw"] / total if total > 0 else np.nan,
            "months": int(len(frame))}


def table_variance_decomposition(data: Dict[str, object]) -> Tuple[tb.Table, pd.DataFrame]:
    rows = []
    for name, label in HEADLINE:
        signal = signal_shares(data["signals"][name], rank_first=True)
        ret = comovement(data["hml"], name)
        rows.append({"characteristic": name, "label": label,
                     **{f"signal_{k}": v for k, v in signal.items()},
                     **ret})
    diagnostics = pd.DataFrame(rows)

    table = tb.Table(
        "lccccc",
        title="Sector-wide characteristic signals vs. portfolio returns.",
        caption=(
            "The signal columns report the median share of the monthly cross-sectional "
            "variance of each characteristic's ranked signal $\\tilde z_{i,t}$ attributable "
            "to its sector mean, $\\mathrm{Var}_i(\\bar{\\tilde z}_{s(i),t})/"
            "\\mathrm{Var}_i(\\tilde z_{i,t})$, with the interquartile range across months. The "
            "return columns report $R^2$ from univariate spanning regressions of the "
            "unadjusted HML return on the sector-wide and sector-adjusted HML returns, and "
            "the implied sector-wide share $R^2_{SW}/(R^2_{SW}+R^2_{SA})$. Sample: March "
            f"1987 to June 2024, {diagnostics['signal_months'].max():.0f} months."
        ),
        label="tab:variance_decomposition",
        arraystretch=1.0,
    )
    table.group([("", 1), ("Signal variance", 2), ("Return comovement", 3)])
    table.header(["Characteristic", "SW share", "[p25, p75]",
                  "$R^2_{SW}$", "$R^2_{SA}$", "SW share"])
    table.rule()
    for row in diagnostics.itertuples():
        table.row(
            row.label,
            [row.signal_median,
             f"[{tb.num(row.signal_p25, 2)}, {tb.num(row.signal_p75, 2)}]",
             row.r2_sw, row.r2_sa, row.share],
            dp=2,
        )
    return table, diagnostics


# ======================================================================================
# Table: pricing on a common test-asset space
# ======================================================================================
def table_common(data: Dict[str, object]) -> Tuple[tb.Table, pd.DataFrame, pd.DatetimeIndex]:
    """RP-PCA factors from each construction, all pricing the unadjusted tercile portfolios.

    The eigen-decomposition needs a balanced panel, so the months used are those in which
    every tercile portfolio of every construction is observed.
    """
    panels = data["test_assets"]
    months = panels["unadjusted"].dropna().index
    for frame in panels.values():
        months = months.intersection(frame.dropna().index)

    # Returns are scaled to annual before extraction, so that a first-pass intercept is an
    # annual rate and RMS_alpha is reported in annualized percent.
    scaled = {c: panels[c].loc[months].to_numpy() * MONTHS for c in CONSTRUCTIONS}

    rows = []
    for k in range(1, K_MAX + 1):
        row = {"k": k}
        for construction in CONSTRUCTIONS:
            factors, loadings = rp_pca(scaled[construction], OMEGA, k)
            result = price(scaled["unadjusted"], factors, loadings)
            row[f"rms_{construction}"] = result["rms_alpha"] * 100
            row[f"r2_{construction}"] = result["r2"] * 100
        rows.append(row)
    diagnostics = pd.DataFrame(rows)

    n_assets = panels["unadjusted"].shape[1]
    table = tb.Table(
        "lcccccc",
        title="Pricing performance on a common test asset space.",
        caption=(
            "The table reports SDF pricing diagnostics for three sets of latent factors "
            f"applied to the same cross-section of {n_assets} unadjusted tercile portfolios. "
            "The first column block reproduces the pricing performance of latent factors "
            "extracted from unadjusted portfolios (Table~\\ref{tab:SDF}, Unadjusted "
            "block). The second and third columns report the corresponding "
            "pricing performance when the latent factors are extracted from sector-wide and "
            "sector-adjusted portfolios, respectively. Factors are obtained by RP-PCA with "
            f"penalty weight $\\omega = {OMEGA:.0f}$ and number of factors $k = 1, \\ldots, "
            f"{K_MAX}$. For each cell the table reports the root-mean-square pricing error "
            "$\\overline{RMS}_\\alpha$ (annualized in percent) from the first-pass "
            "time-series regressions and the cross-sectional $R^2$ from the second-pass "
            "regression $\\overline{X}_n = \\widehat{\\psi}_n \\gamma^\\top + \\alpha_n$. "
            f"Sample: {months.min():%B %Y} to {months.max():%B %Y}, {len(months)} months."
        ),
        label="tab:SDF_common",
        arraystretch=1.0,
    )
    table.group([("", 1), ("Unadjusted factors", 2), ("Sector-wide factors", 2),
                 ("Sector-adjusted factors", 2)])
    table.header(["", *(["$\\overline{RMS}_\\alpha$", "$R^2$ (\\%)"] * 3)])
    table.rule()
    for row in diagnostics.itertuples():
        table.row(
            f"$\\varphi(F_{{1-{row.k}}})$",
            [row.rms_unadjusted, row.r2_unadjusted,
             row.rms_sector_wide, row.r2_sector_wide,
             row.rms_sector_adjusted, row.r2_sector_adjusted],
            dp=2,
        )
    return table, diagnostics, months


# ======================================================================================
# Table: individual commodity returns on the five high-minus-low factors
# ======================================================================================
def individual_regressions(returns: pd.DataFrame,
                           factors: pd.DataFrame) -> pd.DataFrame:
    """Regress each commodity's excess return on the five factors, one commodity at a time."""
    kept = []
    for commodity in returns.columns:
        frame = pd.concat([returns[commodity].rename("y"), factors], axis=1).dropna()
        if len(frame) < MIN_OBS:
            continue
        fit = sm.OLS(frame["y"], sm.add_constant(frame[factors.columns])).fit(
            cov_type="HAC", cov_kwds={"maxlags": NW_LAGS})
        row = {"commodity": commodity, "n": len(frame), "r2": float(fit.rsquared)}
        row.update({f"p_{c}": float(fit.pvalues[c]) for c in factors.columns})
        kept.append(row)
    return pd.DataFrame(kept)


def table_individual_commodity(
    data: Dict[str, object],
) -> Tuple[tb.Table, Dict[str, pd.DataFrame]]:
    names = [n for n, _ in FACTOR_ORDER]
    per_commodity = {}
    for construction in CONSTRUCTIONS:
        factors = data["hml"][construction][names]
        per_commodity[construction] = individual_regressions(
            data["returns"], factors)

    n_commodities = len(per_commodity["unadjusted"])
    labels = {"unadjusted": "Unadjusted", "sector_wide": "Sector-Wide",
              "sector_adjusted": "Sector-Adjusted"}

    table = tb.Table(
        "lcccccc",
        title="Individual commodity returns and characteristic-managed portfolios.",
        caption=(
            "For each individual commodity futures, we regress monthly excess returns on "
            "five HML portfolios---momentum, hedging pressure, basis, basis-momentum, and "
            "value---constructed from unadjusted, sector-wide, and sector-adjusted "
            "characteristics. Panel~A reports the distribution of $R^2$ across the "
            f"{n_commodities} commodities with at least {MIN_OBS} monthly observations. "
            "Panel~B reports the fraction of commodities for which each factor loading is "
            "statistically significant at the 5\\% level, from Newey-West standard errors "
            f"with {NW_LAGS} lags; ``Any'' denotes the fraction with at least one "
            "significant loading. Sample: March 1987 to June 2024."
        ),
        label="tab:individual_commodity",
        arraystretch=1.0,
    )
    table.group([("", 1), ("Distribution of $R^2$", 4), ("", 2)])
    table.header(["", "Median", "Mean", "Min", "Max", "", ""])
    table.rule()
    table.raw(r"\multicolumn{7}{l}{\textbf{Panel A}: Explained variation} \\[3pt]")
    for construction in CONSTRUCTIONS:
        r2 = per_commodity[construction]["r2"]
        table.row(labels[construction],
                  [r2.median(), r2.mean(), r2.min(), r2.max(), "", ""], dp=3)
    table.rule()
    table.group([("", 1), ("Significant loadings", 6)])
    table.header(["", *(label for _, label in FACTOR_ORDER), "Any"])
    table.rule()
    table.raw(r"\multicolumn{7}{l}{\textbf{Panel B}: "
              r"Fraction (\%) of significant loadings at 5\%} \\[3pt]")
    for construction in CONSTRUCTIONS:
        frame = per_commodity[construction]
        significant = frame[[f"p_{n}" for n in names]] < 0.05
        table.row(labels[construction],
                  [*(significant.mean() * 100), significant.any(axis=1).mean() * 100],
                  dp=1)
    return table, per_commodity


#: False discovery rate of the Benjamini-Hochberg correction in
#: ``Table_individual_commodities_bh``.
FDR = 0.10


def bh_significance(frame: pd.DataFrame, q: float, family: str) -> pd.DataFrame:
    """Benjamini-Hochberg rejections for one construction, commodities by factors.

    ``family="all"`` corrects the commodity-by-factor tests of the construction jointly;
    ``family="factor"`` corrects each factor's tests across commodities separately.
    """
    pvalues = frame[[f"p_{n}" for n, _ in FACTOR_ORDER]]
    if family == "all":
        flat = benjamini_hochberg(pvalues.to_numpy().ravel(), q)
        return pd.DataFrame(flat.reshape(pvalues.shape), index=pvalues.index,
                            columns=pvalues.columns)
    return pvalues.apply(lambda column: pd.Series(benjamini_hochberg(column.to_numpy(), q),
                                                  index=column.index))


def table_individual_bh(per_commodity: Dict[str, pd.DataFrame]) -> tb.Table:
    """Significant loadings of ``Table_individual_commodities``, corrected for multiple testing."""
    n = len(per_commodity["unadjusted"])
    k = len(FACTOR_ORDER)
    chance = 1 - (1 - 0.05) ** k
    labels = {"unadjusted": "Unadjusted", "sector_wide": "Sector-Wide",
              "sector_adjusted": "Sector-Adjusted"}
    table = tb.Table(
        "lcccccc",
        title="Individual commodity loadings corrected for multiple testing.",
        caption=(
            "The table repeats Panel~B of Table~\\ref{tab:individual_commodity}, the fraction "
            "of commodities for which each factor loading is significant, after the "
            "\\citet{benjamini1995controlling} correction at a false discovery rate of "
            f"{FDR * 100:.0f}\\%. In Panel~A the correction is applied jointly to all {n * k} "
            f"commodity-by-factor tests of a construction ({n} commodities, {k} factors); in "
            f"Panel~B to the {n} tests of each factor separately. ``Any'' denotes the fraction "
            "with at least one significant loading. Without correction, and with independent "
            f"tests, about {chance * 100:.0f}\\% of commodities would show at least one loading "
            "significant at the 5\\% level by chance. Sample: March 1987 to June 2024."
        ),
        label="tab:individual_commodity_bh",
        arraystretch=1.0,
    )
    table.group([("", 1), ("Significant loadings", 6)])
    table.header(["", *(label for _, label in FACTOR_ORDER), "Any"])
    table.rule()
    for panel, family in (("Panel A: all tests of a construction", "all"),
                          ("Panel B: tests of each factor", "factor")):
        table.raw(f"\\multicolumn{{7}}{{l}}{{\\textbf{{{panel.split(':')[0]}}}:"
                  f"{panel.split(':')[1]}}} \\\\[3pt]")
        for construction in CONSTRUCTIONS:
            significant = bh_significance(per_commodity[construction], FDR, family)
            table.row(labels[construction],
                      [*(significant.mean() * 100), significant.any(axis=1).mean() * 100],
                      dp=1)
        if family == "all":
            table.rule()
    return table


# ======================================================================================
def main() -> int:
    path = project_root() / "Data" / PANEL
    with pd.HDFStore(path, "r") as store:
        data = load(store)

    print(f"main sample: {len(data['names'])} characteristics, "
          f"{3 * len(data['names'])} tercile portfolios per construction, "
          f"{data['returns'].shape[1]} commodities, "
          f"{SAMPLE[0][:7]} to {SAMPLE[1][:7]}\n")

    # -- signal variance and return comovement -----------------------------------------
    variance_table, variance = table_variance_decomposition(data)
    print("SIGNAL VARIANCE — between-sector share of the monthly cross-sectional variance")
    print(f"  {'characteristic':18s} {'median':>11s} {'[p25':>7s} {'p75]':>7s} "
          f"{'months':>7s}")
    for row in variance.itertuples():
        print(f"  {row.label:18s} {row.signal_median:11.3f} {row.signal_p25:7.3f} "
              f"{row.signal_p75:7.3f} {row.signal_months:7d}")

    print("\nRETURN COMOVEMENT — univariate R-squared of the unadjusted HML")
    print(f"  {'characteristic':18s} {'R2_SW':>8s} {'R2_SA':>8s} {'SW share':>9s} "
          f"{'months':>7s}")
    for row in variance.itertuples():
        print(f"  {row.label:18s} {row.r2_sw:8.3f} {row.r2_sa:8.3f} {row.share:9.3f} "
              f"{row.months:7d}")

    # -- pricing on a common test-asset space -------------------------------------------
    common_table, common, months = table_common(data)
    print(f"\nCOMMON TEST ASSETS — RP-PCA, omega = {OMEGA:.0f}, "
          f"{len(months)} months, {3 * len(data['names'])} unadjusted terciles priced")
    print(f"  {'k':>3s} {'RMS unadj':>10s} {'R2 unadj':>9s} {'RMS SW':>8s} {'R2 SW':>8s} "
          f"{'RMS SA':>8s} {'R2 SA':>8s}")
    for row in common.itertuples():
        print(f"  {row.k:3d} {row.rms_unadjusted:10.2f} {row.r2_unadjusted:9.2f} "
              f"{row.rms_sector_wide:8.2f} {row.r2_sector_wide:8.2f} "
              f"{row.rms_sector_adjusted:8.2f} {row.r2_sector_adjusted:8.2f}")

    # -- individual commodities ----------------------------------------------------------
    individual_table, per_commodity = table_individual_commodity(data)
    print(f"\nINDIVIDUAL COMMODITIES — five HML factors, HAC({NW_LAGS}) standard errors")
    for construction in CONSTRUCTIONS:
        frame = per_commodity[construction]
        significant = frame[[f"p_{n}" for n, _ in FACTOR_ORDER]] < 0.05
        print(f"  {construction:16s} n={len(frame):3d} "
              f"median R2={frame.r2.median():.3f} mean={frame.r2.mean():.3f} "
              f"min={frame.r2.min():.3f} max={frame.r2.max():.3f} "
              f"any significant={significant.any(axis=1).mean():.1%}")

    print(f"\nMULTIPLE TESTING — Benjamini-Hochberg, share (%) of commodities significant; "
          f"chance level of 'Any' at 5% under independence "
          f"{(1 - 0.95 ** len(FACTOR_ORDER)):.1%}")
    print(f"  {'':34s}" + "".join(f"{label[:10]:>11s}" for _, label in FACTOR_ORDER)
          + f"{'Any':>8s}")
    for construction in CONSTRUCTIONS:
        frame = per_commodity[construction]
        raw = frame[[f"p_{n}" for n, _ in FACTOR_ORDER]] < 0.05
        rows = [("raw, 5%", raw)]
        for family in ("all", "factor"):
            rows.append((f"BH q={FDR:.2f}, {family}", bh_significance(frame, FDR, family)))
        for tag, sig in rows:
            print(f"  {construction[:15]:15s} {tag:18s}" + "".join(
                f"{v:11.1f}" for v in sig.mean() * 100) + f"{sig.any(axis=1).mean() * 100:8.1f}")

    out = tb.tables_dir()
    script = Path(__file__).name
    for name, table in (("Table_variance_decomposition", variance_table),
                        ("Table_common_test_assets", common_table),
                        ("Table_individual_commodities", individual_table),
                        ("Table_individual_commodities_bh", table_individual_bh(per_commodity))):
        if name in WIDE_TABLES:
            written = out / f"{name}.tex"
            written.write_text(tb.resized(table.render(script=script)))
        else:
            written = table.write(out / f"{name}.tex", script=script)
        print(f"\nwritten: {written.relative_to(project_root())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
