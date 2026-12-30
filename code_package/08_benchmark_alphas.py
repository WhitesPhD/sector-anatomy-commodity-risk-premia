"""Alphas of the HML portfolios against commodity benchmark factor models.

Two benchmarks are considered, both built from the unadjusted characteristics
(``lib.benchmarks``):

* **3-factor**: high-minus-low portfolios on momentum, basis and basis-momentum.
* **5-factor**: the same three plus value and hedging pressure.

Each benchmark is also estimated with the commodity market factor added (``WITH_MARKET``:
4-factor and 6-factor), the equal-weighted average return of the commodities with a return
in the month (``lib.benchmarks.market_factor``). The benchmarks with the market factor are
written to ``Table_benchmark_alphas`` and the benchmarks without the market factor to
``Table_benchmark_alphas_no_market``.

Crossed benchmarks
------------------
The sector-wide and sector-adjusted panels are also priced by benchmark factors built from
each construction of the benchmark characteristics: the HML portfolios of the sector-wide or
sector-adjusted component (``crossed``). A characteristic in the benchmark is dropped from the
test assets in every construction. Written to ``Table_benchmark_crossed`` (3- and 5-factor) and
``Table_benchmark_crossed_market`` (4- and 6-factor).

For every main-sample characteristic *not* used in the benchmark, the high-minus-low return
of each construction is regressed on the benchmark factors,

    r^D_{c,t} = alpha^D_c + beta^D_c' f_t + eps^D_{c,t},   D in {unadj., SW, SA},

and the table reports the cross-characteristic distribution of the intercepts together with
the joint test that they are all zero.

Inference
---------
Intercepts, slopes and R-squared are estimated by OLS. Their standard errors are
Newey-West HAC with the rule-of-thumb lag ``floor(4 (T/100)^(2/9))``.

The GRS statistic is derived under residuals that are jointly normal, homoskedastic and
serially uncorrelated, and its finite-sample F distribution follows from those
assumptions. It is therefore computed from the maximum-likelihood residual covariance
matrix and not from the HAC covariance.

GRS test
--------
Gibbons, Ross and Shanken (1989), equation (9); see also Cochrane (2005, eq. 12.7). With N
test assets, K factors and T months, alpha the N-vector of OLS intercepts and

    Sigma_hat = (1/T) sum_t e_t e_t'          (residual second moment, ML divisor T)
    Omega_hat = (1/T) sum_t (f_t - fbar)(f_t - fbar)'   (factor covariance, ML divisor T)

the statistic is

    J = (T - N - K)/N * [1 + fbar' Omega_hat^{-1} fbar]^{-1} * alpha' Sigma_hat^{-1} alpha,

distributed exactly as F(N, T - N - K) under the null of zero intercepts. Both moment
matrices use the divisor T; using T - K - 1 for Sigma_hat would rescale J and break the
stated distribution.

Two identities are asserted at run time (``lib.inference.verify_grs``):

* for N = 1, J equals the square of the homoskedastic OLS t-statistic on the intercept, and
  F(1, T - 1 - K) is the square of t(T - 1 - K);
* J is invariant to any nonsingular linear recombination of the test assets, since such a
  recombination maps alpha and Sigma_hat consistently.

Rank
----
J requires a nonsingular Sigma_hat. This fails whenever T <= N + K, and also whenever two
test assets are exact linear combinations of each other however long the sample. Both are
checked. The residual matrix is reduced to a maximal set of linearly independent columns,
taken in panel order, and the N actually used is printed for every test. The cross-
characteristic statistics in the upper block are well defined with a redundant column
present and are computed over the full test-asset set, so the two blocks can differ in N.

Run from anywhere::

    python code_package/08_benchmark_alphas.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import tables as tb  # noqa: E402
from lib.benchmarks import (  # noqa: E402
    ALL_BENCHMARKS, BENCHMARKS, MARKET, WITH_MARKET, benchmark_factors,
)
from lib.inference import grs_full_rank, newey_west_lags, verify_grs  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402

PANEL = "commodity_panel.h5"
SAMPLE = ("1987-03-31", "2024-06-30")
CONSTRUCTIONS = ("unadjusted", "sector_wide", "sector_adjusted")
MONTHS = 12

#: Number of the benchmark-alpha table in the main text. The crossed-benchmark tables are in
#: the Internet Appendix, which is compiled separately and cannot resolve a main-text label.
MAIN_TABLE = 6



# --------------------------------------------------------------------------------------
# Estimation
# --------------------------------------------------------------------------------------


def time_series_alphas(
    test: pd.DataFrame, factors: pd.DataFrame, lags: int
) -> pd.DataFrame:
    """One time-series regression per test asset, with HAC inference on the intercept.

    Returns the annualized intercept in percent, its HAC t-statistic and the regression
    R-squared, indexed by test asset.
    """
    exog = sm.add_constant(factors)
    rows = {}
    for name in test.columns:
        fit = sm.OLS(test[name], exog).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        rows[name] = {
            "alpha": fit.params["const"] * MONTHS * 100.0,
            "t": fit.tvalues["const"],
            "r2": fit.rsquared,
        }
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------------------
# Table
# --------------------------------------------------------------------------------------


def caption(
    benchmarks: Dict[str, List[str]], counts: Dict[str, int], n_obs: int, lags: int,
    rank_note: str,
) -> Tuple[str, str]:
    """Title and caption text, carrying the counts and bandwidth the run actually used."""
    small, large = list(benchmarks)
    title = ("Alphas of HML portfolios against benchmark commodity factor models with a "
             "market factor.")
    models = (
        f"regressed on two benchmark commodity factor models. The {small} benchmark "
        "consists of HML portfolios formed on momentum, basis, and basis-momentum and "
        "the commodity market factor, the equal-weighted average excess return of all "
        f"commodities with a return in the month. The {large} benchmark adds HML "
        "portfolios on value and hedging pressure. "
    )
    text = (
        "The table reports time-series alphas of the HML portfolios formed on each "
        f"main-sample characteristic not used in the benchmark, {counts[small]} of them "
        f"for the {small} benchmark and {counts[large]} for the {large} benchmark, "
        + models
        + "All benchmark HML factors are constructed from the unadjusted characteristics, and "
        "the three columns of each benchmark use the unadjusted, sector-wide, and "
        "sector-adjusted HML portfolios as test assets. "
        "Median $|\\alpha|$ and mean $|\\alpha|$ are cross-characteristic statistics of "
        "absolute intercepts (annualized in percent); median $R^2$ is the cross-"
        "characteristic median of the time-series regression $R^2$. Intercepts are tested "
        "with Newey-West HAC standard errors using the rule-of-thumb lag length "
        f"$\\lfloor 4(T/100)^{{2/9}}\\rfloor = {lags}$. GRS denotes the "
        "\\citet{gibbons1989test} joint test of zero alphas, computed from the "
        "maximum-likelihood residual covariance matrix with its finite-sample "
        "$F(N, T-N-K)$ distribution. " + rank_note + "The final row reports the GRS test "
        "for the pooled panel of sector-wide and sector-adjusted portfolios. "
        f"Sample: March 1987 to June 2024, $T = {n_obs}$ months."
    )
    return title, text


def add_panel(table: tb.Table, benchmarks: Dict[str, List[str]], estimates: dict) -> None:
    """Rows of one panel: two benchmarks by three constructions."""
    results, pooled = estimates["results"], estimates["pooled"]
    order = [(b, c) for b in benchmarks for c in CONSTRUCTIONS]
    table.group([("", 1)] + [(f"{b} benchmark", 3) for b in benchmarks])
    table.header([""] + ["Unadj.", "Sector-wide", "Sector-adj."] * 2)
    table.rule()
    table.row(r"Median $|\alpha|$ (\%)", [results[k]["median_abs_alpha"] for k in order], dp=2)
    table.row(r"Mean $|\alpha|$ (\%)", [results[k]["mean_abs_alpha"] for k in order], dp=2)
    table.row(r"\# sign at 5\%", [results[k]["n_significant"] for k in order],
              formatter=tb.count)
    table.row(r"Median $R^2$ (\%)", [results[k]["median_r2"] * 100.0 for k in order], dp=1)
    table.space()
    table.row("GRS statistic", [results[k]["grs"] for k in order], dp=2)
    table.row(r"GRS $p$-value", [results[k]["grs_p"] for k in order], dp=3)
    table.space()
    table.raw_row(["GRS, SW + SA"] + [
        f"\\multicolumn{{3}}{{c}}{{{tb.num(pooled[b]['grs'], 2)} "
        f"($p = {tb.num(pooled[b]['grs_p'], 3)}$)}}"
        for b in benchmarks
    ])


def build_tables(nomkt: dict, market: dict, rank_note: str) -> Tuple[tb.Table, tb.Table]:
    """``Table_benchmark_alphas`` (benchmarks with the market factor) and
    ``Table_benchmark_alphas_no_market`` (benchmarks without the market factor)."""
    title, text = caption(WITH_MARKET, market["counts"], market["n_obs"], market["lags"],
                          rank_note)
    main = tb.Table("lcccccc", caption=text, label="tab:benchmark_alphas", title=title)
    add_panel(main, WITH_MARKET, market)

    small, large = list(BENCHMARKS)
    title = "Alphas of HML portfolios against benchmark commodity factor models without a market factor."
    text = (
        f"The table repeats Table~{MAIN_TABLE} of the main text without the commodity market "
        f"factor: the {small} benchmark consists of HML portfolios formed on momentum, basis, "
        f"and basis-momentum, and the {large} benchmark adds value and hedging pressure. The "
        f"test assets are the HML portfolios of the {nomkt['counts'][small]} and "
        f"{nomkt['counts'][large]} main-sample characteristics not used in each "
        f"benchmark, and the statistics are defined as in Table~{MAIN_TABLE}. "
        f"Sample: March 1987 to June 2024, $T = {nomkt['n_obs']}$ months."
    )
    appendix = tb.Table("lcccccc", caption=text, label="tab:benchmark_alphas_nomkt", title=title)
    add_panel(appendix, BENCHMARKS, nomkt)
    return main, appendix


# --------------------------------------------------------------------------------------
# Crossed benchmarks
# --------------------------------------------------------------------------------------

#: Label of the factor construction in the crossed tables.
FACTOR_TITLES = {"unadjusted": "Unadj.", "sector_wide": "SW", "sector_adjusted": "SA"}
TEST_TITLES = {"sector_wide": "Sector-wide", "sector_adjusted": "Sector-adjusted"}


def crossed(hml: Dict[str, pd.DataFrame], returns: pd.DataFrame, names: List[str],
            benchmarks: Dict[str, List[str]]) -> Tuple[dict, int, int]:
    """Sector-wide and sector-adjusted test assets priced by factors from each construction.

    The benchmark factors of each construction are its HML portfolios on the benchmark
    characteristics, with the market factor unchanged where the benchmark includes it. A
    characteristic in the benchmark is dropped from the test assets whatever the
    construction, and one balanced panel is used for every cell of a benchmark.
    """
    factor_frames = {c: benchmark_factors(hml[c], returns) for c in CONSTRUCTIONS}
    out: dict = {}
    n_obs_used, lags_used = None, None
    for benchmark, factor_names in benchmarks.items():
        test_names = [n for n in names if n not in factor_names]
        blocks = [hml[c][test_names].add_prefix(f"{c}:") for c in CONSTRUCTIONS]
        factor_blocks = [factor_frames[c][factor_names].add_prefix(f"F{c}:")
                         for c in CONSTRUCTIONS]
        frame = pd.concat(blocks + factor_blocks, axis=1).dropna()
        n_obs, lags = len(frame), newey_west_lags(len(frame))
        if n_obs_used is not None and (n_obs, lags) != (n_obs_used, lags_used):
            raise ValueError("benchmarks disagree on the estimation sample")
        n_obs_used, lags_used = n_obs, lags
        for factor_construction in CONSTRUCTIONS:
            factors = frame[[f"F{factor_construction}:{f}" for f in factor_names]].rename(
                columns=lambda c: c.split(":", 1)[1])
            for test_construction in TEST_TITLES:
                test = frame[[f"{test_construction}:{n}" for n in test_names]].rename(
                    columns=lambda c: c.split(":", 1)[1])
                fits = time_series_alphas(test, factors, lags)
                statistic, p_value, n_assets, _, _, _ = grs_full_rank(test, factors)
                out[(benchmark, factor_construction, test_construction)] = {
                    "median_abs_alpha": fits["alpha"].abs().median(),
                    "median_r2": fits["r2"].median(),
                    "grs": statistic, "grs_p": p_value, "grs_n": n_assets,
                    "n_test": len(test_names),
                }
    return out, n_obs_used, lags_used


def crossed_table(benchmarks: Dict[str, List[str]], results: dict, n_obs: int, lags: int,
                  with_market: bool, label: str) -> tb.Table:
    """Two benchmarks by three factor constructions, for each decomposed test-asset panel."""
    small, large = list(benchmarks)
    counts = {b: results[(b, "unadjusted", "sector_wide")]["n_test"] for b in benchmarks}
    market = (" and the commodity market factor, the equal-weighted average excess return of "
              "all commodities with a return in the month, which is the same in every column"
              if with_market else "")
    caption = (
        "The table prices the sector-wide (Panel~A) and sector-adjusted (Panel~B) HML "
        "portfolios with benchmark factors built from each construction of the benchmark "
        "characteristics. The factors of the "
        f"{small} benchmark are the HML portfolios on momentum, basis, and basis-momentum"
        + market + f"; the {large} benchmark adds value and hedging pressure. In the "
        "columns headed Unadj., the HML factors are built from the undecomposed "
        + (f"characteristics, as in Table~{MAIN_TABLE} of the main text; " if with_market
           else "characteristics, as in Table~\\ref{tab:benchmark_alphas_nomkt}; ")
        + "in the columns headed SW and SA, from their sector-wide and sector-adjusted "
        "components. A characteristic used in the benchmark is excluded from the test "
        f"assets in every construction, leaving {counts[small]} test assets for the "
        f"{small} and {counts[large]} for the {large} benchmark. Median $|\\alpha|$ is the "
        "cross-characteristic median of absolute intercepts (annualized in percent) and "
        "median $R^2$ that of the time-series $R^2$. GRS denotes the "
        "\\citet{gibbons1989test} joint test of zero alphas, computed as in "
        f"Table~{MAIN_TABLE} of the main text. Sample: March 1987 to June 2024, $T = {n_obs}$ "
        f"months; Newey--West lag {lags}."
    )
    title = ("Benchmark factors built from each construction"
             + (", with the market factor." if with_market else "."))
    table = tb.Table("lcccccc", caption=caption, label=label, title=title)
    table.group([("", 1)] + [(f"{b} benchmark", 3) for b in benchmarks])
    table.header(["Factors from"] + [FACTOR_TITLES[c] for c in CONSTRUCTIONS] * 2)
    table.rule()
    order = [(b, c) for b in benchmarks for c in CONSTRUCTIONS]
    for panel, test_construction in (("Panel A: Sector-wide test assets", "sector_wide"),
                                     ("Panel B: Sector-adjusted test assets",
                                      "sector_adjusted")):
        table.panel(panel)
        cells = [results[(b, c, test_construction)] for b, c in order]
        table.row(r"Median $|\alpha|$ (\%)", [x["median_abs_alpha"] for x in cells], dp=2)
        table.row(r"Median $R^2$ (\%)", [x["median_r2"] * 100 for x in cells], dp=1)
        table.row("GRS statistic", [x["grs"] for x in cells], dp=2)
        table.row(r"GRS $p$-value", [x["grs_p"] for x in cells], dp=3)
        if test_construction == "sector_wide":
            table.rule()
    return table


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------


def load() -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame, List[str], pd.DataFrame]:
    """Main-sample HML returns, every benchmark factor, and the commodity returns."""
    path = project_root() / "Data" / PANEL
    with pd.HDFStore(path, "r") as store:
        members = store.select("/meta/membership").astype(bool)
        hml = {c: store.select(f"/hml/{c}").loc[SAMPLE[0]:SAMPLE[1]] for c in CONSTRUCTIONS}
        returns = store.select("/returns/monthly").loc[SAMPLE[0]:SAMPLE[1]]
    names = [n for n in members.index[members["main"]] if n in hml["unadjusted"].columns]
    factors = benchmark_factors(hml["unadjusted"], returns)
    return {c: frame[names] for c, frame in hml.items()}, factors, names, returns


def estimate(hml: Dict[str, pd.DataFrame], factor_frame: pd.DataFrame, names: List[str],
             benchmarks: Dict[str, List[str]], verify: bool) -> dict:
    """Every statistic of one table: two benchmarks by three constructions, and pooled."""
    results: Dict[Tuple[str, str], dict] = {}
    pooled: Dict[str, dict] = {}
    counts: Dict[str, int] = {}
    dropped_for_rank: Dict[Tuple[str, str], List[str]] = {}
    n_obs_used, lags_used = None, None

    for benchmark, factor_names in benchmarks.items():
        test_names = [n for n in names if n not in factor_names]
        counts[benchmark] = len(test_names)

        # One balanced panel per benchmark: every statistic in a column of the table is then
        # estimated on the same months, and the GRS, which needs a balanced panel, uses the
        # same sample as the individual regressions beside it.
        blocks = {c: hml[c][test_names].add_prefix(f"{c}:") for c in CONSTRUCTIONS}
        factors_raw = factor_frame[factor_names]
        frame = pd.concat(list(blocks.values()) + [factors_raw.add_prefix("F:")], axis=1).dropna()
        factors = frame[[f"F:{f}" for f in factor_names]].rename(
            columns=lambda c: c[2:])
        n_obs = len(frame)
        lags = newey_west_lags(n_obs)
        if n_obs_used is not None and (n_obs, lags) != (n_obs_used, lags_used):
            # The caption states one T and one bandwidth; the check stops the run if the two
            # benchmarks disagree.
            raise ValueError(
                f"benchmarks disagree on the estimation sample: {n_obs_used} months at "
                f"{lags_used} lags against {n_obs} at {lags}")
        n_obs_used, lags_used = n_obs, lags

        print(f"\n{benchmark} benchmark: factors {factor_names}")
        print(f"  test assets {len(test_names)}, T = {n_obs} months, "
              f"Newey-West lags = {lags}")
        if verify:
            verify_grs(frame[[f"unadjusted:{n}" for n in test_names]].rename(
                columns=lambda c: c.split(":")[1]), factors)
            verify = False

        for construction in CONSTRUCTIONS:
            test = frame[[f"{construction}:{n}" for n in test_names]].rename(
                columns=lambda c: c.split(":")[1])
            fits = time_series_alphas(test, factors, lags)
            statistic, p_value, n_assets, n_factors, _, dropped = grs_full_rank(test, factors)
            dropped_for_rank[(benchmark, construction)] = dropped
            results[(benchmark, construction)] = {
                "median_abs_alpha": fits["alpha"].abs().median(),
                "mean_abs_alpha": fits["alpha"].abs().mean(),
                "n_significant": int((fits["t"].abs() > 1.96).sum()),
                "median_r2": fits["r2"].median(),
                "grs": statistic,
                "grs_p": p_value,
                "grs_n": n_assets,
            }
            r = results[(benchmark, construction)]
            note = f", dropped for rank: {', '.join(dropped)}" if dropped else ""
            print(f"  {construction:16s} median |a| {r['median_abs_alpha']:5.2f}  "
                  f"mean |a| {r['mean_abs_alpha']:5.2f}  sig {r['n_significant']:2d}/"
                  f"{len(test_names)}  median R2 {r['median_r2']:6.1%}  "
                  f"GRS {statistic:5.2f} (p = {p_value:.3f}, N = {n_assets}, K = {n_factors}"
                  f", df2 = {n_obs - n_assets - n_factors}){note}")

        pooled_test = frame[
            [f"sector_wide:{n}" for n in test_names]
            + [f"sector_adjusted:{n}" for n in test_names]
        ]
        statistic, p_value, n_assets, n_factors, _, dropped = grs_full_rank(
            pooled_test, factors)
        pooled[benchmark] = {"grs": statistic, "grs_p": p_value, "grs_n": n_assets}
        dropped_for_rank[(benchmark, "pooled")] = dropped
        note = f", dropped for rank: {', '.join(dropped)}" if dropped else ""
        print(f"  {'pooled SW + SA':16s} {' ' * 52}"
              f"GRS {statistic:5.2f} (p = {p_value:.3f}, N = {n_assets}, K = {n_factors}"
              f", df2 = {n_obs - n_assets - n_factors}){note}")

    return {"results": results, "pooled": pooled, "counts": counts, "n_obs": n_obs_used,
            "lags": lags_used, "dropped": dropped_for_rank}


def rank_note(dropped_for_rank: Dict[Tuple[str, str], List[str]]) -> str:
    """Caption note naming the portfolios excluded from the GRS for rank, if any."""
    excluded = sorted({name for names_ in dropped_for_rank.values() for name in names_})
    if not excluded:
        return ""
    return (
        "The GRS requires a nonsingular residual covariance matrix. The portfolios of "
        + ", ".join(f"\\texttt{{{n}}}" for n in excluded)
        + " are linearly dependent on the other test assets and are excluded from the "
          "joint test but retained in the cross-characteristic statistics above. "
    )


def main() -> int:
    hml, factor_frame, names, returns = load()
    print(f"main sample: {len(names)} characteristics, {SAMPLE[0][:7]} to {SAMPLE[1][:7]}")

    for benchmark, factor_names in ALL_BENCHMARKS.items():
        absent = [f for f in factor_names if f not in names and f != MARKET]
        if absent:
            raise KeyError(f"{benchmark} benchmark factors not in the main sample: {absent}")

    root = project_root()
    estimates = {}
    for key, benchmarks in (("nomkt", BENCHMARKS), ("market", WITH_MARKET)):
        print(f"\n==== {', '.join(benchmarks)} ====")
        estimates[key] = estimate(hml, factor_frame, names, benchmarks,
                                  verify=(key == "nomkt"))
    dropped = {**estimates["nomkt"]["dropped"], **estimates["market"]["dropped"]}
    main_table, appendix_table = build_tables(estimates["nomkt"], estimates["market"],
                                              rank_note(dropped))
    for table, name in ((main_table, "Table_benchmark_alphas.tex"),
                        (appendix_table, "Table_benchmark_alphas_no_market.tex")):
        path = table.write(tb.tables_dir() / name, script="08_benchmark_alphas.py")
        print(f"\nwritten to {path.relative_to(root)}")

    print("\nCROSSED BENCHMARKS: GRS p-value by factor construction (columns) and test "
          "assets (rows)")
    for benchmarks, filename, label, with_market in (
            (BENCHMARKS, "Table_benchmark_crossed.tex", "tab:benchmark_crossed", False),
            (WITH_MARKET, "Table_benchmark_crossed_market.tex", "tab:benchmark_crossed_mkt", True)):
        results, n_obs, lags = crossed(hml, returns, names, benchmarks)
        for benchmark in benchmarks:
            for test_construction in TEST_TITLES:
                cells = [results[(benchmark, c, test_construction)] for c in CONSTRUCTIONS]
                print(f"  {benchmark}  {test_construction:16s} " + "   ".join(
                    f"{FACTOR_TITLES[c]:>6s}: p {x['grs_p']:.3f}, |a| {x['median_abs_alpha']:.2f}, "
                    f"R2 {x['median_r2']:6.1%}" for c, x in zip(CONSTRUCTIONS, cells)))
        table = crossed_table(benchmarks, results, n_obs, lags, with_market, label)
        path = table.write(tb.tables_dir() / filename, script="08_benchmark_alphas.py")
        print(f"  written to {path.relative_to(root)}  (T = {n_obs}, lags {lags})")

    print("\nEFFECT OF THE MARKET FACTOR: change from each benchmark to its augmented version")
    for small, large in zip(BENCHMARKS, WITH_MARKET):
        for c in CONSTRUCTIONS:
            a = estimates["nomkt"]["results"][(small, c)]
            b = estimates["market"]["results"][(large, c)]
            print(f"  {small} -> {large}  {c:16s} median |a| {a['median_abs_alpha']:5.2f} -> "
                  f"{b['median_abs_alpha']:5.2f}   median R2 {a['median_r2']:6.1%} -> "
                  f"{b['median_r2']:6.1%}   GRS p {a['grs_p']:.3f} -> {b['grs_p']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
