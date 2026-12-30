"""Effective dimensionality of the characteristic set and the test-asset space.

Four parts.

1. **Dimensionality of the characteristic set.** The eigenvalue spectrum of the correlation
   matrix of the unadjusted high-minus-low returns of the main-sample characteristics, and of
   the average cross-sectional correlation matrix of the ranked signals themselves.

2. **Dimensionality of the test-asset space.** The eigenvalue spectrum of the covariance
   matrix of the tercile portfolios, separately for each of the three constructions.

3. **Clusters.** The characteristics are clustered by average linkage on ``1 - |rho|`` of
   their unadjusted high-minus-low returns and cut at ``|rho| >= CUT``. One representative
   is taken per cluster, the medoid.

4. **Headline results on the representatives.** Computed on the representatives alone, and
   on ``DRAWS`` sets that draw one member of each cluster at random: the share of
   characteristics whose unadjusted return is more closely related to its sector-wide than
   to its sector-adjusted component, under terciles and under linear weights
   (``23_linear_decomposition.py``); the GRS tests against the benchmarks with the
   market factor (``lib.benchmarks.WITH_MARKET``); and the pricing of the unadjusted
   tercile portfolios by RP-PCA factors extracted from each construction, as in
   ``Table_common_test_assets.tex`` (``lib.common_pricing``).

Writes ``Table_effective_dimension`` to ``Latex/TablesNew/`` and the dendrogram
``Figure_dendrogram`` to ``Latex/FiguresNew/``.

Two summaries of a spectrum are computed:

    ER(a) = min{ k : sum_{l<=k} lambda_l / sum_l lambda_l >= a }      at a = 0.90
    PR    = (sum_l lambda_l)^2 / sum_l lambda_l^2 = tr(S)^2 / tr(S^2)

Effective rank counts how many components span 90% of the variance. The participation ratio
is a smooth alternative that does not depend on a threshold: it equals N for N equal
eigenvalues and 1 when one eigenvalue dominates.

Signs
-----
Every statistic here is unaffected by the orientation of a characteristic. Flipping a sign
negates a return series, which is an orthogonal transformation of the covariance matrix and
leaves its eigenvalues unchanged, and clustering uses absolute correlation.

The random draws use a generator seeded with ``SEED``; nothing else is stochastic.

Run from anywhere::

    python code_package/07_effective_dimension.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import tables as tb  # noqa: E402
from lib.benchmarks import WITH_MARKET, benchmark_factors  # noqa: E402
from lib.common_pricing import price, rp_pca  # noqa: E402
from lib.inference import grs_full_rank  # noqa: E402
from lib.labels import CHARACTERISTIC_LABELS  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402

PANEL = "commodity_panel.h5"
SAMPLE = ("1987-03-31", "2024-06-30")
CONSTRUCTIONS = ("unadjusted", "sector_wide", "sector_adjusted")
DECOMPOSED = ("sector_wide", "sector_adjusted")
ALPHA = 0.90
MONTHS = 12


def newey_west_lags(n_obs: int) -> int:
    """Rule-of-thumb Newey-West bandwidth, ``floor(4 (T/100)^(2/9))``."""
    return int(np.floor(4 * (n_obs / 100) ** (2 / 9)))

#: Cut applied to the correlation dendrogram. Two characteristics join a cluster when their
#: absolute return correlation is at least this, under average linkage.
CUT = 0.5

#: RP-PCA penalty and factor count of the common-test-asset pricing (``Table_common_test_assets.tex``).
OMEGA = 30.0
K_COMMON = 7

#: Random draws of one member per cluster, and their seed.
DRAWS = 2000
SEED = 20260920

TITLES = {"unadjusted": "Unadjusted", "sector_wide": "Sector-wide",
          "sector_adjusted": "Sector-adjusted"}

#: Output figure, the dendrogram of the characteristic clusters.
FIGURE = "Figure_dendrogram"


def effective_rank(eigenvalues: np.ndarray, alpha: float = ALPHA) -> int:
    """Number of components carrying ``alpha`` of the total variance."""
    ordered = np.sort(eigenvalues)[::-1]
    return int(np.searchsorted(np.cumsum(ordered) / ordered.sum(), alpha) + 1)


def participation_ratio(eigenvalues: np.ndarray) -> float:
    """``tr(S)^2 / tr(S^2)``, a threshold-free count of contributing directions."""
    return float(eigenvalues.sum() ** 2 / (eigenvalues ** 2).sum())


def spectrum(matrix: pd.DataFrame) -> Tuple[np.ndarray, int, float]:
    """Eigenvalues of a symmetric matrix, with its effective rank and participation ratio."""
    values = np.linalg.eigvalsh(matrix.to_numpy())
    values = np.clip(values, 0.0, None)
    return values, effective_rank(values), participation_ratio(values)


def signal_correlation(signals: Dict[str, pd.DataFrame], names: List[str]) -> pd.DataFrame:
    """Average cross-sectional correlation between the ranked signals of each pair.

    For each month the cross-section of commodities is correlated between two
    characteristics, and the result is averaged over months. This measures whether two
    characteristics rank commodities the same way.
    """
    # The signals are aligned onto a common grid of months and commodities before any pair
    # is correlated.
    frames = {n: signals[n].loc[SAMPLE[0]:SAMPLE[1]] for n in names}
    index = frames[names[0]].index
    columns = frames[names[0]].columns
    for frame in frames.values():
        index = index.union(frame.index)
        columns = columns.union(frame.columns)
    out = np.eye(len(names))
    arrays = {n: f.reindex(index=index, columns=columns).to_numpy() for n, f in frames.items()}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            x, y = arrays[names[a]], arrays[names[b]]
            rows = []
            for t in range(len(index)):
                xt, yt = x[t], y[t]
                ok = ~np.isnan(xt) & ~np.isnan(yt)
                if ok.sum() >= 10:
                    xs, ys = xt[ok], yt[ok]
                    if xs.std() > 0 and ys.std() > 0:
                        rows.append(np.corrcoef(xs, ys)[0, 1])
            out[a, b] = out[b, a] = np.mean(rows) if rows else 0.0
    return pd.DataFrame(out, index=names, columns=names)


def cluster(corr: pd.DataFrame, cut: float) -> Tuple[pd.Series, np.ndarray]:
    """Average-linkage clusters on the distance ``1 - |rho|``.

    Absolute correlation is used so that a characteristic and its exact negative fall in the
    same cluster: they carry one signal, not two. This also makes the clustering invariant
    to the orientation of each characteristic.
    """
    distance = 1.0 - corr.abs().to_numpy()
    np.fill_diagonal(distance, 0.0)
    distance = (distance + distance.T) / 2.0
    tree = linkage(squareform(distance, checks=False), method="average")
    labels = fcluster(tree, t=1.0 - cut, criterion="distance")
    return pd.Series(labels, index=corr.index, name="cluster"), tree


def representatives(corr: pd.DataFrame, labels: pd.Series) -> List[str]:
    """One characteristic per cluster: the medoid, then alphabetical order to break ties.

    The medoid is the member with the highest average absolute correlation to the rest of its
    cluster, so it is the member that best stands in for the others.
    """
    picked = []
    for label in sorted(labels.unique()):
        members = list(labels.index[labels == label])
        if len(members) == 1:
            picked.append(members[0])
            continue
        block = corr.loc[members, members].abs()
        scores = (block.sum(axis=1) - 1.0) / (len(members) - 1)
        best = scores.max()
        picked.append(sorted(scores.index[scores >= best - 1e-12])[0])
    return sorted(picked)


def _fit(y: pd.Series, X: pd.DataFrame):
    frame = pd.concat([y.rename("y"), X], axis=1).dropna()
    if len(frame) < 60:
        return None
    res = sm.OLS(frame["y"], sm.add_constant(frame[X.columns])).fit(
        cov_type="HAC", cov_kwds={"maxlags": newey_west_lags(len(frame))})
    return {"a": abs(res.params["const"] * MONTHS * 100),
            "t": abs(res.tvalues["const"]), "r2": res.rsquared}


def spanning_statistics(hml: Dict[str, pd.DataFrame], names: List[str]) -> pd.DataFrame:
    """Univariate spanning R-squared of each component, as in ``04_spanning.py``, for the
    characteristics with at least 60 months in all three spanning regressions."""
    rows = []
    for n in names:
        y = hml["unadjusted"][n]
        sw = hml["sector_wide"][n].rename("SW")
        sa = hml["sector_adjusted"][n].rename("SA")
        a, b, c = _fit(y, sw.to_frame()), _fit(y, sa.to_frame()), _fit(y, pd.concat([sw, sa], axis=1))
        if a and b and c:
            rows.append({"characteristic": n, "r2_sw": a["r2"], "r2_sa": b["r2"]})
    return pd.DataFrame(rows)


# ======================================================================================
# Headline results on a set of characteristics
# ======================================================================================
def linear_shares(linear: Dict[str, pd.DataFrame], names: List[str]) -> pd.Series:
    """Sector-wide share of the unadjusted linear-weight return variance, by characteristic.

    ``theta_SW = [Var(r_SW) + Cov(r_SW, r_SA)] / Var(r_U)``, as in ``23_linear_decomposition.py``.
    """
    out = {}
    for n in names:
        frame = pd.DataFrame({c: linear[c][n] for c in CONSTRUCTIONS}).dropna()
        cov = np.cov(frame["sector_wide"], frame["sector_adjusted"], ddof=1)[0, 1]
        out[n] = (frame["sector_wide"].var(ddof=1) + cov) / frame["unadjusted"].var(ddof=1)
    return pd.Series(out)


def benchmark_grs(hml: Dict[str, pd.DataFrame], names: List[str],
                  factor_frame: pd.DataFrame) -> Dict[Tuple[str, str], float]:
    """GRS p-value of each construction's HML panel against each benchmark in ``WITH_MARKET``.

    As in ``08_benchmark_alphas.py``: characteristics in the benchmark are excluded from the
    test assets, the panel is balanced across the three constructions and the factors, and
    the test runs on a maximal linearly independent subset of the test assets.
    """
    out = {}
    for benchmark, factor_names in WITH_MARKET.items():
        test_names = [n for n in names if n not in factor_names]
        blocks = [hml[c][test_names].add_prefix(f"{c}:") for c in CONSTRUCTIONS]
        frame = pd.concat(blocks + [factor_frame[factor_names].add_prefix("F:")],
                          axis=1).dropna()
        factors = frame[[f"F:{f}" for f in factor_names]]
        for c in DECOMPOSED:
            test = frame[[f"{c}:{n}" for n in test_names]]
            out[(benchmark, c)] = grs_full_rank(test, factors)[1]
    return out


def common_pricing(legs: Dict[str, Dict[int, pd.DataFrame]], names: List[str],
                   k: int = K_COMMON) -> Dict[str, float]:
    """Cross-sectional R-squared (%) on the unadjusted tercile portfolios of ``names``.

    Factors are extracted by RP-PCA (``OMEGA``, ``k`` factors) from the tercile portfolios
    of each construction and price the unadjusted ones, as in the common-test-asset table
    (``lib.common_pricing``). The panel is balanced across the three constructions and
    returns are annualized before extraction.
    """
    panels = {c: pd.DataFrame({f"{n}_P{j}": legs[c][j][n] for n in names for j in (1, 2, 3)})
              for c in CONSTRUCTIONS}
    months = panels["unadjusted"].dropna().index
    for frame in panels.values():
        months = months.intersection(frame.dropna().index)
    scaled = {c: panels[c].loc[months].to_numpy() * MONTHS for c in CONSTRUCTIONS}
    out = {}
    for c in DECOMPOSED:
        factors, loadings = rp_pca(scaled[c], OMEGA, k)
        out[c] = price(scaled["unadjusted"], factors, loadings)["r2"] * 100
    return out


def headline(hml, legs, stats: pd.DataFrame, theta: pd.Series,
             names: List[str], factor_frame: pd.DataFrame) -> Dict[str, float]:
    """Headline statistics over ``names``: the comovement and linear-weight counts, the
    common-test-asset R-squared and the benchmark GRS p-values."""
    block = stats.loc[names]
    grs_p = benchmark_grs(hml, names, factor_frame)
    r2 = common_pricing(legs, names)
    out = {
        "n": len(names),
        "comovement": int((block.r2_sw > block.r2_sa).sum()),
        "linear": int((theta.loc[names] > 0.5).sum()),
    }
    for c in DECOMPOSED:
        out[f"r2_common_{c}"] = r2[c]
    for (benchmark, c), p in grs_p.items():
        out[f"grs_{benchmark}_{c}"] = p
    return out


# ======================================================================================
# Outputs
# ======================================================================================
def dendrogram_figure(tree: np.ndarray, names: List[str]) -> List[Path]:
    """The average-linkage dendrogram with the stated cut, written to ``Latex/FiguresNew``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import dendrogram

    directory = project_root() / "Latex" / "FiguresNew"
    directory.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "serif", "font.size": 8,
                         "axes.edgecolor": "black", "figure.facecolor": "white"}):
        fig, ax = plt.subplots(figsize=(6.5, 3.4), constrained_layout=True)
        dendrogram(tree, labels=[CHARACTERISTIC_LABELS.get(n, n) for n in names], ax=ax,
                   color_threshold=1.0 - CUT, above_threshold_color="black",
                   leaf_font_size=7.5)
        for line in ax.collections:
            line.set_color("dimgray")
        ax.axhline(1.0 - CUT, color="black", linewidth=0.6, linestyle="--")
        ax.set_ylabel("1 - |correlation|")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        path = directory / f"{FIGURE}.pdf"
        fig.savefig(path, bbox_inches="tight", dpi=300, metadata={"CreationDate": None})
        plt.close(fig)
    return [path]


def _count(k: int, n: int, p: float | None = None) -> str:
    text = f"{k} of {n}"
    if p is None:
        return text
    return f"{text} (<0.001)" if p < 0.001 else f"{text} ({p:.3f})"


def write_table(spectra: List[Tuple[str, int, int, float, float]], n_clusters: int,
                full: Dict[str, float], reps: Dict[str, float],
                draws: pd.DataFrame) -> Path:
    """``Table_effective_dimension.tex``: dimensionality, and headline results on
    representatives."""
    def binom(k, n):
        return binomtest(int(k), int(n), 0.5).pvalue

    def band(column, dp=0):
        lo, hi = draws[column].quantile([0.05, 0.95])
        fmt = (lambda v: f"{v:.{dp}f}")
        return f"{fmt(lo)}--{fmt(hi)}"

    caption = (
        "Panel~A reports, for each matrix, the number of series $N$, the effective rank "
        "ER(90\\%), the smallest number of eigenvalues accounting for 90\\% of their sum, the "
        "participation ratio $\\mathrm{PR} = \\mathrm{tr}(S)^2/\\mathrm{tr}(S^2)$, and the "
        "share of the largest eigenvalue. The characteristic set is measured by the "
        "correlation matrix of the unadjusted high-minus-low returns and by the average "
        "monthly cross-sectional correlation of the ranked signals; the test-asset space by "
        "the covariance matrix of the tercile portfolios of each construction. Panel~B "
        "clusters the characteristics by average linkage on $1 - |\\rho|$ of their "
        "high-minus-low returns, joining characteristics whose absolute correlation is at "
        f"least {CUT} ({n_clusters} clusters), and recomputes the headline results on one "
        "representative per cluster, the member with the highest average absolute "
        "correlation with the rest of its cluster. The first two rows count the "
        "characteristics whose unadjusted return is more closely related to its "
        "sector-wide than to its sector-adjusted component, under the tercile construction "
        "(univariate $R^2$) and under linear weights ($\\theta^{SW} > \\theta^{SA}$), with the "
        "exact two-sided binomial $p$-value against one half in parentheses. The GRS rows "
        "report the $p$-value of the joint test that the intercepts of the high-minus-low "
        "portfolios against each benchmark with the commodity market factor (4- and "
        "6-factor) are zero. The last rows report the "
        "cross-sectional $R^2$ (\\%) with which RP-PCA factors ($\\omega = 30$, $K = 7$) "
        "extracted from the sector-wide and sector-adjusted tercile portfolios price the "
        "unadjusted ones, as in Table~5 of the main text. The last column reports the 5th to 95th percentiles "
        f"over {len(draws):,} sets that draw one member of each cluster at random. "
        "Sample: March 1987 to June 2024."
    )
    table = tb.Table("lcccc", caption=caption, label="tab:effective_dimension",
                     title="Effective dimension and cluster representatives.",
                     placement="t!")
    table.panel("Panel A: Dimensionality")
    table.header(["", "$N$", "ER(90\\%)", "PR", "Largest eigenvalue (\\%)"])
    table.rule()
    for label, n, er, pr, top in spectra:
        table.row(label, [f"{n}", f"{er}", pr, tb.pct(top)], dp=1)
    table.rule()
    table.panel("Panel B: Headline results")
    table.header(["", "All", "Representatives", "Random draws", ""])
    table.rule()
    nf, nr = int(full["n"]), int(reps["n"])
    table.row("Characteristics", [f"{nf}", f"{nr}", f"{nr}", ""])
    table.row("Sector-wide $R^2$ larger, terciles",
              [_count(full["comovement"], nf, binom(full["comovement"], nf)),
               _count(reps["comovement"], nr, binom(reps["comovement"], nr)),
               band("comovement"), ""])
    table.row("$\\theta^{SW} > \\theta^{SA}$, linear weights",
              [_count(full["linear"], nf, binom(full["linear"], nf)),
               _count(reps["linear"], nr, binom(reps["linear"], nr)),
               band("linear"), ""])
    for benchmark in WITH_MARKET:
        for c, tag in (("sector_wide", "sector-wide"), ("sector_adjusted", "sector-adjusted")):
            column = f"grs_{benchmark}_{c}"
            table.row(f"GRS $p$, {benchmark}, {tag}",
                      [full[column], reps[column], band(column, 3), ""], dp=3)
    for c, tag in (("sector_wide", "sector-wide"), ("sector_adjusted", "sector-adjusted")):
        column = f"r2_common_{c}"
        table.row(f"Common test assets $R^2$, {tag} factors",
                  [full[column], reps[column], band(column, 1), ""], dp=1)
    path = tb.tables_dir() / "Table_effective_dimension.tex"
    path.write_text(tb.resized(table.render(script=Path(__file__).name)))
    return path


def main() -> int:
    path = project_root() / "Data" / PANEL
    with pd.HDFStore(path, "r") as store:
        members = store.select("/meta/membership").astype(bool)
        hml = {c: store.select(f"/hml/{c}").loc[SAMPLE[0]:SAMPLE[1]] for c in CONSTRUCTIONS}
        linear = {c: store.select(f"/hml_linear/{c}").loc[SAMPLE[0]:SAMPLE[1]]
                  for c in CONSTRUCTIONS}
        names = [n for n in members.index[members["main"]] if n in hml["unadjusted"].columns]
        signals = {n: store.select(f"/characteristics/{n}") for n in names}
        legs = {c: {k: store.select(f"/test_assets/{c}_P{k}").loc[SAMPLE[0]:SAMPLE[1]]
                    for k in (1, 2, 3)} for c in CONSTRUCTIONS}
        returns = store.select("/returns/monthly").loc[SAMPLE[0]:SAMPLE[1]]
    factor_frame = benchmark_factors(hml["unadjusted"], returns)

    print(f"{len(names)} main-sample characteristics, {SAMPLE[0][:7]} to {SAMPLE[1][:7]}\n")
    spectra: List[Tuple[str, int, int, float, float]] = []

    # ---- 1. the characteristic set ------------------------------------------------------
    print("1. DIMENSIONALITY OF THE CHARACTERISTIC SET")
    ret_corr = hml["unadjusted"][names].corr()
    sig_corr = signal_correlation(signals, names)
    print(f"   {'matrix':34s} {'N':>4s} {'ER(90%)':>8s} {'PR':>7s} {'top':>7s}")
    for label, table_label, corr in (
            ("HML return correlations", "HML returns, correlation", ret_corr),
            ("ranked-signal cross-sectional corr.", "Ranked signals, correlation", sig_corr)):
        values, er, pr = spectrum(corr)
        top = np.sort(values)[::-1][0] / values.sum()
        print(f"   {label:34s} {len(corr):4d} {er:8d} {pr:7.1f} {top:7.1%}")
        spectra.append((table_label, len(corr), er, pr, top))

    # ---- 2. the test-asset space --------------------------------------------------------
    print("\n2. DIMENSIONALITY OF THE TEST-ASSET SPACE")
    print(f"   {'construction':20s} {'assets':>7s} {'ER(90%)':>8s} {'PR':>7s} {'top eigenvalue':>15s}")
    for c in CONSTRUCTIONS:
        assets = pd.concat({f"P{k}": legs[c][k][names] for k in (1, 2, 3)}, axis=1)
        assets.columns = [f"{n}_{k}" for k, n in assets.columns]
        # Complete cases only: a pairwise-complete covariance need not be positive
        # semidefinite, which would put spurious structure in the tail of the spectrum.
        cov = assets.dropna().cov()
        values, er, pr = spectrum(cov)
        share = np.sort(values)[::-1][0] / values.sum()
        print(f"   {c:20s} {cov.shape[0]:7d} {er:8d} {pr:7.1f} {share:14.1%}")
        spectra.append((f"Test assets, {TITLES[c].lower()}, covariance", cov.shape[0], er, pr,
                        share))

    # ---- 3. clusters ---------------------------------------------------------------------
    print("\n3. CLUSTERS OF THE CHARACTERISTIC SET, average linkage on 1 - |rho| of HML returns")

    labels, tree = cluster(ret_corr, CUT)
    reps = representatives(ret_corr, labels)
    print(f"\n   at |rho| >= {CUT}: {labels.nunique()} clusters over {len(names)} characteristics")

    # ---- 4. headline results on representatives -------------------------------------------
    stats = spanning_statistics(hml, names).set_index("characteristic")
    theta = linear_shares(linear, names)
    full = headline(hml, legs, stats, theta, names, factor_frame)
    red = headline(hml, legs, stats, theta, reps, factor_frame)

    rng = np.random.default_rng(SEED)
    by_cluster = [list(labels.index[labels == c]) for c in sorted(labels.unique())]
    draws = pd.DataFrame([
        headline(hml, legs, stats, theta,
                 sorted(m[rng.integers(len(m))] for m in by_cluster), factor_frame)
        for _ in range(DRAWS)])

    def show(title, column, fmt):
        lo, hi = draws[column].quantile([0.05, 0.95])
        print(f"   {title:44s} {fmt(full[column]):>9s} {fmt(red[column]):>9s}   "
              f"{fmt(lo)} / {fmt(hi)}")

    print(f"\n4. HEADLINE RESULTS: all characteristics, medoid representatives, and "
          f"{DRAWS} random draws of one member per cluster (5th / 95th)")
    print(f"   {'':44s} {'all':>9s} {'medoids':>9s}   draws")
    as_int = lambda v: f"{v:.0f}"  # noqa: E731
    show("characteristics", "n", as_int)
    show("sector-wide R2 larger (terciles)", "comovement", as_int)
    show("theta_SW > theta_SA (linear weights)", "linear", as_int)
    for benchmark in WITH_MARKET:
        for c in DECOMPOSED:
            show(f"GRS p, {benchmark}, {c}", f"grs_{benchmark}_{c}", lambda v: f"{v:.3f}")
    for c in DECOMPOSED:
        show(f"common R2 (%), {c} factors, K = {K_COMMON}", f"r2_common_{c}",
             lambda v: f"{v:.1f}")

    for tag, d in (("all", full), ("medoids", red)):
        n = int(d["n"])
        print(f"   binomial p ({tag}): terciles {binomtest(int(d['comovement']), n, 0.5).pvalue:.4f}, "
              f"linear {binomtest(int(d['linear']), n, 0.5).pvalue:.4f}")
    n_c = labels.nunique()
    print(f"   draws in which sector-adjusted factors price better than sector-wide: "
          f"{(draws['r2_common_sector_adjusted'] > draws['r2_common_sector_wide']).mean():.0%}")

    table_path = write_table(spectra, n_c, full, red, draws)
    figure_paths = dendrogram_figure(tree, list(ret_corr.index))
    root = project_root()
    print("\nwritten:")
    for p in [table_path, *figure_paths]:
        print(f"  {p.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
