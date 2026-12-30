"""Descriptive figures: return correlations, sample composition, and HML risk and return.

Three figures that describe the data rather than test a model. Each is drawn from
``Data/commodity_panel.h5``, the same panel every table reads.

Figures written
---------------
===============================  =====================================
``Figure_return_correlations``   return correlations
``Figure_temporal_composition``  temporal composition
``Figure_hml_risk_return``       risk and return of the HML portfolios
===============================  =====================================

Each is written as PDF.

What each figure computes
-------------------------
* **Return correlations.** Pearson correlations of monthly excess returns over the
  main-sample window of ``/meta/sample``, each pair on the months in which both commodities
  have a return. Commodities are grouped by the sector map stored in ``/meta/commodities``,
  sectors in alphabetical order and commodities within a sector in the panel's column order.
  Black lines separate sectors. Cells of pairs with no month in common, whose correlation is
  undefined, are hatched rather than filled, because any gray level would read as a value.

* **Temporal composition.** Panel A is the share of commodities with a monthly return, from
  the first month in which any commodity has one. Panel B is the share of characteristics
  whose unadjusted high-minus-low portfolio has a return, from the first month in which any
  does. The run stops if the sector-wide or sector-adjusted coverage differs from the
  unadjusted one. Vertical lines mark the first month of each sample in ``/meta/sample``.
  Both panels share one horizontal axis.

* **Risk and return of the high-minus-low portfolios.** For each main-sample characteristic
  and each construction, the annualized mean return ``12 mu`` and the annualized volatility
  ``sqrt(12) sigma`` (population standard deviation), both in percent, and an appraisal
  ratio. The appraisal ratio is the alpha of the market model

      r_hml,t = a + b r_bench,t + e_t

  divided by the standard deviation of its residual, annualized, ``sqrt(12) a / sd(e)``,
  where ``r_bench`` is the equal-weighted average of the main-sample tercile portfolios of
  the same construction and ``sd(e)`` uses the residual degrees of freedom. The appraisal
  ratio sets both the gray level and the area of each marker. Every statistic uses the grid
  of complete months that ``lib.rppca.load_test_assets`` defines for the main sample.

  Axis limits start from a fixed range per panel, chosen so the three panels are legible at
  text width, and are widened outward to the next multiple of 2.5 if any characteristic falls
  outside it; widening is reported. The dashed line joins the lower-left and upper-right
  corners of each panel and is a visual guide only. It is not an iso-Sharpe line.

Console output
--------------
Average correlations within and across sectors and within three named groups of
commodities; for each sample in ``/meta/sample``, the counts of commodities and of
high-minus-low returns in its first month; and the annualized return, volatility and
appraisal ratio of each characteristic, with their medians by construction.

Characteristic labels
---------------------
Characteristics are labeled with the short spellings of ``LABELS``, the map
``12_figures_rppca.py`` also uses, so that a characteristic carries one name across every
figure.

Determinism
-----------
Nothing here is stochastic. The global ``SEED`` is fixed as a precaution only.

Run from anywhere::

    python code_package/16_descriptive_figures.py

Writes into ``Latex/FiguresNew/``. Nothing else is written, and the panel is opened
read-only.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from matplotlib import colormaps  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.labels import CHARACTERISTIC_LABELS  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402
from lib.rppca import CONSTRUCTIONS, MONTHS, PANEL, load_test_assets  # noqa: E402


SEED = 20260923

#: Short names for characteristics, shared by every figure.
LABELS: Dict[str, str] = CHARACTERISTIC_LABELS

#: Requested typeface, then a fallback chain for machines without it. The first installed
#: family is used and reported at run time. ``serif`` is matplotlib's generic alias and
#: always resolves.
FONT_CANDIDATES: Tuple[str, ...] = ("Bookman Old Style", "Bookman", "ITC Bookman",
                                    "DejaVu Serif", "serif")


def _resolve_font(candidates: Sequence[str] = FONT_CANDIDATES) -> str:
    """First installed family in ``candidates``, resolved once to keep the log quiet."""
    from matplotlib import font_manager

    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in installed or name in ("serif", "sans-serif", "monospace"):
            return name
    return "serif"


FONT_FAMILY = _resolve_font()


def label(name: str) -> str:
    """Short spelling of a characteristic, or the panel's own name if it has none."""
    return LABELS.get(name, name)


def _rc(size: float) -> Dict[str, object]:
    """Base rcParams: the resolved font family and a base size."""
    return {
        "font.family": FONT_FAMILY,
        "font.size": size,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": False,
        "axes.edgecolor": "black",
    }


def _panel_labels(fig, positions: Sequence[Tuple[float, float, str]], size: float) -> None:
    """Bold "Panel A" markers at fixed positions in figure coordinates."""
    for x, y, name in positions:
        fig.text(x, y, f"Panel {name}", fontsize=size, fontweight="bold",
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.1),
                 transform=fig.transFigure)


def _thin_spines(ax, width: float = 0.3) -> None:
    for spine in ax.spines.values():
        spine.set_linewidth(width)
        spine.set_color("black")


def figures_dir() -> Path:
    """``Latex/FiguresNew/``, the directory the manuscript includes generated figures from."""
    path = project_root() / "Latex" / "FiguresNew"
    path.mkdir(parents=True, exist_ok=True)
    return path

MAIN_SAMPLE = "main"

TITLES = {"unadjusted": "Unadjusted", "sector_wide": "Sector-wide",
          "sector_adjusted": "Sector-adjusted"}

#: Labels for the sample lines of the composition figure, keyed by ``/meta/sample``.
SAMPLE_LABELS = {"extended": "Larger sample", MAIN_SAMPLE: "Main sample",
                 "recent": "Shorter sample"}

#: Starting axis limits of the risk-return panels, (x_min, x_max, y_min, y_max), in percent.
SCATTER_LIMITS = {
    "unadjusted": (10.0, 20.0, -5.0, 12.5),
    "sector_wide": (15.0, 22.5, -7.5, 12.5),
    "sector_adjusted": (8.0, 16.0, -2.5, 7.5),
}
LIMIT_STEP = 2.5

#: Marker areas, in points squared, for the lowest and highest appraisal ratio in a panel.
MARKER_AREA = (5.0, 50.0)

#: Number of bins the legend's appraisal-ratio levels are chosen from.
LEGEND_BINS = 6

FILES = {
    "correlation": "Figure_return_correlations",
    "composition": "Figure_temporal_composition",
    "scatter": "Figure_hml_risk_return",
}


# ======================================================================================
# Data
# ======================================================================================
def load_inputs() -> Dict[str, object]:
    """Everything the three figures read from the panel, opened read-only."""
    with pd.HDFStore(project_root() / "Data" / PANEL, "r") as store:
        returns = store.select("/returns/monthly")
        commodities = store.select("/meta/commodities")
        windows = store.select("/meta/sample").set_index("sample")
        hml_full = {c: store.select(f"/hml/{c}") for c in CONSTRUCTIONS}
    assets, names, index = load_test_assets(MAIN_SAMPLE)
    hml = {c: hml_full[c][names].reindex(index) for c in CONSTRUCTIONS}
    for c, frame in hml.items():
        missing = int(frame.isna().sum().sum())
        if missing:
            raise ValueError(f"{missing} missing high-minus-low returns in {c} on the "
                             "main-sample grid")
    return {"returns": returns, "commodities": commodities, "windows": windows,
            "hml_full": hml_full, "assets": assets, "names": names, "index": index,
            "hml": hml}


def _save(fig, name: str) -> List[Path]:
    """Write the figure as PDF into the directory the manuscript reads from.

    The PDF carries no creation date, so that rerunning the script on the same panel
    reproduces the file byte for byte.
    """
    directory = figures_dir()
    pdf = directory / f"{name}.pdf"
    fig.savefig(pdf, bbox_inches="tight", dpi=300, format="pdf", backend="pdf",
                metadata={"CreationDate": None})
    plt.close(fig)
    return [pdf]


# ======================================================================================
# Return correlations
# ======================================================================================
def sector_order(commodities: pd.DataFrame, columns: Sequence[str]) -> Tuple[List[str],
                                                                               List[str]]:
    """Commodities grouped by sector, sectors alphabetical, panel order within a sector."""
    sectors = commodities.set_index("commodity")["sector"].str.strip()
    missing = [c for c in columns if c not in sectors.index]
    if missing:
        raise ValueError(f"no sector recorded for {missing}")
    order = sorted(columns, key=lambda c: (sectors[c], list(columns).index(c)))
    return order, [sectors[c] for c in order]


def return_correlations(returns: pd.DataFrame, window: pd.Series,
                        commodities: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Pairwise Pearson correlations over the sample window, in sector order."""
    sample = returns.loc[window["start"]:window["end"]]
    order, groups = sector_order(commodities, list(sample.columns))
    correl = sample[order].corr(method="pearson")
    return correl, groups


def plot_correlations(correl: pd.DataFrame, groups: Sequence[str]) -> List[Path]:
    """Heatmap with sector boundaries, sector names on the top and left edges."""
    n = len(correl)
    size = 12
    width = 6.5
    boundaries, centers, names = [], [], []
    start = 0
    for sector in dict.fromkeys(groups):
        count = sum(1 for g in groups if g == sector)
        if start > 0:
            boundaries.append(start)
        centers.append(start + count / 2)
        names.append(sector)
        start += count

    with plt.rc_context(_rc(size)):
        fig = plt.figure(figsize=(width, width))
        ax = fig.add_axes([0.12, 0.0, 0.88, 1.0])
        values = np.ma.masked_invalid(correl.to_numpy())
        cmap = colormaps["Greys"].with_extremes(bad="white")
        mesh = ax.pcolormesh(np.arange(n + 1), np.arange(n + 1), values, cmap=cmap,
                             vmin=-1, vmax=1, edgecolors="white", linewidth=0.3)
        for row, column in zip(*np.nonzero(values.mask)):
            ax.add_patch(Rectangle((column, row), 1, 1, facecolor="none",
                                   edgecolor="0.55", hatch="//////", linewidth=0))
        ax.set_xlim(0, n)
        ax.set_ylim(n, 0)
        ax.set_aspect("equal")
        for spine in ax.spines.values():
            spine.set_visible(False)

        ticks = np.arange(n) + 0.5
        ax.set_xticks(ticks)
        ax.set_xticklabels(correl.columns, rotation=90, ha="center", fontsize=size - 2)
        ax.set_yticks(ticks)
        ax.set_yticklabels(correl.index, rotation=0, va="center", fontsize=size - 2)
        ax.yaxis.tick_right()
        ax.tick_params(axis="both", length=3, width=0.5)

        for position in boundaries:
            ax.axvline(position, color="black", linewidth=0.5, zorder=5)
            ax.axhline(position, color="black", linewidth=0.5, zorder=5)
        for center, sector in zip(centers, names):
            ax.text(-0.1, center, sector, rotation=90, va="center", ha="right",
                    fontsize=size)
            ax.text(center, -0.1, sector, rotation=0, va="bottom", ha="center",
                    fontsize=size)

        cax = fig.add_axes([-0.01, 0.7, 0.01, 0.3])
        bar = fig.colorbar(mesh, cax=cax)
        levels = [-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1]
        bar.set_ticks(levels)
        bar.set_ticklabels([f"{v:g}" for v in levels])
        bar.ax.tick_params(length=2, width=0.5, labelsize=size)
        bar.outline.set_visible(False)

        return _save(fig, FILES["correlation"])


def correlation_summary(correl: pd.DataFrame, groups: Sequence[str]) -> pd.DataFrame:
    """Average within-sector and cross-sector correlation, per sector, over defined pairs."""
    values = correl.to_numpy()
    labels = np.asarray(groups)
    rows = []
    for sector in dict.fromkeys(groups):
        inside = labels == sector
        block = values[np.ix_(inside, inside)]
        off_diagonal = block[~np.eye(inside.sum(), dtype=bool)]
        rows.append({
            "sector": sector,
            "n": int(inside.sum()),
            "within": float(np.nanmean(off_diagonal)),
            "across": float(np.nanmean(values[np.ix_(inside, ~inside)])),
            "within_min": float(np.nanmin(off_diagonal)),
            "within_max": float(np.nanmax(off_diagonal)),
        })
    return pd.DataFrame(rows).set_index("sector")


def _block_mean(correl: pd.DataFrame, names: Sequence[str]) -> float:
    block = correl.loc[names, names].to_numpy()
    return float(np.nanmean(block[~np.eye(len(names), dtype=bool)]))


# ======================================================================================
# Temporal composition
# ======================================================================================
def coverage(returns: pd.DataFrame, hml: Dict[str, pd.DataFrame]) -> Tuple[pd.Series,
                                                                           pd.Series]:
    """Share of commodities with a return and of characteristics with an HML return, in %.

    Each series starts at the first month in which its count is positive.
    """
    for c in CONSTRUCTIONS[1:]:
        if not hml[c].notna().equals(hml[CONSTRUCTIONS[0]].notna()):
            raise ValueError(f"{c} high-minus-low coverage differs from the unadjusted one")
    commodities = returns.count(axis=1) / returns.shape[1] * 100
    portfolios = hml["unadjusted"].count(axis=1) / hml["unadjusted"].shape[1] * 100
    commodities = commodities.loc[commodities[commodities > 0].index[0]:]
    portfolios = portfolios.loc[portfolios[portfolios > 0].index[0]:]
    return commodities, portfolios


def plot_composition(commodities: pd.Series, portfolios: pd.Series,
                     windows: pd.DataFrame) -> List[Path]:
    """Two step plots of coverage over time, with the three sample starts marked."""
    width = 6.5
    regular, title_size = 10, 12
    first = min(commodities.index[0], portfolios.index[0])
    last = max(commodities.index[-1], portfolios.index[-1])
    pad = pd.DateOffset(years=2)
    decades = list(range((first.year // 10 + (first.year % 10 > 0)) * 10, last.year + 1, 10))
    top = max(commodities.max(), portfolios.max())
    marks = windows.sort_values("start")

    with plt.rc_context(_rc(regular)):
        fig, axes = plt.subplots(1, 2, figsize=(width, width / 1.618),
                                 constrained_layout=True)
        _panel_labels(fig, [(0.05, 0.92, "A"), (0.55, 0.92, "B")], 11)

        for ax, series, title in ((axes[0], commodities, "Commodity Futures"),
                                  (axes[1], portfolios, "Characteristic-managed Portfolios")):
            ax.plot(series.index, series.to_numpy(), color="grey", linestyle="-",
                    linewidth=0.5, drawstyle="steps-post")
            _thin_spines(ax)
            ax.tick_params(axis="both", labelsize=regular, width=0.3, colors="black")
            ax.set_title(title, fontsize=title_size, pad=15)
            ax.set_xlabel("Years", fontsize=regular, labelpad=5)
            ax.set_ylabel("Proportion of non-missing returns in %", fontsize=regular,
                          labelpad=5)
            ax.set_xticks([pd.Timestamp(f"{year}-01-01") for year in decades])
            ax.set_xticklabels(decades, rotation=0)
            ax.set_xlim(first - pad, last + pad)
            ax.set_ylim(0, int(top) + 5)
            ax.set_yticks(range(0, int(top) + 10, 10))
            ax.grid(True, linestyle="--", linewidth=0.3, alpha=0.5)

            for sample, row in marks.iterrows():
                ax.axvline(row["start"], color="black", linestyle="--", linewidth=0.3)
                ax.text(row["start"], 3.0,
                        f"{SAMPLE_LABELS.get(sample, sample)} - {row['start'].year}",
                        ha="right", va="bottom", fontsize=regular, color="black",
                        rotation=90)

        return _save(fig, FILES["composition"])


# ======================================================================================
# Risk and return of the high-minus-low portfolios
# ======================================================================================
def hml_statistics(hml: pd.DataFrame, assets: pd.DataFrame) -> pd.DataFrame:
    """Annualized mean, volatility and appraisal ratio of each high-minus-low portfolio."""
    benchmark = assets.mean(axis=1)
    exog = sm.add_constant(benchmark.rename("benchmark"))
    rows = []
    for name in hml.columns:
        series = hml[name]
        fit = sm.OLS(series, exog).fit()
        rows.append({
            "characteristic": name,
            "label": label(name),
            "return": series.mean() * MONTHS * 100,
            "volatility": series.std(ddof=0) * np.sqrt(MONTHS) * 100,
            "alpha": fit.params["const"] * MONTHS * 100,
            "beta": fit.params["benchmark"],
            "appraisal": fit.params["const"] / np.sqrt(fit.scale) * np.sqrt(MONTHS),
        })
    return pd.DataFrame(rows).set_index("label")


def _outward(value: float, step: float, up: bool) -> float:
    return (np.ceil if up else np.floor)(value / step) * step


def scatter_limits(stats: pd.DataFrame, construction: str) -> Tuple[Tuple[float, ...], bool]:
    """Starting limits, widened to the next multiple of ``LIMIT_STEP`` to hold every point."""
    x_min, x_max, y_min, y_max = SCATTER_LIMITS[construction]
    x, y = stats["volatility"], stats["return"]
    limits = (min(x_min, _outward(x.min(), LIMIT_STEP, False)),
              max(x_max, _outward(x.max(), LIMIT_STEP, True)),
              min(y_min, _outward(y.min(), LIMIT_STEP, False)),
              max(y_max, _outward(y.max(), LIMIT_STEP, True)))
    return limits, limits != SCATTER_LIMITS[construction]


def _legend_levels(low: float, high: float) -> Tuple[np.ndarray, List[str]]:
    """Round appraisal-ratio levels inside the observed range, and their labels."""
    levels = mticker.MaxNLocator(nbins=LEGEND_BINS).tick_values(low, high)
    levels = levels[(levels >= low) & (levels <= high)]
    step = float(np.min(np.diff(levels))) if len(levels) > 1 else 1.0
    decimals = next(d for d in range(6) if abs(round(step, d) - step) < 1e-9)
    return levels, [f"{v:.{decimals}f}" for v in levels + 0.0]


def plot_scatters(stats: Dict[str, pd.DataFrame],
                  limits: Dict[str, Tuple[float, ...]]) -> List[Path]:
    """Three panels of annualized return against volatility, one per construction."""
    width = 9.75
    cmap = colormaps["Greys"]

    with plt.rc_context(_rc(12)):
        fig, axes = plt.subplots(1, 3, figsize=(width, width / 3), constrained_layout=True)
        _panel_labels(fig, [(0.04, 0.91, "A"), (0.37, 0.91, "B"), (0.70, 0.91, "C")], 10)

        for position, (ax, construction) in enumerate(zip(axes, CONSTRUCTIONS)):
            frame = stats[construction]
            x_min, x_max, y_min, y_max = limits[construction]
            ratio = frame["appraisal"]
            norm = Normalize(vmin=ratio.min(), vmax=ratio.max())
            shade = np.asarray(norm(ratio.to_numpy()), dtype=float)
            area = MARKER_AREA[0] + shade * (MARKER_AREA[1] - MARKER_AREA[0])
            edge = 0.08 * np.sqrt(np.percentile(area, 10))

            ax.plot([x_min, x_max], [y_min, y_max], color="black", linestyle="--",
                    linewidth=0.3, alpha=0.7, zorder=1)
            ax.scatter(frame["volatility"], frame["return"], s=area,
                       c=cmap(shade), edgecolors="white",
                       linewidths=edge, zorder=2)
            for name, row in frame.iterrows():
                ax.annotate(name, (row["volatility"], row["return"]), xytext=(0, 5),
                            textcoords="offset points", ha="center", va="bottom", size=5,
                            color="black", alpha=0.7,
                            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none",
                                      alpha=0.5),
                            arrowprops=dict(arrowstyle="-", color="black", alpha=0.7,
                                            lw=0.3))

            _thin_spines(ax)
            ax.tick_params(axis="both", width=0.3, length=2, labelsize=12, colors="black")
            ax.grid(False)
            ax.set_title(TITLES[construction], pad=15, fontsize=14)
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            ax.set_ylabel("Return p.a. (%)" if position == 0 else "", fontsize=10)
            ax.set_xlabel("Volatility p.a. (%)" if position == 1 else "", fontsize=10)

            levels, texts = _legend_levels(ratio.min(), ratio.max())
            handles = [Line2D([], [], linestyle="", marker="o",
                              markersize=np.sqrt(MARKER_AREA[0] + norm(v)
                                                 * (MARKER_AREA[1] - MARKER_AREA[0])),
                              markerfacecolor=cmap(norm(v)), markeredgecolor="white",
                              markeredgewidth=edge, label=t)
                       for v, t in zip(levels, texts)]
            legend = ax.legend(handles=handles, title="Appraisal\nRatio", loc="lower left",
                               fontsize=8, title_fontsize=8, framealpha=0.9,
                               markerscale=0.8, frameon=True)
            legend.get_frame().set_linewidth(0.3)
            legend.get_frame().set_edgecolor("black")

        return _save(fig, FILES["scatter"])


# ======================================================================================
# Reporting
# ======================================================================================
def report_correlations(correl: pd.DataFrame, groups: Sequence[str],
                        window: pd.Series) -> None:
    print(f"\nRETURN CORRELATIONS --- {len(correl)} commodities, "
          f"{window['start']:%Y-%m} to {window['end']:%Y-%m}, pairwise complete months")
    summary = correlation_summary(correl, groups)
    print("\n  average pairwise correlation, within the sector and with the other sectors")
    print(f"  {'sector':20s} {'n':>3s} {'within':>8s} {'across':>8s} {'min':>7s} {'max':>7s}")
    for sector, row in summary.iterrows():
        print(f"  {sector:20s} {int(row['n']):3d} {row['within']:8.3f} {row['across']:8.3f} "
              f"{row['within_min']:7.3f} {row['within_max']:7.3f}")
    clusters = {
        "petroleum (Brent, WTI, Heating Oil, Gasoline)":
            ["Brent Crude Oil", "WTI Crude Oil", "Heating Oil", "Gasoline"],
        "precious metals (Gold, Silver, Platinum, Palladium)":
            ["Gold", "Silver", "Platinum", "Palladium"],
        "base metals (Copper, Aluminium, Zinc, Lead, Nickel)":
            ["Copper", "Aluminium", "Zinc", "Lead", "Nickel"],
    }
    print("\n  average pairwise correlation within named groups")
    for title, members in clusters.items():
        print(f"    {title:55s} {_block_mean(correl, members):.3f}")


def report_composition(commodities: pd.Series, portfolios: pd.Series,
                       hml_full: pd.DataFrame, windows: pd.DataFrame,
                       n_commodities: int) -> None:
    counts = hml_full.count(axis=1)
    print(f"\nTEMPORAL COMPOSITION --- Panel A: {n_commodities} commodities, "
          f"{commodities.index[0]:%Y-%m} to {commodities.index[-1]:%Y-%m}; Panel B: "
          f"{hml_full.shape[1]} characteristics, {portfolios.index[0]:%Y-%m} to "
          f"{portfolios.index[-1]:%Y-%m}")
    print(f"  {'sample':10s} {'start':>8s} {'commodities':>12s} {'HML returns':>12s} "
          f"{'/meta/sample':>13s}")
    for sample, row in windows.sort_values("start").iterrows():
        n_c = int(round(commodities.loc[row["start"]] * n_commodities / 100))
        n_p = int(counts.loc[row["start"]])
        print(f"  {sample:10s} {row['start']:%Y-%m} {n_c:12d} {n_p:12d} "
              f"{int(row['characteristics']):13d}")


def report_scatters(stats: Dict[str, pd.DataFrame], index: pd.DatetimeIndex,
                    widened: Dict[str, bool], limits: Dict[str, Tuple[float, ...]]) -> None:
    print(f"\nHML RISK AND RETURN --- {len(stats[CONSTRUCTIONS[0]])} characteristics, "
          f"{len(index)} months, {index[0]:%Y-%m} to {index[-1]:%Y-%m}")
    print(f"  {'':34s}" + "".join(f"{TITLES[c]:>17s}" for c in CONSTRUCTIONS))
    rows = (("median return p.a. (%)", "return", "median"),
            ("median volatility p.a. (%)", "volatility", "median"),
            ("median appraisal ratio", "appraisal", "median"))
    for title, column, how in rows:
        print(f"  {title:34s}" + "".join(f"{getattr(stats[c][column], how)():17.2f}"
                                         for c in CONSTRUCTIONS))
    for c in CONSTRUCTIONS:
        if widened[c]:
            print(f"  {TITLES[c]}: axis limits widened from {SCATTER_LIMITS[c]} to "
                  f"{limits[c]} to hold every characteristic")
    table = pd.concat({TITLES[c]: stats[c][["return", "volatility", "appraisal"]]
                       for c in CONSTRUCTIONS}, axis=1)
    print("\n  per characteristic: annualized return and volatility (%), appraisal ratio")
    print(table.sort_index().round(2).to_string())


# ======================================================================================
# Main
# ======================================================================================
def main() -> int:
    np.random.seed(SEED)
    data = load_inputs()
    windows = data["windows"]
    main_window = windows.loc[MAIN_SAMPLE]
    root = project_root()
    written: List[Path] = []

    print(f"typeface: {FONT_FAMILY}"
          + ("" if FONT_FAMILY == FONT_CANDIDATES[0]
             else f" ({FONT_CANDIDATES[0]} is not installed here)"))

    correl, groups = return_correlations(data["returns"], main_window, data["commodities"])
    written += plot_correlations(correl, groups)
    report_correlations(correl, groups, main_window)

    commodities, portfolios = coverage(data["returns"], data["hml_full"])
    written += plot_composition(commodities, portfolios, windows)
    report_composition(commodities, portfolios, data["hml_full"]["unadjusted"], windows,
                       data["returns"].shape[1])

    stats, limits, widened = {}, {}, {}
    for c in CONSTRUCTIONS:
        stats[c] = hml_statistics(data["hml"][c], data["assets"][c])
        limits[c], widened[c] = scatter_limits(stats[c], c)
    written += plot_scatters(stats, limits)
    report_scatters(stats, data["index"], widened, limits)

    print("\nwritten:")
    for path in written:
        print(f"  {path.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
