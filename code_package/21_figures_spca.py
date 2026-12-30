"""Supervised PCA figures.

Estimates supervised PCA (SPCA) once for each main-sample characteristic taken as a candidate
observable factor, in each of the three constructions, with the estimator in ``lib/spca.py``,
and draws every SPCA figure from those estimates, so that all of them describe the same fits.

Figures written
---------------
==================================  ==============================
``Figure_spca_explained_variance``  strength of the latent factors
``Figure_spca_risk_premia``         risk premium estimates
``Figure_spca_out_of_sample_r2``    out-of-sample R-squared
``Figure_spca_sharpe_ratios``       out-of-sample Sharpe ratios
==================================  ==============================

Each is written as PDF.

Inputs and estimation
---------------------
* Test assets: the tercile portfolios of the main-sample characteristics, one set per
  construction, on the grid of complete months of ``lib.rppca.load_test_assets("main")``.
* Candidate observable factors: the high-minus-low returns of the same construction, on the
  same months. Each factor is estimated against the test assets of its own construction.
* Monthly decimal returns; nothing is annualized before estimation.
* At every SPCA step the top decile of the test assets by absolute correlation with the
  (residual) factor is retained, for every factor and every ``K = 1, ..., 7``.
* In-sample quantities (explained variance, risk premia) are estimated on the full sample.
  Out-of-sample quantities (R-squared, Sharpe ratios) follow the recursive expanding-window
  protocol of ``lib/spca.py``: a first window of 120 months, then each month is priced and
  hedged by SPCA re-estimated on every earlier month.

What each figure computes
-------------------------
* **Strength of the SPCA latent factors.** For each candidate factor, SPCA with
  ``K = 7`` yields one eigenvalue per step, the squared leading singular value of the
  selected residual returns. Each bar stacks the seven eigenvalues as percentages of their
  sum, so every bar ends at 100 and a segment is the share of the seven-factor variance
  captured by that factor. The first row, ``PCA``, applies the same normalization to the
  seven largest eigenvalues of the sample covariance matrix of the construction's test
  assets. Rows are ordered alphabetically by characteristic label, after the PCA row.
* **Risk premium estimates.** ``|mean(g) - Gamma_K|``, the absolute difference
  between the factor's average excess return and its SPCA risk premium with ``K`` latent
  factors, that is the absolute SPCA pricing error, annualized (times 12) and in percent,
  for ``K = 1, 2, 3, 6, 7``. Each panel has its own gray scale, from its smallest to its
  largest cell; the last row is the median across characteristics.
* **Out-of-sample R-squared of the hedging portfolios.** ``R^2_OOS`` of the
  recursively estimated mimicking portfolio of each factor, for ``K = 1, 2, 3, 6, 7``,
  defined in ``lib/spca.py``: one minus the sum of squared out-of-sample hedging errors over
  the sum of squared deviations of the factor from its historical mean. The gray scale runs
  from 0 to 1 in all panels; negative values are drawn as 0. The last row is the median.
* **Out-of-sample Sharpe ratios of SPCA against the observable factor.** For each
  factor and ``K``, the spread between the annualized out-of-sample Sharpe ratio of the
  recursively estimated SPCA SDF with ``K`` latent factors and that of the recursively
  estimated mean-variance position in the observable factor itself. Bars stack the spread at
  ``K = 1`` and then the change in the spread from ``K - 1`` to ``K``, so the bar's end is
  the spread at ``K = 7`` when all segments are positive. Positive and negative segments are
  stacked separately from zero, positive to the right and negative to the left. A black
  diamond marks the spread at ``K = 7``, the sum of all segments. The gray scale is lighter
  than in the explained-variance figure, so that the diamond is visible on every segment.

Console output
--------------
The run prints, for each construction: for the explained variance the median and extreme
first-factor shares, the median two-factor share, the median share of factors four to seven,
and the PCA row; for the risk premia the median absolute pricing error by ``K`` and the
largest at ``K = 1``; for the R-squared the median ``R^2_OOS`` by ``K``; for the Sharpe ratios
the median spread by ``K``, the characteristics at or below zero, and the median Sharpe ratios
of the observable factor and of the SPCA SDF. It also prints the table behind each panel.

Computation
-----------
The factor-by-construction estimations are independent and are spread over worker
processes. Each worker runs single-threaded linear algebra, so the results do not depend on
the number of workers or on the machine's thread settings.

Determinism
-----------
Nothing here is stochastic.

Run from anywhere::

    python code_package/21_figures_spca.py

Writes into ``Latex/FiguresNew/``. Nothing else is written, and the panel is opened read-only.
"""

from __future__ import annotations

import os

# Single-threaded linear algebra in this process and in the workers it starts: the work is
# parallel across factors instead, and floating-point results do not depend on thread counts.
for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                  "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Dict, List, Sequence, Tuple  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import colormaps  # noqa: E402
from matplotlib.colors import Normalize, to_rgb  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import spca  # noqa: E402
from lib.labels import CHARACTERISTIC_LABELS  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402
from lib.rppca import CONSTRUCTIONS, PANEL, load_test_assets  # noqa: E402

MAIN_SAMPLE = "main"

#: Latent factors estimated; the explained-variance and Sharpe-ratio figures stack all of them.
K_MAX = spca.K_MAX

#: Factor counts shown as columns in the risk-premium and R-squared heatmaps.
HEATMAP_COLUMNS: Tuple[int, ...] = (1, 2, 3, 6, 7)

#: Annualization and percent scaling of the pricing errors.
MONTHS = 12
PCT = 100

#: Worker processes for the factor-by-factor estimation.
WORKERS = max(1, (os.cpu_count() or 2) - 1)

TITLES = {"unadjusted": "Unadjusted", "sector_wide": "Sector-wide",
          "sector_adjusted": "Sector-adjusted"}

#: Label of the explained-variance row that applies the same normalization to plain PCA.
PCA_ROW = "PCA"

#: Label of the last row of the heatmaps, preceded by an empty spacer row.
MEDIAN_ROW = "Median"

#: Horizontal range of the Sharpe-ratio figure, widened outward to the next multiple of
#: ``SHARPE_STEP`` if a bar extends beyond it; any widening is reported.
SHARPE_LIMITS = (0.0, 1.75)
SHARPE_STEP = 0.25

#: Upper end of the Greys map used for the Sharpe-ratio segments, below 1 so that the darkest
#: segment stays light enough for the black diamond at the K_MAX spread to be seen on it.
SHARPE_DARKEST = 0.7

FILES = {
    "explained_variance": "Figure_spca_explained_variance",
    "risk_premia": "Figure_spca_risk_premia",
    "hedging_r2": "Figure_spca_out_of_sample_r2",
    "sharpe_ratios": "Figure_spca_sharpe_ratios",
}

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
    return CHARACTERISTIC_LABELS.get(name, name)


def figures_dir() -> Path:
    """``Latex/FiguresNew/``, the output directory, created if missing."""
    path = project_root() / "Latex" / "FiguresNew"
    path.mkdir(parents=True, exist_ok=True)
    return path


# ======================================================================================
# Data and estimation
# ======================================================================================
def load_panel() -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], List[str],
                          pd.DatetimeIndex]:
    """Test assets and high-minus-low returns of the main sample, on one grid of months."""
    assets, names, index = load_test_assets(MAIN_SAMPLE)
    with pd.HDFStore(project_root() / "Data" / PANEL, "r") as store:
        hml = {c: store.select(f"/hml/{c}")[names].reindex(index) for c in CONSTRUCTIONS}
    for c, frame in hml.items():
        missing = int(frame.isna().sum().sum())
        if missing:
            raise ValueError(f"{missing} missing high-minus-low returns in {c} on the "
                             "main-sample grid; SPCA needs a balanced panel")
    return assets, hml, names, index


def estimate(assets: Dict[str, pd.DataFrame], hml: Dict[str, pd.DataFrame],
             names: Sequence[str]) -> Dict[str, Dict[str, spca.FactorResult]]:
    """SPCA for every candidate factor and construction, ``K = 1 ... K_MAX``."""
    return spca.estimate_panel(assets, hml, names, CONSTRUCTIONS, k_max=K_MAX,
                               variance=False, workers=WORKERS)


# ======================================================================================
# Shared plotting helpers
# ======================================================================================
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
        "hatch.linewidth": 0.2,
        "hatch.color": "gray",
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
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


def _greys(n: int, top: float = 1.0) -> List[Tuple[float, float, float]]:
    """``n`` grays evenly spaced inside ``[0, top]`` of the Greys map, excluding both ends."""
    positions = np.linspace(0, top, n + 2)[1:-1]
    return [tuple(colormaps["Greys"](p)[:3]) for p in positions]


def _relative_luminance(color) -> float:
    """sRGB relative luminance, used to choose a readable annotation color on a cell."""
    rgb = np.asarray(to_rgb(color))
    rgb = np.where(rgb <= 0.03928, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return float(rgb @ np.array([0.2126, 0.7152, 0.0722]))


def _heatmap(ax, frame: pd.DataFrame, vmin: float, vmax: float, annot_size: float):
    """Annotated gray-scale heatmap, first row at the top; empty cells are left blank.

    Values outside ``[vmin, vmax]`` take the color of the nearer end of the scale. Each
    annotation is dark on light cells and white on dark ones.
    """
    cmap = colormaps["Greys"]
    norm = Normalize(vmin=vmin, vmax=vmax)
    values = frame.to_numpy(dtype=float)
    rows, cols = values.shape
    mesh = ax.pcolormesh(np.ma.masked_invalid(values), cmap=cmap, norm=norm,
                         edgecolors="white", linewidth=0.2)
    for i in range(rows):
        for j in range(cols):
            value = values[i, j]
            if np.isfinite(value):
                shade = cmap(norm(np.clip(value, vmin, vmax)))
                ax.text(j + 0.5, i + 0.5, f"{value:.2f}", ha="center", va="center",
                        fontsize=annot_size,
                        color=".15" if _relative_luminance(shade) > 0.408 else "white")
    ax.set_xlim(0, cols)
    ax.set_ylim(rows, 0)
    ax.set_xticks(np.arange(cols) + 0.5)
    ax.set_xticklabels([str(c) for c in frame.columns], rotation=0)
    ax.set_yticks(np.arange(rows) + 0.5)
    ax.set_yticklabels(frame.index, rotation=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(width=0.2, length=2)
    return mesh


def _with_median(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows sorted by label, then an empty spacer row and the column medians."""
    frame = frame.sort_index()
    spacer = pd.DataFrame(np.nan, index=[""], columns=frame.columns)
    median = frame.median().to_frame(MEDIAN_ROW).T
    return pd.concat([frame, spacer, median])


def _save(fig, name: str) -> List[Path]:
    """Write the figure as PDF, with no creation date."""
    directory = figures_dir()
    pdf = directory / f"{name}.pdf"
    fig.savefig(pdf, bbox_inches="tight", dpi=300, format="pdf", backend="pdf",
                metadata={"CreationDate": None})
    plt.close(fig)
    return [pdf]


def _line(title: str, values: Dict[str, str]) -> None:
    print(f"  {title:44s}" + "".join(f"{values[c]:>17s}" for c in CONSTRUCTIONS))


def _heading() -> None:
    print(f"  {'':44s}" + "".join(f"{TITLES[c]:>17s}" for c in CONSTRUCTIONS))


def _stacked_bars(ax, frame: pd.DataFrame, colors, hatches) -> Tuple[float, float]:
    """Horizontal stacked bars, one segment per column; returns the extent drawn.

    Positive and negative segments are stacked separately from zero.
    """
    y = np.arange(len(frame.index))
    positive = np.zeros(len(frame.index))
    negative = np.zeros(len(frame.index))
    for column_position, column in enumerate(frame.columns):
        values = frame[column].to_numpy(dtype=float)
        left = np.where(values >= 0, positive, negative)
        hatch = hatches.get(column_position, "")
        ax.barh(y, values, left=left, height=0.75, label=str(column),
                color=colors[column_position], edgecolor="gray", linewidth=0.3,
                hatch=hatch or None, alpha=0.85 if hatch else 1.0)
        positive = positive + np.where(values >= 0, values, 0.0)
        negative = negative + np.where(values < 0, values, 0.0)
    ax.set_yticks(y)
    ax.set_yticklabels(frame.index, rotation=0)
    ax.invert_yaxis()
    return float(negative.min()), float(positive.max())


# ======================================================================================
# Strength of the SPCA latent factors
# ======================================================================================
def explained_variance(results: Dict[str, spca.FactorResult], assets: pd.DataFrame,
                       names: Sequence[str]) -> pd.DataFrame:
    """Shares (%) of the ``K_MAX`` eigenvalues, one row per characteristic, PCA row first."""
    rows = {label(name): spca.eigenvalue_shares(results[name].fits[K_MAX].eigenvalues)
            for name in names}
    rows[PCA_ROW] = spca.eigenvalue_shares(spca.pca_eigenvalues(assets.to_numpy(), K_MAX))
    order = [PCA_ROW] + sorted(label(name) for name in names)
    frame = pd.DataFrame(rows, index=range(1, K_MAX + 1)).T.loc[order]
    frame.columns.name = "K"
    return frame


def plot_explained_variance(panels: Dict[str, pd.DataFrame]) -> List[Path]:
    """Three panels of stacked horizontal bars, one segment per latent factor."""
    colors = _greys(K_MAX)
    hatches = {1: "//////", 3: "oooooo", 5: "++++"}
    width = 6.5

    with plt.rc_context(_rc(10)):
        fig, axes = plt.subplots(1, 3, figsize=(width, width / 1.618),
                                 constrained_layout=True)
        _panel_labels(fig, [(0.06, 0.92, "A"), (0.40, 0.92, "B"), (0.72, 0.92, "C")], 10)
        for position, (ax, construction) in enumerate(zip(axes, CONSTRUCTIONS)):
            _stacked_bars(ax, panels[construction], colors, hatches)
            ax.set_xlim(0, 100)
            _thin_spines(ax)
            ax.tick_params(axis="x", labelsize=10, width=0.3)
            ax.tick_params(axis="y", labelsize=5, width=0.3)
            ax.set_title(TITLES[construction], fontsize=10, pad=25)
            ax.grid(True, axis="x", linestyle="--", linewidth=0.2, alpha=0.7)
            ax.grid(False, axis="y")
            ax.set_xlabel("Cumulative explained variance (%)" if position == 1 else "",
                          fontsize=10, labelpad=5)
            handles, labels_ = ax.get_legend_handles_labels()
            legend = ax.legend(handles[::-1], labels_[::-1], title=" Latent \nFactors",
                               loc="lower left", fontsize=6, title_fontsize=6,
                               framealpha=0.9, ncol=1, frameon=True)
            legend.get_frame().set_linewidth(0.3)
            legend.get_frame().set_edgecolor("black")
        return _save(fig, FILES["explained_variance"])


def report_explained_variance(panels: Dict[str, pd.DataFrame],
                              results: Dict[str, Dict[str, spca.FactorResult]]) -> None:
    """Summary statistics of the eigenvalue shares, and the table behind each panel."""
    print(f"\nEXPLAINED VARIANCE --- share (%) of each of the {K_MAX} eigenvalues in their sum, "
          f"SPCA with K = {K_MAX}, full sample")
    _heading()
    rows = {c: panels[c].drop(index=PCA_ROW) for c in CONSTRUCTIONS}
    first = {c: rows[c][1] for c in CONSTRUCTIONS}
    two = {c: rows[c][[1, 2]].sum(axis=1) for c in CONSTRUCTIONS}
    tail = {c: rows[c][list(range(4, K_MAX + 1))].sum(axis=1) for c in CONSTRUCTIONS}
    _line("first factor, median", {c: f"{first[c].median():.1f}" for c in CONSTRUCTIONS})
    _line("first factor, minimum", {c: f"{first[c].min():.1f}" for c in CONSTRUCTIONS})
    _line("  at", {c: first[c].idxmin() for c in CONSTRUCTIONS})
    _line("first factor, maximum", {c: f"{first[c].max():.1f}" for c in CONSTRUCTIONS})
    _line("  at", {c: first[c].idxmax() for c in CONSTRUCTIONS})
    _line("first two factors, median", {c: f"{two[c].median():.1f}" for c in CONSTRUCTIONS})
    _line(f"factors 4 to {K_MAX} together, median",
          {c: f"{tail[c].median():.1f}" for c in CONSTRUCTIONS})
    _line("PCA row, first component",
          {c: f"{panels[c].loc[PCA_ROW, 1]:.1f}" for c in CONSTRUCTIONS})
    _line("PCA row, first two components",
          {c: f"{panels[c].loc[PCA_ROW, [1, 2]].sum():.1f}" for c in CONSTRUCTIONS})
    any_result = next(iter(results[CONSTRUCTIONS[0]].values()))
    print(f"  test assets retained at every step: {any_result.n_select}")
    for c in CONSTRUCTIONS:
        print(f"\n  {TITLES[c]}: shares by latent factor")
        print(panels[c].round(1).to_string())


# ======================================================================================
# Risk premium estimates
# ======================================================================================
def pricing_errors(results: Dict[str, spca.FactorResult], names: Sequence[str]) -> pd.DataFrame:
    """``|mean(g) - Gamma_K|``, annualized, in percent; characteristics by ``K``."""
    return pd.DataFrame(
        {K: {label(n): abs(results[n].fits[K].alpha[0]) * MONTHS * PCT for n in names}
         for K in range(1, K_MAX + 1)})


def plot_pricing_errors(panels: Dict[str, pd.DataFrame]) -> List[Path]:
    """Three annotated heatmaps, each with its own gray scale and color bar."""
    width = 8.5
    with plt.rc_context(_rc(10)):
        fig, axes = plt.subplots(1, 6, figsize=(width, width / 1.5),
                                 gridspec_kw={"width_ratios": [1, 0.1, 1, 0.1, 1, 0.1]},
                                 constrained_layout=True)
        _panel_labels(fig, [(0.03, 0.94, "A"), (0.36, 0.94, "B"), (0.69, 0.94, "C")], 10)
        for position, construction in enumerate(CONSTRUCTIONS):
            ax, cax = axes[2 * position], axes[2 * position + 1]
            frame = _with_median(panels[construction][list(HEATMAP_COLUMNS)])
            mesh = _heatmap(ax, frame, np.nanmin(frame.to_numpy()),
                            np.nanmax(frame.to_numpy()), 6)
            ax.set_title(TITLES[construction], fontsize=12, pad=25)
            ax.set_xlabel("Latent Factor" if position == 1 else "", fontsize=10, labelpad=5)
            colorbar = fig.colorbar(mesh, cax=cax)
            colorbar.outline.set_linewidth(0.1)
            colorbar.ax.tick_params(width=0.2, length=2, labelsize=10)
            colorbar.set_label("Abs. diff. of SPCA risk premia estimates and \n the "
                               "time-series average of the excess returns", size=10)
        return _save(fig, FILES["risk_premia"])


def report_pricing_errors(panels: Dict[str, pd.DataFrame]) -> None:
    print("\nRISK PREMIA --- |average return - SPCA risk premium|, annualized, in percent, "
          "full sample")
    _heading()
    for K in range(1, K_MAX + 1):
        _line(f"median across characteristics, K = {K}",
              {c: f"{panels[c][K].median():.2f}" for c in CONSTRUCTIONS})
    for c in CONSTRUCTIONS:
        top = panels[c][1].sort_values(ascending=False).head(5)
        print(f"  largest at K = 1, {TITLES[c]:16s}"
              + ", ".join(f"{name} {value:.2f}" for name, value in top.items()))
    for c in CONSTRUCTIONS:
        print(f"\n  {TITLES[c]}")
        print(_with_median(panels[c]).round(2).to_string(na_rep=""))


# ======================================================================================
# Out-of-sample R-squared of the hedging portfolios
# ======================================================================================
def oos_r2(results: Dict[str, spca.FactorResult], names: Sequence[str]) -> pd.DataFrame:
    """Recursive out-of-sample ``R^2`` of the hedging portfolio; characteristics by ``K``."""
    return pd.DataFrame({K: {label(n): results[n].oos.r2[K - 1] for n in names}
                         for K in range(1, K_MAX + 1)})


def plot_oos_r2(panels: Dict[str, pd.DataFrame]) -> List[Path]:
    """Three annotated heatmaps on a common 0-1 gray scale with one color bar."""
    width = 8.5
    with plt.rc_context(_rc(10)):
        fig, axes = plt.subplots(1, 4, figsize=(width + 0.5, width / 1.5),
                                 gridspec_kw={"width_ratios": [1, 1, 1, 0.1]},
                                 constrained_layout=True)
        _panel_labels(fig, [(0.03, 0.945, "A"), (0.36, 0.945, "B"), (0.69, 0.945, "C")], 10)
        mesh = None
        for position, construction in enumerate(CONSTRUCTIONS):
            ax = axes[position]
            frame = _with_median(panels[construction][list(HEATMAP_COLUMNS)])
            mesh = _heatmap(ax, frame, 0.0, 1.0, 6)
            ax.set_title(TITLES[construction], fontsize=12, pad=15)
            ax.set_xlabel("Latent Factor" if position == 1 else "", fontsize=10, labelpad=5)
        colorbar = fig.colorbar(mesh, cax=axes[3])
        colorbar.outline.set_linewidth(0.1)
        colorbar.ax.tick_params(width=0.2, length=2, labelsize=6)
        colorbar.set_label("SPCA out-of-sample R²", size=10)
        return _save(fig, FILES["hedging_r2"])


def report_oos_r2(panels: Dict[str, pd.DataFrame], results: Dict[str, Dict[str, spca.FactorResult]],
                  index: pd.DatetimeIndex) -> None:
    months = next(iter(results[CONSTRUCTIONS[0]].values())).oos.months
    print(f"\nHEDGING PORTFOLIOS --- recursive out-of-sample R-squared of the hedging portfolio, "
          f"{len(months)} months, {index[months[0]]:%Y-%m} to {index[months[-1]]:%Y-%m}")
    _heading()
    for K in range(1, K_MAX + 1):
        _line(f"median across characteristics, K = {K}",
              {c: f"{panels[c][K].median():.2f}" for c in CONSTRUCTIONS})
    for c in CONSTRUCTIONS:
        print(f"\n  {TITLES[c]}")
        print(_with_median(panels[c]).round(2).to_string(na_rep=""))


# ======================================================================================
# Out-of-sample Sharpe ratios of SPCA against the observable factor
# ======================================================================================
def sharpe_spreads(results: Dict[str, spca.FactorResult], names: Sequence[str]) -> pd.DataFrame:
    """SPCA SDF Sharpe ratio minus the observable factor's, out of sample; by ``K``."""
    return pd.DataFrame(
        {K: {label(n): results[n].oos.sharpe[K - 1] - results[n].oos.benchmark_sharpe
             for n in names} for K in range(1, K_MAX + 1)})


def increments(spreads: pd.DataFrame) -> pd.DataFrame:
    """The spread at ``K = 1``, then the change in the spread from ``K - 1`` to ``K``."""
    return spreads.diff(axis=1).fillna(spreads)


def _outward(value: float, step: float, up: bool) -> float:
    return float(np.ceil(value / step) * step if up else np.floor(value / step) * step)


def plot_sharpe_spreads(panels: Dict[str, pd.DataFrame]) -> Tuple[List[Path], Tuple[float, float]]:
    """Three panels of stacked horizontal bars of the incremental spreads."""
    colors = _greys(K_MAX, top=SHARPE_DARKEST)
    hatches = {1: "//////", 3: "oooooo", 5: "++++"}
    width = 6.5
    with plt.rc_context(_rc(10)):
        fig, axes = plt.subplots(1, 3, figsize=(width, width / 1.618),
                                 constrained_layout=True)
        _panel_labels(fig, [(0.04, 0.92, "A"), (0.38, 0.92, "B"), (0.71, 0.92, "C")], 10)
        extents = [_stacked_bars(ax, increments(panels[c]).sort_index(), colors, hatches)
                   for ax, c in zip(axes, CONSTRUCTIONS)]
        for ax, c in zip(axes, CONSTRUCTIONS):
            spread = panels[c].sort_index()[K_MAX].to_numpy(dtype=float)
            ax.scatter(spread, np.arange(len(spread)), marker="D", s=8, color="black",
                       linewidths=0, zorder=3, label=f"$K = {K_MAX}$ spread")
        low = min(SHARPE_LIMITS[0], _outward(min(e[0] for e in extents), SHARPE_STEP, False))
        high = max(SHARPE_LIMITS[1], _outward(max(e[1] for e in extents), SHARPE_STEP, True))
        for position, (ax, construction) in enumerate(zip(axes, CONSTRUCTIONS)):
            ax.set_xlim(low, high)
            ax.xaxis.set_major_locator(MultipleLocator(0.5))
            if low < 0:
                ax.axvline(0, color="black", linewidth=0.3)
            _thin_spines(ax)
            ax.tick_params(axis="x", labelsize=6, width=0.3)
            ax.tick_params(axis="y", labelsize=5, width=0.3)
            ax.set_title(TITLES[construction], fontsize=10, pad=25)
            ax.grid(True, axis="x", linestyle="--", linewidth=0.2, alpha=0.7)
            ax.grid(False, axis="y")
            ax.set_xlabel("Incremental out-of-sample Sharpe Ratio deviations"
                          if position == 1 else "", fontsize=10, labelpad=5)
            if position == 2:
                handles, labels_ = ax.get_legend_handles_labels()
                legend = ax.legend(handles[::-1], labels_[::-1], title=" Latent \nFactors",
                                   loc="lower left", bbox_to_anchor=(1.02, 0.0),
                                   fontsize=6, title_fontsize=6,
                                   framealpha=0.9, ncol=1, frameon=True)
                legend.get_frame().set_linewidth(0.3)
                legend.get_frame().set_edgecolor("black")
        return _save(fig, FILES["sharpe_ratios"]), (low, high)


def report_sharpe_spreads(panels: Dict[str, pd.DataFrame],
                          results: Dict[str, Dict[str, spca.FactorResult]],
                          names: Sequence[str], limits: Tuple[float, float]) -> None:
    print("\nSHARPE RATIOS --- out-of-sample Sharpe ratio, SPCA SDF minus observable factor, "
          "annualized, recursive")
    if limits != SHARPE_LIMITS:
        print(f"  horizontal range widened from {SHARPE_LIMITS} to {limits} to show every bar")
    _heading()
    for K in range(1, K_MAX + 1):
        _line(f"median spread, K = {K}",
              {c: f"{panels[c][K].median():.2f}" for c in CONSTRUCTIONS})
    _line(f"characteristics with spread <= 0 at K = {K_MAX}",
          {c: f"{int((panels[c][K_MAX] <= 0).sum())}" for c in CONSTRUCTIONS})
    _line("median observable-factor Sharpe ratio",
          {c: f"{np.median([results[c][n].oos.benchmark_sharpe for n in names]):.2f}"
           for c in CONSTRUCTIONS})
    _line(f"median SPCA SDF Sharpe ratio, K = {K_MAX}",
          {c: f"{np.median([results[c][n].oos.sharpe[K_MAX - 1] for n in names]):.2f}"
           for c in CONSTRUCTIONS})
    for c in CONSTRUCTIONS:
        column = panels[c][K_MAX].sort_values()
        print(f"  {TITLES[c]}: at or below 0 at K = {K_MAX}: "
              + (", ".join(f"{n} {v:.2f}" for n, v in column[column <= 0].items()) or "none"))
    for c in CONSTRUCTIONS:
        table = panels[c].sort_index().copy()
        table["factor SR"] = [results[c][n].oos.benchmark_sharpe
                              for n in sorted(names, key=label)]
        print(f"\n  {TITLES[c]}: spread by K, and the observable factor's Sharpe ratio")
        print(table.round(2).to_string())


# ======================================================================================
# Main
# ======================================================================================
def main() -> int:
    started = time.time()
    assets, hml, names, index = load_panel()
    n_assets = assets[CONSTRUCTIONS[0]].shape[1]
    root = project_root()

    print(f"{len(names)} main-sample characteristics as candidate factors, {n_assets} test "
          f"assets per construction, {spca.top_decile(n_assets)} retained at every step")
    print(f"{len(index)} complete months, {index[0]:%Y-%m} to {index[-1]:%Y-%m}; K = 1 to "
          f"{K_MAX}")
    print(f"out of sample: recursive, expanding, first window {spca.OOS_WINDOW} months, "
          f"evaluation {index[spca.OOS_WINDOW]:%Y-%m} to {index[-1]:%Y-%m} "
          f"({len(index) - spca.OOS_WINDOW} months)")
    print(f"typeface: {FONT_FAMILY}"
          + ("" if FONT_FAMILY == FONT_CANDIDATES[0]
             else f" ({FONT_CANDIDATES[0]} is not installed here)"))
    print(f"estimating {len(names) * len(CONSTRUCTIONS)} factor-construction pairs on "
          f"{WORKERS} worker processes", flush=True)

    results = estimate(assets, hml, names)
    print(f"estimation done in {time.time() - started:.0f} s")

    written: List[Path] = []

    variance = {c: explained_variance(results[c], assets[c], names) for c in CONSTRUCTIONS}
    written += plot_explained_variance(variance)
    report_explained_variance(variance, results)

    errors = {c: pricing_errors(results[c], names) for c in CONSTRUCTIONS}
    written += plot_pricing_errors(errors)
    report_pricing_errors(errors)

    r2 = {c: oos_r2(results[c], names) for c in CONSTRUCTIONS}
    written += plot_oos_r2(r2)
    report_oos_r2(r2, results, index)

    spreads = {c: sharpe_spreads(results[c], names) for c in CONSTRUCTIONS}
    paths, limits = plot_sharpe_spreads(spreads)
    written += paths
    report_sharpe_spreads(spreads, results, names, limits)

    print("\nwritten:")
    for path in written:
        print(f"  {path.relative_to(root)}")
    print(f"total run time {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
