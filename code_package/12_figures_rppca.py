"""RP-PCA and test-asset figures.

Draws the figures of the test assets and of the latent factors extracted from them. Reads
the tercile portfolios through ``lib.rppca.load_test_assets`` and the high-minus-low returns
from ``Data/commodity_panel.h5`` (``/hml/<construction>``), both written by the build stage,
and writes the figures to ``Latex/FiguresNew/``. The RP-PCA estimator and the test-asset
loader are imported from ``lib/rppca.py``, which ``09_latent_factors.py`` also uses for the
RP-PCA tables.

Figures written
---------------
* ``Figure_eigenvalues.pdf``
* ``Figure_rppca_incremental_r2.pdf``
* ``Figure_rppca_wald_pvalues.pdf``
* ``Figure_tercile_risk_return.pdf``
* ``Figure_cumulative_performance_1.pdf``
* ``Figure_cumulative_performance_2.pdf``

What each figure shows
----------------------
* **Risk-return scatter** (``Figure_2_*``). Annualized mean return against annualized
  volatility for every tercile portfolio, one panel per construction, marker by tercile.
* **Scree plot** (``Figure_5_*``). The first panel is each principal component's share of
  test-asset return variance, the second the absolute difference between successive shares.
  Plain PCA, not RP-PCA: the eigenvalues are those of the sample covariance matrix.
* **Incremental R-squared** (``Figure_8_*_byfactor_N``). Incremental ``R^2`` from regressing
  each characteristic's high-minus-low return on the first ``k`` RP-PCA factors,
  ``k = 1 ... 7``, one panel per latent factor and the three constructions side by side,
  characteristics grouped by category. Each construction's factors are extracted from its
  own test assets, so a panel compares factors of the same rank. The run prints the
  momentum family's median increments (``MOMENTUM_FAMILY``).
* **Weak-factor test** (``Figure_10_*``). ``p``-value of the Wald test of ``H_0: eta = 0`` in
  ``g_t - mu_g = (F_t - mu_F) eta' + u_t``, for ``K = 1, 2, 3, 6, 7``.
* **Cumulative performance** (``Figure_Figure_11_*``, two files of three panels). Compounded
  return on the high-minus-low portfolio of six named characteristics, the three
  constructions overlaid.

Estimator and conventions, all taken from ``lib/rppca.py``
----------------------------------------------------------
``rp_pca`` and ``load_test_assets`` are imported, so the figures share these conventions with
the RP-PCA tables:

* Returns are multiplied by 12 before estimation. Every statistic drawn here is invariant to
  that scaling; it is kept so that the inputs to the figures and to the tables are the same
  arrays.
* ``Sigma_RP = X'X / T + omega xbar xbar'`` with ``omega = 30``, eigenvectors orthonormal,
  factors ``F = X Lambda`` signed to have a positive mean.
* One common grid of complete months, as RP-PCA needs a balanced panel. The risk-return
  scatter and the cumulative-performance figures, which need no factor model, use the same
  grid.
* The main sample: the characteristics for which ``/meta/membership['main']`` holds, three
  tercile portfolios each.

The factors are not orthogonalized before use. Orthogonalization is linear and nonsingular and
leaves the first ``k`` factors spanning the same subspace, so neither quantity taken from the
factors here would change: the incremental ``R^2`` depends on the factors only through the
span of the first ``k``, and the Wald statistic is invariant to any nonsingular rotation of
them.

Rounding in the scree plot
--------------------------
The second panel plots ``|diff(share)|`` rounded to four decimals and then multiplied by 100,
so it is quantized to steps of 0.01 in the units it is drawn in. A difference that rounds to
exactly zero is dropped by the log axis.

Typography
----------
The figures are set in Bookman Old Style, which is not present on every machine. The font is
requested first and a serif fallback chain follows it, so the figures render in the intended
family where it is installed and in a serif substitute elsewhere. One family is used
throughout.

Determinism
-----------
Nothing here is stochastic. ``SEED`` is set for completeness.

Run from anywhere::

    python code_package/12_figures_rppca.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mtick  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from matplotlib import colormaps  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import rppca  # noqa: E402
from lib.inference import newey_west_lags  # noqa: E402
from lib.labels import CHARACTERISTIC_LABELS, load_characteristics  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402


# ======================================================================================
# The estimator, imported rather than restated
# ======================================================================================
# ``lib.rppca`` holds the estimator and the test-asset loader used by the RP-PCA tables, so
# the figures and the tables use the same estimator and the same sample.
PANEL = rppca.PANEL
CONSTRUCTIONS: Tuple[str, ...] = rppca.CONSTRUCTIONS
MONTHS = rppca.MONTHS
#: The baseline RP-PCA penalty.
OMEGA = 30

#: Panel titles. The weak-factor figure sets its third panel title with a trailing period.
TITLES = {"unadjusted": "Unadjusted", "sector_wide": "Sector-wide",
          "sector_adjusted": "Sector-adjusted"}
TITLES_WALD = dict(TITLES, sector_adjusted="Sector-adjusted.")

#: Principal components drawn in the scree plot.
SCREE_COMPONENTS = 10

#: Latent factors whose incremental ``R^2`` is drawn.
INCREMENTAL_FACTORS = 7

#: Factor counts the Wald test is run for, and the subset the weak-factor figure draws.
WALD_KMAX = 8
WALD_COLUMNS: Tuple[int, ...] = (1, 2, 3, 6, 7)

#: Characteristics of the two cumulative-performance figures, panel by panel, with their
#: panel titles.
PERFORMANCE_SETS: Tuple[Tuple[str, Tuple[Tuple[str, str], ...]], ...] = (
    ("Figure_cumulative_performance_1",
     (("mom_12", "Momentum"), ("basis", "Basis"), ("basis_mom", "Basis Momentum"))),
    ("Figure_cumulative_performance_2",
     (("hedging_press", "Hedging Pressure"), ("weeks_52high", "52 Weeks High"),
      ("seasonality", "Seasonality"))),
)

#: Legend labels of the cumulative-performance figures, shorter than the panel titles used
#: elsewhere.
PERFORMANCE_LEGEND = ("Unadjusted", "Sector-wide", "Sector-adj")

#: Significance level at which the risk-return scatter fills a marker.
SIGNIFICANCE_LEVEL = 0.05

#: Short names for characteristics, shared by every figure.
LABELS: Dict[str, str] = CHARACTERISTIC_LABELS

SEED = 20260920

#: The figures' typeface, then a fallback chain for machines without it. The first name that
#: is actually installed is used, and which one that was is reported at run time, so a
#: difference in letterforms between machines can be traced to a substitution. ``serif`` is
#: matplotlib's own generic alias and always resolves.
FONT_CANDIDATES: Tuple[str, ...] = ("Bookman Old Style", "Bookman", "ITC Bookman",
                                    "DejaVu Serif", "serif")


def _resolve_font(candidates: Sequence[str] = FONT_CANDIDATES) -> str:
    """First installed family in ``candidates``.

    Resolved once rather than left as a list in ``font.family``, because matplotlib logs a
    warning for every missing family at every text lookup and that buries the console output.
    """
    from matplotlib import font_manager

    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in installed or name in ("serif", "sans-serif", "monospace"):
            return name
    return "serif"


FONT_FAMILY = _resolve_font()


def figures_dir() -> Path:
    """Output directory of the figures, ``Latex/FiguresNew/``, created if absent."""
    path = project_root() / "Latex" / "FiguresNew"
    path.mkdir(parents=True, exist_ok=True)
    return path


# ======================================================================================
# Data
# ======================================================================================
def load_panel() -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame],
                          List[str], pd.DatetimeIndex]:
    """Tercile portfolios, high-minus-low returns, characteristic names and the month grid.

    The tercile portfolios and the grid come from ``lib.rppca.load_test_assets``. The
    high-minus-low returns are read from ``/hml/<construction>`` and put on that same grid, so
    that the figures of high-minus-low returns use the months the factors are estimated on. A
    missing high-minus-low return on the grid raises ``ValueError``.
    """
    assets, names, index = rppca.load_test_assets()
    with pd.HDFStore(project_root() / "Data" / PANEL, "r") as store:
        hml = {c: store.select(f"/hml/{c}")[names].reindex(index) for c in CONSTRUCTIONS}
    for c, frame in hml.items():
        missing = frame.isna().sum().sum()
        if missing:
            raise ValueError(f"{missing} missing high-minus-low returns in {c} on the "
                             "common grid; the figures need a balanced panel")
    return assets, hml, names, index


def label(name: str) -> str:
    """Display name of a characteristic, or the panel's own name if it has none."""
    return LABELS.get(name, name)


# ======================================================================================
# Estimation
# ======================================================================================
def eigenvalue_shares(X: np.ndarray) -> np.ndarray:
    """Each principal component's share of total test-asset return variance.

    Eigenvalues of the sample covariance matrix, descending, divided by their sum. This is
    plain PCA. It coincides with ``rp_pca`` at ``omega = -1`` up to the covariance divisor,
    which the shares are invariant to, so the cumulative share at ``K`` is one minus the
    share of total return variance left in the residuals of ``K`` factors.
    """
    values = np.linalg.eigvalsh(np.cov(X, rowvar=False))
    return np.sort(values)[::-1] / values.sum()


def cumulative_r2(y: np.ndarray, factors: np.ndarray, k_max: int) -> np.ndarray:
    """``R^2`` of ``y`` on a constant and the first ``k`` factors, for ``k = 1 ... k_max``."""
    centered = y - y.mean()
    total = centered @ centered
    out = np.empty(k_max)
    for k in range(1, k_max + 1):
        design = np.column_stack([np.ones(len(y)), factors[:, :k]])
        residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
        out[k - 1] = 1.0 - residual @ residual / total
    return out


def newey_west_lag(T: int) -> int:
    """Stock-Watson automatic lag, ``floor(4 (T/100)^(2/9))``, bounded to ``[1, T - 1]``."""
    return max(1, min(int(np.floor(4 * (T / 100) ** (2 / 9))), T - 1))


def wald_weak_factor(g: np.ndarray, factors: np.ndarray, lags: int) -> Tuple[float, float]:
    """Wald test of ``H_0: eta = 0`` in ``g~_t = F~_t eta' + u_t``, with HAC covariance.

    ``g`` is one observable factor, ``factors`` the ``T x K`` latent factors; both are demeaned
    here. ``eta`` is the ``K``-vector of spanning loadings, ``Pi11`` the Newey-West covariance
    of the moment condition ``u_t F~_t``, and

        W = T eta (Sigma_F^{-1} Pi11 Sigma_F^{-1})^{-1} eta',    W ~ chi2(K) under H_0,

    with ``Sigma_F = F~'F~ / T``. Returns the statistic and its ``p``-value. The statistic is
    invariant to the scale of ``g``, to the scale of the returns the factors are built from,
    and to any nonsingular rotation of the factors, so neither the annualization applied
    upstream nor an orthogonalization of the factors would change it.
    """
    T, k = factors.shape
    gc = g - g.mean()
    fc = factors - factors.mean(axis=0)
    cross = fc.T @ fc
    eta = np.linalg.solve(cross, fc.T @ gc)
    residual = gc - fc @ eta
    moments = fc * residual[:, None]

    pi11 = moments.T @ moments / T
    for s in range(1, lags + 1):
        gamma = moments[s:].T @ moments[:-s] / T
        pi11 += (1.0 - s / (lags + 1)) * (gamma + gamma.T)

    sigma_f = cross / T
    inverse = np.linalg.inv(sigma_f)
    avar = inverse @ pi11 @ inverse
    statistic = float(T * eta @ np.linalg.solve(avar, eta))
    return statistic, float(stats.chi2.sf(statistic, k))


def incremental_r2(hml: pd.DataFrame, X: np.ndarray, names: Sequence[str]) -> pd.DataFrame:
    """Increment in ``R^2`` from each of the first seven factors, one row per characteristic."""
    _, factors = rppca.rp_pca(X, OMEGA, INCREMENTAL_FACTORS)
    rows = {}
    for name in names:
        y = hml[name].to_numpy() * MONTHS
        cumulative = cumulative_r2(y, factors, INCREMENTAL_FACTORS)
        rows[label(name)] = np.diff(cumulative, prepend=0.0)
    frame = pd.DataFrame.from_dict(rows, orient="index",
                                   columns=list(range(1, INCREMENTAL_FACTORS + 1)))
    return frame.sort_index()


def wald_pvalues(hml: pd.DataFrame, X: np.ndarray, names: Sequence[str]) -> pd.DataFrame:
    """Weak-factor ``p``-value at each factor count, one row per characteristic."""
    _, factors = rppca.rp_pca(X, OMEGA, WALD_KMAX)
    lags = newey_west_lag(len(X))
    rows = {}
    for name in names:
        g = hml[name].to_numpy() * MONTHS
        rows[label(name)] = [wald_weak_factor(g, factors[:, :k], lags)[1]
                             for k in range(1, WALD_KMAX + 1)]
    frame = pd.DataFrame.from_dict(rows, orient="index",
                                   columns=list(range(1, WALD_KMAX + 1)))
    return frame.sort_index()


def risk_return(assets: pd.DataFrame) -> pd.DataFrame:
    """Annualized mean, annualized volatility and a mean test for each tercile portfolio.

    Returns are annualized arithmetically, ``12 mu``, and volatility as ``sqrt(12) sigma`` with
    the population standard deviation, both in percent. The test is a two-sided test of a zero
    mean with Newey-West standard errors at ``floor(4 (T/100)^(2/9))`` lags
    (``lib.inference.newey_west_lags``).
    """
    rows = []
    for column in assets.columns:
        series = assets[column].dropna()
        name, leg = column.rsplit("_", 1)
        rows.append({
            "portfolio": column,
            "characteristic": label(name),
            "tercile": {"P1": "Low", "P3": "High"}.get(leg, leg),
            "mean": series.mean() * MONTHS * 100,
            "volatility": series.std(ddof=0) * np.sqrt(MONTHS) * 100,
            "pvalue_nw": float(sm.OLS(series.to_numpy(), np.ones(series.size)).fit(
                cov_type="HAC", cov_kwds={"maxlags": newey_west_lags(series.size)}).pvalues[0]),
        })
    frame = pd.DataFrame(rows)
    frame["significant"] = frame["pvalue_nw"] < SIGNIFICANCE_LEVEL
    return frame


def cumulative_performance(returns: pd.DataFrame) -> pd.DataFrame:
    """Compounded return on one dollar, in percent, starting from zero in the first month."""
    frame = returns.copy()
    frame.iloc[0, :] = 0.0
    return ((1.0 + frame).cumprod() - 1.0) * 100


# ======================================================================================
# Shared plotting helpers
# ======================================================================================
def _rc(size: float) -> Dict[str, object]:
    """Base rcParams: the requested font family and a base size."""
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
    """The bold "Panel A" markers, placed in figure coordinates."""
    for x, y, name in positions:
        fig.text(x, y, f"Panel {name}", fontsize=size, fontweight="bold",
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.1),
                 transform=fig.transFigure)


def _panel_labels_on_axes(axes, size: float) -> None:
    """The same markers, anchored to each axes rather than to the figure.

    The risk-return scatter constrains its panels to an equal aspect ratio, so the height of
    the axes box follows the range of the data. A marker at a fixed height in figure
    coordinates can then collide with the panel titles; anchoring to each axes keeps it just
    above the panel whatever the data range.
    """
    for ax, name in zip(axes, "ABCDEFG"):
        ax.text(-0.02, 1.02, f"Panel {name}", fontsize=size, fontweight="bold",
                ha="left", va="bottom", transform=ax.transAxes,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.1))


def _thin_spines(ax, width: float = 0.3) -> None:
    for spine in ax.spines.values():
        spine.set_linewidth(width)
        spine.set_color("black")


def _save(fig, name: str) -> Path:
    path = figures_dir() / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight", dpi=300, format="pdf", backend="pdf",
                metadata={"CreationDate": None})
    plt.close(fig)
    return path


def _relative_luminance(color) -> float:
    """sRGB relative luminance, used to choose a readable annotation color on a filled cell."""
    rgb = np.asarray(to_rgb(color))
    rgb = np.where(rgb <= 0.03928, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return float(rgb @ np.array([0.2126, 0.7152, 0.0722]))


# ======================================================================================
# Eigenvalue scree plot (Figure_eigenvalues)
# ======================================================================================
def plot_eigenvalues(shares: pd.DataFrame, differences: pd.DataFrame) -> Path:
    """Two panels: the variance share of each component, and the difference between shares."""
    markers = ("^", "o", "s")
    colors = ("gray", "darkgray", "lightgray")
    width = 6.5

    with plt.rc_context(_rc(8)):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(width, width / 1.618),
                                       constrained_layout=True)
        _panel_labels(fig, [(0.05, 0.91, "A"), (0.55, 0.91, "B")], 10)

        for ax, frame, title, ylabel, limits in (
            (ax1, shares, "Level", "Variance Explained (log-scale)", True),
            (ax2, differences, "Difference",
             "Absolute Difference in \n  Variance Explained (log-scale)", False),
        ):
            for position, column in enumerate(frame.columns):
                ax.plot(frame.index, frame[column], marker=markers[position],
                        color=colors[position], linestyle="--", linewidth=0.3,
                        label=column, markersize=4)
            _thin_spines(ax)
            ax.tick_params(axis="both", width=0.3, length=2, labelsize=8, colors="black")
            ax.grid(False)
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(mtick.ScalarFormatter())
            ax.yaxis.set_minor_formatter(mtick.NullFormatter())
            ax.yaxis.set_major_locator(mtick.LogLocator(base=10.0))
            if limits:
                ax.set_ylim(frame.min().min() * 0.8, frame.max().max() * 1.5)
            ax.set_xticks(frame.index)
            ax.set_xticklabels(frame.index)
            ax.legend(loc="upper right", frameon=False)
            ax.set_xlabel("# Factor", fontsize=10, labelpad=5)
            ax.set_ylabel(ylabel, fontsize=10, labelpad=5)
            ax.set_title(title, fontsize=12, pad=25)

        return _save(fig, "Figure_eigenvalues")


# ======================================================================================
# Incremental R-squared (Figure_rppca_incremental_r2)
# ======================================================================================
#: Momentum characteristics whose median increments are printed with the by-factor figure.
MOMENTUM_FAMILY: Tuple[str, ...] = ("mom_2_1", "mom_3", "mom_6", "mom_9", "mom_12", "mom_12_7",
                                    "mom_24", "mom_36", "mom_60", "resid_mom_6m",
                                    "resid_mom_12m")

#: Column labels of the constructions within each panel of the by-factor figure.
SHORT_TITLES = {"unadjusted": "U", "sector_wide": "SW", "sector_adjusted": "SA"}


def category_order(names: Sequence[str]) -> List[Tuple[str, str]]:
    """``(label, category)`` for each characteristic, in the category order of
    ``config/characteristics.yaml``, then by label."""
    table = load_characteristics()
    categories = list(dict.fromkeys(entry["category"] for entry in table.values()))
    rows = [(label(n), table[n]["category"]) for n in names]
    return sorted(rows, key=lambda row: (categories.index(row[1]), row[0]))


def plot_incremental_r2_by_factor(panels: Dict[str, pd.DataFrame],
                                  names: Sequence[str]) -> Path:
    """Incremental ``R^2`` with one panel per latent factor and the constructions side by side.

    Each panel is a gray-scale grid: rows are characteristics, grouped by category, and
    columns are the three constructions; a cell is the increment in R-squared
    from that factor. The factors of each construction are extracted from its own test
    assets, so a panel compares factors of the same rank across constructions.
    """
    rows = category_order(names)
    labels = [r[0] for r in rows]
    breaks = [i for i in range(1, len(rows)) if rows[i][1] != rows[i - 1][1]]
    top = max(float(panels[c].to_numpy().max()) for c in CONSTRUCTIONS)
    width = 6.5
    rc = _rc(7)
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, INCREMENTAL_FACTORS, figsize=(width, 7.2), sharey=True,
                                 constrained_layout=True)
        for k, ax in zip(range(1, INCREMENTAL_FACTORS + 1), axes):
            grid = np.column_stack([panels[c].loc[labels, k].to_numpy() for c in CONSTRUCTIONS])
            image = ax.imshow(grid, cmap="Greys", vmin=0, vmax=top, aspect="auto",
                              interpolation="nearest")
            for b in breaks:
                ax.axhline(b - 0.5, color="black", linewidth=0.5)
            ax.set_xticks(range(len(CONSTRUCTIONS)))
            ax.set_xticklabels([SHORT_TITLES[c] for c in CONSTRUCTIONS], fontsize=7.5)
            ax.tick_params(axis="both", width=0.3, length=1.5)
            ax.set_title(f"Factor {k}", fontsize=8, pad=4)
            _thin_spines(ax)
        axes[0].set_yticks(range(len(labels)))
        axes[0].set_yticklabels(labels, fontsize=8)
        bar = fig.colorbar(image, ax=axes, shrink=0.5, pad=0.01, aspect=40)
        bar.set_label("Incremental R²", fontsize=8)
        bar.ax.tick_params(labelsize=7, width=0.3)
        bar.outline.set_linewidth(0.3)
        return _save(fig, "Figure_rppca_incremental_r2")


def report_momentum(panels: Dict[str, pd.DataFrame]) -> None:
    """The momentum family's median increment on each factor and median total R-squared."""
    members = [label(n) for n in MOMENTUM_FAMILY]
    print(f"\n  momentum family ({len(members)}): median incremental R-squared by factor, "
          "and median total at 7 factors")
    print(f"    {'':18s}" + "".join(f"{f'F{k}':>7s}" for k in range(1, INCREMENTAL_FACTORS + 1))
          + f"{'total':>8s}")
    for c in CONSTRUCTIONS:
        block = panels[c].loc[members]
        print(f"    {TITLES[c]:18s}" + "".join(f"{v:7.3f}" for v in block.median())
              + f"{block.sum(axis=1).median():8.3f}")


# ======================================================================================
# Weak-factor p-values (Figure_rppca_wald_pvalues)
# ======================================================================================
def plot_wald_pvalues(panels: Dict[str, pd.DataFrame]) -> Path:
    """Three annotated heat maps, each with its own colorbar and its own color range."""
    width = 8.5
    cmap = colormaps["Greys"]

    rc = _rc(10)
    rc.update({"xtick.labelsize": 6, "ytick.labelsize": 6})
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 6, figsize=(width, width / 1.618),
                                 gridspec_kw={"width_ratios": [1, 0.1, 1, 0.1, 1, 0.1]},
                                 constrained_layout=True)
        _panel_labels(fig, [(0.03, 0.94, "A"), (0.36, 0.94, "B"), (0.69, 0.94, "C")], 9)

        for position, construction in enumerate(CONSTRUCTIONS):
            ax, cax = axes[2 * position], axes[2 * position + 1]
            frame = panels[construction][list(WALD_COLUMNS)]
            values = frame.to_numpy(dtype=float)
            rows, columns = values.shape
            vmin, vmax = values.min(), values.max()

            mesh = ax.pcolormesh(np.arange(columns + 1), np.arange(rows + 1), values,
                                 cmap=cmap, vmin=vmin, vmax=vmax,
                                 edgecolors="white", linewidth=0.2)
            span = vmax - vmin
            for i in range(rows):
                for j in range(columns):
                    shade = 0.0 if span == 0 else (values[i, j] - vmin) / span
                    color = ".15" if _relative_luminance(cmap(shade)) > 0.408 else "w"
                    ax.text(j + 0.5, i + 0.5, f"{values[i, j]:.2f}", ha="center",
                            va="center", fontsize=6, color=color)

            ax.set_xlim(0, columns)
            ax.set_ylim(rows, 0)
            ax.set_xticks(np.arange(columns) + 0.5)
            ax.set_xticklabels(WALD_COLUMNS, rotation=0)
            ax.set_yticks(np.arange(rows) + 0.5)
            ax.set_yticklabels(frame.index, rotation=0, fontsize=6)
            ax.set_xlabel("# Factor" if position == 1 else "", fontsize=10, labelpad=5)
            ax.set_ylabel("")
            ax.set_title(TITLES_WALD[construction], fontsize=12, pad=25)
            _thin_spines(ax, 0.2)
            ax.tick_params(width=0.2, length=2)

            bar = fig.colorbar(mesh, cax=cax)
            bar.outline.set_linewidth(0.1)
            bar.ax.tick_params(width=0.2, length=2, labelsize=10)
            bar.set_label("p-value for the Wald test", size=10)

        return _save(fig, "Figure_rppca_wald_pvalues")


# ======================================================================================
# Risk-return scatter (Figure_tercile_risk_return)
# ======================================================================================
def plot_risk_return(panels: Dict[str, pd.DataFrame]) -> Path:
    """Three square scatter plots sharing one pair of axis limits."""
    markers = {"Low": "o", "P2": "^", "High": "s"}
    frames = [panels[c] for c in CONSTRUCTIONS]
    x_all = pd.concat([f["volatility"] for f in frames])
    y_all = pd.concat([f["mean"] for f in frames])
    x_pad = 0.05 * (x_all.max() - x_all.min())
    y_pad = 0.05 * (y_all.max() - y_all.min())
    xlim = (x_all.min() - x_pad, x_all.max() + x_pad)
    ylim = (y_all.min() - y_pad, y_all.max() + y_pad)
    width = 6.5

    with plt.rc_context(_rc(8)):
        fig, axes = plt.subplots(1, 3, figsize=(width, width / 1.618),
                                 constrained_layout=True)
        for ax in axes:
            ax.set_aspect("equal", adjustable="box")
        _panel_labels_on_axes(axes, 8)

        for position, (ax, construction) in enumerate(zip(axes, CONSTRUCTIONS)):
            frame = panels[construction]
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.grid(True, color="lightgrey", linestyle="-", linewidth=0.3, alpha=0.5)
            ax.set_axisbelow(True)
            for tercile, marker in markers.items():
                group = frame[frame["tercile"] == tercile]
                if group.empty:
                    continue
                face = np.where(group["significant"], "grey", "white")
                ax.scatter(group["volatility"], group["mean"], marker=marker,
                           facecolor=face, edgecolor="black", s=15, alpha=1.0,
                           linewidth=0.5, zorder=2)

            ax.set_title(TITLES[construction], pad=25, fontsize=10)
            _thin_spines(ax)
            ax.tick_params(axis="both", width=0.3, length=2, labelsize=8, colors="black")

            handles = [Line2D([0], [0], marker=marker, color="w", markerfacecolor="white",
                              markeredgecolor="black", markersize=3, label=tercile,
                              markeredgewidth=0.2)
                       for tercile, marker in markers.items()]
            legend = ax.legend(handles=handles, loc="lower right", fontsize=8,
                               framealpha=0.9, markerscale=1, frameon=True)
            legend.get_frame().set_linewidth(0.3)
            legend.get_frame().set_edgecolor("black")

            ax.set_xlabel("Volatility p.a. (%)" if position == 1 else "", fontsize=8)
            ax.set_ylabel("Return p.a. (%)" if position == 0 else "", fontsize=8)

        return _save(fig, "Figure_tercile_risk_return")


# ======================================================================================
# Cumulative performance (Figure_cumulative_performance_1 and _2)
# ======================================================================================
def plot_cumulative(panels: Sequence[Tuple[str, pd.DataFrame]], name: str) -> Path:
    """Three square panels of compounded returns, the three constructions overlaid in each.

    The panels are made square with ``set_box_aspect`` inside a figure 3.5 times as
    wide as it is tall.
    """
    styles = (
        {"color": "dimgrey", "linestyle": ":"},
        {"color": "#808080", "linestyle": "-"},
        {"color": "black", "linestyle": "--"},
    )
    width = 6.5
    panel = width / 3.5

    with plt.rc_context(_rc(6)):
        fig = plt.figure(figsize=(width, panel))
        grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1], wspace=0.4)
        axes = [fig.add_subplot(grid[position]) for position in range(3)]

        for position, (ax, (title, frame)) in enumerate(zip(axes, panels)):
            ax.set_box_aspect(1)
            lines = [ax.plot(frame.index, frame[column], linewidth=0.8, **styles[i])[0]
                     for i, column in enumerate(frame.columns)]
            legend = ax.legend(lines, frame.columns, loc="upper left", fontsize=6,
                               frameon=True, framealpha=0.9, ncol=1)
            legend.get_frame().set_linewidth(0.3)
            legend.get_frame().set_edgecolor("black")

            _thin_spines(ax)
            ax.tick_params(axis="both", labelsize=6, width=0.3, colors="black")
            if position == 1:
                ax.set_xlabel("Year", fontsize=6, labelpad=5)
            if position == 0:
                ax.set_ylabel("Cumulative Performance", fontsize=6, labelpad=5)

            years = frame.index.year.unique()
            start = (min(years) // 10) * 10
            if start < min(years):
                start += 10
            decades = list(range(start, max(years) + 1, 10)) or [min(years), max(years)]
            ax.set_xticks([pd.Timestamp(str(year)) for year in decades])
            ax.set_xticklabels(decades, rotation=0)
            ax.grid(True, linestyle="--", linewidth=0.3, alpha=0.5)
            ax.set_title(title, fontsize=8, pad=15)

        _panel_labels(fig, [(0.10, 0.9, "A"), (0.39, 0.9, "B"), (0.68, 0.9, "C")], 8)
        return _save(fig, name)


# ======================================================================================
# Reporting
# ======================================================================================
def _print_by_construction(title: str, values: Dict[str, float], dp: int = 2) -> None:
    print(f"  {title:40s}" + "".join(f"{values[c]:>17.{dp}f}" for c in CONSTRUCTIONS))


def _print_heading() -> None:
    print(f"  {'':40s}" + "".join(f"{TITLES[c]:>17s}" for c in CONSTRUCTIONS))


def main() -> int:
    np.random.seed(SEED)
    assets, hml, names, index = load_panel()
    n_assets = assets[CONSTRUCTIONS[0]].shape[1]
    months = len(index)
    X = {c: assets[c].to_numpy() * MONTHS for c in CONSTRUCTIONS}

    print(f"{len(names)} main-sample characteristics, {n_assets} test assets per construction, "
          f"{len(names)} high-minus-low portfolios per construction")
    print(f"{months} complete months, {index[0]:%Y-%m} to {index[-1]:%Y-%m}")
    print(f"RP-PCA penalty omega = {OMEGA}, estimator imported from lib/rppca.py")
    print(f"typeface: {FONT_FAMILY}"
          + ("" if FONT_FAMILY == FONT_CANDIDATES[0]
             else f" ({FONT_CANDIDATES[0]} is not installed here)"))
    unlabelled = [n for n in names if n not in LABELS]
    print(f"characteristics with no display label, drawn under the panel's own name: "
          f"{unlabelled or 'none'}")

    written: List[Path] = []

    # ---- Scree plot -------------------------------------------------------------------
    full = {c: eigenvalue_shares(X[c]) for c in CONSTRUCTIONS}
    n_components = len(full[CONSTRUCTIONS[0]])
    # The first panel plots the shares rounded to four decimals; the second the absolute
    # difference between successive shares, rounded to four decimals and expressed in percent
    # (see the module docstring).
    shares = pd.DataFrame(
        {TITLES[c]: np.round(full[c], 4)[:SCREE_COMPONENTS] for c in CONSTRUCTIONS},
        index=range(1, SCREE_COMPONENTS + 1))
    differences = pd.DataFrame(
        {TITLES[c]: np.round(np.abs(np.diff(full[c], prepend=np.nan)), 4) * 100
         for c in CONSTRUCTIONS}, index=range(1, n_components + 1)).iloc[:SCREE_COMPONENTS]
    written.append(plot_eigenvalues(shares, differences))

    print("\nSCREE PLOT --- variance share of each principal component")
    print(shares.round(4).to_string())
    print("\n  absolute difference between successive shares, rounded to 4 dp, "
          "in percent")
    print(differences.round(4).to_string())

    # ---- Incremental R-squared --------------------------------------------------------
    increments = {c: incremental_r2(hml[c], X[c], names) for c in CONSTRUCTIONS}
    written.append(plot_incremental_r2_by_factor(increments, names))

    print(f"\nINCREMENTAL R-SQUARED --- cumulative R-squared at {INCREMENTAL_FACTORS} factors, across "
          f"the {len(names)} characteristics")
    totals = {c: increments[c].sum(axis=1) for c in CONSTRUCTIONS}
    _print_heading()
    _print_by_construction("median", {c: float(totals[c].median()) for c in CONSTRUCTIONS}, 3)
    _print_by_construction("maximum", {c: float(totals[c].max()) for c in CONSTRUCTIONS}, 3)
    beta_like = [label(n) for n in ("bab", "downside_beta", "mkt_beta")]
    report_momentum(increments)
    print("\n  first-factor increment for the beta-like characteristics")
    print(pd.DataFrame({TITLES[c]: increments[c].loc[beta_like, 1]
                        for c in CONSTRUCTIONS}).round(3).to_string())

    # ---- Weak-factor p-values ---------------------------------------------------------
    pvalues = {c: wald_pvalues(hml[c], X[c], names) for c in CONSTRUCTIONS}
    written.append(plot_wald_pvalues(pvalues))

    print(f"\nWALD P-VALUES --- weak-factor test, Newey-West lag "
          f"{newey_west_lag(months)}, chi2({{K}}) under H0")
    print(f"  characteristics with p > {SIGNIFICANCE_LEVEL:.2f}, that is not rejected as weak, by K")
    print(f"    {'K':>2s}" + "".join(f"{TITLES[c]:>18s}" for c in CONSTRUCTIONS))
    for k in range(1, WALD_KMAX + 1):
        counts = {c: int((pvalues[c][k] > SIGNIFICANCE_LEVEL).sum()) for c in CONSTRUCTIONS}
        print(f"    {k:2d}" + "".join(f"{counts[c]:18d}" for c in CONSTRUCTIONS))
    print("\n  largest p-values at K = 1")
    for c in CONSTRUCTIONS:
        top = pvalues[c][1].sort_values(ascending=False).head(6)
        print(f"    {TITLES[c]:16s}"
              + ", ".join(f"{name} {value:.2f}" for name, value in top.items()))

    # ---- Risk-return scatter ----------------------------------------------------------
    scatter = {c: risk_return(assets[c]) for c in CONSTRUCTIONS}
    written.append(plot_risk_return(scatter))

    print("\nRISK-RETURN SCATTER --- tercile portfolios, annualized and in percent")
    _print_heading()
    for stat, column in (("mean return, minimum", "mean"), ("mean return, maximum", "mean"),
                         ("volatility, minimum", "volatility"),
                         ("volatility, maximum", "volatility")):
        pick = min if "minimum" in stat else max
        _print_by_construction(stat, {c: float(pick(scatter[c][column]))
                                      for c in CONSTRUCTIONS})
    _print_by_construction("mean return, cross-sectional sd",
                           {c: float(scatter[c]["mean"].std(ddof=1)) for c in CONSTRUCTIONS})
    _print_by_construction("volatility, cross-sectional sd",
                           {c: float(scatter[c]["volatility"].std(ddof=1))
                            for c in CONSTRUCTIONS})
    print("\n  average across characteristics, by tercile: mean return / volatility")
    print(f"    {'':16s}" + "".join(f"{t:>16s}" for t in ("Low", "P2", "High")))
    for c in CONSTRUCTIONS:
        by_tercile = scatter[c].groupby("tercile")[["mean", "volatility"]].mean()
        print(f"    {TITLES[c]:16s}" + "".join(
            f"{by_tercile.loc[t, 'mean']:8.2f} /{by_tercile.loc[t, 'volatility']:6.2f}"
            for t in ("Low", "P2", "High")))
    print("  characteristics whose High tercile earns more than its Low tercile: " + ", ".join(
        f"{TITLES[c]} {int((scatter[c].pivot(index='characteristic', columns='tercile', values='mean').eval('High > Low')).sum())}"
        for c in CONSTRUCTIONS) + f", of {len(names)}")
    print(f"\n  portfolios with a mean significantly different from zero at "
          f"{SIGNIFICANCE_LEVEL:.0%} with Newey-West standard errors, portfolio by portfolio")
    print(f"    {'':16s}" + "".join(f"{t:>10s}" for t in ("Low", "P2", "High", "all")))
    for c in CONSTRUCTIONS:
        frame = scatter[c]
        cells = [int(frame.loc[frame["tercile"] == t, "significant"].sum())
                 for t in ("Low", "P2", "High")]
        print(f"    {TITLES[c]:16s}" + "".join(f"{v:10d}" for v in cells)
              + f"{int(frame['significant'].sum()):10d}")
    print(f"    of {n_assets} portfolios per construction")

    # ---- Cumulative performance -------------------------------------------------------
    print("\nCUMULATIVE PERFORMANCE --- compounded return over the sample, in percent")
    for name, members in PERFORMANCE_SETS:
        panels = []
        for characteristic, title in members:
            frame = pd.DataFrame({legend: hml[c][characteristic]
                                  for legend, c in zip(PERFORMANCE_LEGEND, CONSTRUCTIONS)})
            panels.append((title, cumulative_performance(frame)))
        written.append(plot_cumulative(panels, name))
        for title, frame in panels:
            terminal = frame.iloc[-1]
            print(f"  {title:20s}" + "".join(f"{terminal[l]:14.1f}" for l in PERFORMANCE_LEGEND))
    print(f"  {'':20s}" + "".join(f"{l:>14s}" for l in PERFORMANCE_LEGEND))

    print("\nWROTE")
    for path in written:
        print(f"  {path.relative_to(project_root())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
