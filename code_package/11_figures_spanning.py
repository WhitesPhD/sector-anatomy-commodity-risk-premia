"""Figures for the spanning tests and for the factor structure of raw returns.

The figures read ``Data/commodity_panel.h5``.

``Figure_spanning`` plots the univariate R-squared of each characteristic's unadjusted
high-minus-low return on its sector-wide component against that on its sector-adjusted
component, with a 45-degree line: a point below the line is a characteristic whose unadjusted
return is better explained by the sector-wide component. It also plots the absolute
t-statistics of the spanning-regression intercepts. ``Figure_spanning_slopes_intercepts`` plots the slopes
and the intercepts. The regressions are the same three as in ``04_spanning.py``.

``Figure_raw_return_structure`` plots the principal component structure of the commodity return
panel against that of the five sector portfolios, and the median R-squared of commodity
returns on their own sector portfolio and on all five sector portfolios, by sector.

Run from anywhere::

    python code_package/11_figures_spanning.py

Writes into ``Latex/FiguresNew/``. Nothing else is written, and the panel is opened
read-only.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize, TwoSlopeNorm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.decomposition import load_sectors  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402

PANEL = "commodity_panel.h5"
SAMPLE = ("1987-03-31", "2024-06-30")
MONTHS = 12
CONSTRUCTIONS = ("unadjusted", "sector_wide", "sector_adjusted")

#: Seed of the cosmetic horizontal jitter of the points in the strip and box panels.
SEED = 42

#: Minimum observation counts for the spanning regressions, the principal component panel and
#: the sector regressions.
MIN_OBS_SPANNING = 50
MIN_OBS_COMMODITY = 200
MIN_COMMODITIES_PER_MONTH = 30
MIN_OBS_SECTOR_REGRESSION = 60

T_CRIT_5 = 1.96
T_CRIT_10 = 1.645

SECTOR_ORDER = ("Energy", "Grains & Oilseeds", "Livestock", "Metals", "Softs")
SECTOR_LABELS = ("Energy", "Grains &\nOilseeds", "Livestock", "Metals", "Softs")

DARK, MID, LIGHT = "#4a4a4a", "#7a7a7a", "#bdbdbd"


def newey_west_lags(n_obs: int) -> int:
    """Newey-West bandwidth ``floor(4 (T/100)^(2/9))``.

    Same rule as ``04_spanning.py`` and ``07_effective_dimension.py``; it yields 5 lags over
    the main sample.
    """
    return int(np.floor(4 * (n_obs / 100) ** (2 / 9)))


def _usetex() -> bool:
    """Whether the local toolchain can typeset the panel titles through LaTeX.

    The figures set the panel titles through LaTeX, which needs ``latex`` and
    ``type1cm.sty``. The probe renders a title to PDF, and the titles fall back to mathtext
    in Computer Modern if that fails. Only the title typeface changes; every other label is
    mathtext in both cases.
    """
    from io import BytesIO

    figure = plt.figure(figsize=(1, 1))
    try:
        figure.gca().set_title(r"\textbf{Panel A}", usetex=True)
        figure.savefig(BytesIO(), format="pdf")
    except Exception:  # noqa: BLE001 - any failure in the LaTeX chain means fall back
        return False
    finally:
        plt.close(figure)
    return True


def _title(label: str, rest: str, usetex: bool) -> tuple:
    """Panel title with a bold label, in LaTeX or in mathtext."""
    if usetex:
        return rf"\textbf{{{label}}}: {rest}", {"usetex": True}
    bold = label.replace(" ", r"\ ")
    return rf"$\mathbf{{{bold}}}$: {rest}", {}


# --------------------------------------------------------------------------------------
# Spanning regressions
# --------------------------------------------------------------------------------------


def spanning_results(hml: dict, names: list) -> pd.DataFrame:
    """Three spanning regressions of the unadjusted HML return, per characteristic.

    For each characteristic, with SW the sector-wide and SA the sector-adjusted
    high-minus-low return,

        (A) r_unadj = a + b SW + e
        (B) r_unadj = a + b SA + e
        (C) r_unadj = a + b_SW SW + b_SA SA + e

    estimated on the months in which all three are observed, with Newey-West standard
    errors. Intercepts are annualized, in percent, and left signed: the box panel of
    ``Figure_spanning_slopes_intercepts`` plots the intercepts, not their magnitudes. The stored portfolios
    are oriented by ``/meta/signs``, so no further sign is applied.
    """
    rows = []
    for name in names:
        r_u = hml["unadjusted"][name].dropna()
        r_sw = hml["sector_wide"][name].dropna()
        r_sa = hml["sector_adjusted"][name].dropna()
        idx = r_u.index.intersection(r_sw.index).intersection(r_sa.index)
        if len(idx) < MIN_OBS_SPANNING:
            continue
        r_u, r_sw, r_sa = r_u.loc[idx], r_sw.loc[idx], r_sa.loc[idx]
        lags = {"cov_type": "HAC", "cov_kwds": {"maxlags": newey_west_lags(len(idx))}}

        fit_a = sm.OLS(r_u, sm.add_constant(r_sw)).fit(**lags)
        fit_b = sm.OLS(r_u, sm.add_constant(r_sa)).fit(**lags)
        exog_c = pd.DataFrame(
            {"const": 1.0, "SW": r_sw.to_numpy(), "SA": r_sa.to_numpy()}, index=idx)
        fit_c = sm.OLS(r_u, exog_c).fit(**lags)

        rows.append({
            "characteristic": name,
            "r2_sw": fit_a.rsquared,
            "r2_sa": fit_b.rsquared,
            "beta_sw": fit_a.params.iloc[1],
            "beta_sa": fit_b.params.iloc[1],
            "alpha_sw": fit_a.params["const"] * MONTHS * 100,
            "t_sw": fit_a.tvalues["const"],
            "alpha_sa": fit_b.params["const"] * MONTHS * 100,
            "t_sa": fit_b.tvalues["const"],
            "alpha_both": fit_c.params["const"] * MONTHS * 100,
            "t_both": fit_c.tvalues["const"],
        })

    out = pd.DataFrame(rows)
    out["beta_ratio"] = out["beta_sw"] / out["beta_sa"]
    return out


def _marker_encoding(ratio: pd.Series) -> tuple:
    """Marker area and color value for the slope ratio, guarded against a zero denominator.

    Marker area is ``100 + 300 * beta_sw / beta_sa``, which is negative or unbounded when the
    sector-adjusted slope is negative or near zero. The ratio is therefore clipped to the
    range of its positive values, for the marker area and color only.
    """
    positive = ratio[ratio > 0]
    lo, hi = float(positive.min()), float(positive.max())
    clipped = ratio.clip(lower=lo, upper=hi)
    return 100.0 + 300.0 * clipped.to_numpy(), clipped.to_numpy(), lo, hi


def _scatter_panel(ax, x, y, color_value, sizes, norm, labels, cbar_label):
    """Scatter with a 45-degree reference line; returns the points to label.

    Labels are placed by ``_place_labels`` once the figure layout is final.
    """
    handle = ax.scatter(
        x, y, c=color_value, s=sizes, marker="o", alpha=0.9, cmap="Greys", norm=norm,
        edgecolors="black", linewidths=1, zorder=3)
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
    ax.plot([lo, hi], [lo, hi], color="black", linestyle="--", linewidth=2, alpha=0.6,
            zorder=2)
    bar = plt.colorbar(handle, ax=ax, pad=0.02)
    bar.set_label(cbar_label, fontsize=14)
    bar.ax.tick_params(labelsize=14)
    ax.grid(True, alpha=0.3, linestyle=":", zorder=0)
    ax.tick_params(labelsize=14)
    return list(zip(x, y, sizes, labels))


#: Candidate label positions around a marker, as (dx, dy, ha, va) in units of the marker radius.
_LABEL_SLOTS = ((1, 0, "left", "center"), (-1, 0, "right", "center"), (0, 1, "center", "bottom"),
                (0, -1, "center", "top"), (0.8, 0.8, "left", "bottom"), (0.8, -0.8, "left", "top"),
                (-0.8, 0.8, "right", "bottom"), (-0.8, -0.8, "right", "top"))


def _overlap(a, b, pad: float = 2.0) -> float:
    """Area of the intersection of two display-space boxes, each padded by ``pad`` pixels."""
    w = min(a.x1, b.x1) - max(a.x0, b.x0) + 2 * pad
    h = min(a.y1, b.y1) - max(a.y0, b.y0) + 2 * pad
    return w * h if w > 0 and h > 0 else 0.0


def _outside(box, frame) -> float:
    """Area of a display-space box that falls outside the axes frame."""
    inside = max(0.0, min(box.x1, frame.x1) - max(box.x0, frame.x0)) * max(
        0.0, min(box.y1, frame.y1) - max(box.y0, frame.y0))
    return box.width * box.height - inside


def _place_labels(ax, points, fontsize: float = 11, pad_px: float = 3.0,
                  max_iter: int = 200) -> None:
    """Label each marker at the free slot around it, then separate any remaining overlaps.

    Greedy and deterministic: points are labeled from the most to the least crowded, each at
    the candidate slot (right, left, above, below, diagonals) whose box overlaps least with the
    labels already placed and with all markers. Remaining overlaps are removed by small
    vertical moves, and a label moved away from its slot is linked to its marker by a thin line.
    Must run after the figure layout is final, since it works in display coordinates.
    """
    from matplotlib.transforms import Bbox
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    to_data = ax.transData.inverted()
    frame = ax.get_window_extent(renderer=renderer)
    px = [ax.transData.transform((xi, yi)) for xi, yi, _, _ in points]
    radii = [np.sqrt(size / np.pi) * fig.dpi / 72.0 for _, _, size, _ in points]
    markers = [Bbox.from_extents(p[0] - r, p[1] - r, p[0] + r, p[1] + r) for p, r in zip(px, radii)]
    crowd = [sum(np.hypot(*(np.asarray(p) - q)) < 60 for q in px) for p in px]
    order = sorted(range(len(points)), key=lambda k: (-crowd[k], k))
    placed, texts, slots = [], {}, {}
    for k in order:
        label = points[k][3].replace("_", " ")
        best = None
        for dx, dy, ha, va in _LABEL_SLOTS:
            anchor = (px[k][0] + dx * (radii[k] + pad_px), px[k][1] + dy * (radii[k] + pad_px))
            text = ax.text(*to_data.transform(anchor), label, ha=ha, va=va, fontsize=fontsize,
                           alpha=0.75, zorder=4)
            box = text.get_window_extent(renderer=renderer)
            cost = sum(_overlap(box, b) for b in placed) + sum(
                _overlap(box, m) for j, m in enumerate(markers) if j != k) + 10 * _outside(box, frame)
            if best is None or cost < best[0]:
                if best is not None:
                    best[1].remove()
                best = (cost, text, box, anchor)
            else:
                text.remove()
            if cost == 0:
                break
        placed.append(best[2])
        texts[k], slots[k] = best[1], best[3]
    keys = list(texts)
    for _ in range(max_iter):
        boxes = {k: texts[k].get_window_extent(renderer=renderer) for k in keys}
        moved = False
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                if _overlap(boxes[a], boxes[b]) == 0:
                    continue
                shift = min(boxes[a].y1, boxes[b].y1) - max(boxes[a].y0, boxes[b].y0) + 1.0
                upper, lower = (a, b) if boxes[a].y0 + boxes[a].y1 >= boxes[b].y0 + boxes[b].y1 else (b, a)
                for key, sign in ((upper, 0.5), (lower, -0.5)):
                    x_px, y_px = ax.transData.transform(texts[key].get_position())
                    texts[key].set_position(to_data.transform((x_px, y_px + sign * shift)))
                boxes = {k: texts[k].get_window_extent(renderer=renderer) for k in keys}
                moved = True
        if not moved:
            break
    for k in keys:
        now = ax.transData.transform(texts[k].get_position())
        if np.hypot(*(now - np.asarray(slots[k]))) > 4:
            x0, y0 = points[k][0], points[k][1]
            ax.plot([x0, to_data.transform(now)[0]], [y0, to_data.transform(now)[1]],
                    color="gray", linewidth=0.5, alpha=0.7, zorder=2)


def _box_panel(ax, data, ylabel, title, title_kwargs, rng, hline=None):
    """Box plot of one quantity across characteristics, one box per specification."""
    box = ax.boxplot(
        data, positions=[1, 2, 3], widths=0.5, patch_artist=True,
        medianprops=dict(color="black", linewidth=1.5),
        boxprops=dict(linewidth=0.8),
        whiskerprops=dict(linewidth=0.8),
        capprops=dict(linewidth=0.8),
        flierprops=dict(marker="o", markersize=3, markerfacecolor="gray", alpha=0.5))
    for patch, color in zip(box["boxes"], (DARK, MID, LIGHT)):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    for position, values in enumerate(data, start=1):
        ax.scatter(rng.normal(position, 0.06, size=len(values)), values,
                   alpha=0.35, s=10, color="black", edgecolors="none")
    if hline is not None:
        ax.axhline(hline["y"], **{k: v for k, v in hline.items() if k != "y"})
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["\nSW", "\nSA", "Bivariate\nSW + SA"], fontsize=15)
    ax.tick_params(axis="y", labelsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_title(title, fontsize=20, **title_kwargs)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    ax.set_axisbelow(True)


def _strip_panel(ax, data, ylabel, title, title_kwargs, rng,
                 threshold: float = T_CRIT_5) -> None:
    """One point per characteristic and specification, with the 5% threshold and the count
    of characteristics above it."""
    top = max(float(np.max(v)) for v in data)
    for position, values in enumerate(data, start=1):
        values = np.asarray(values)
        above = values > threshold
        x = position + rng.uniform(-0.18, 0.18, size=len(values))
        ax.scatter(x[~above], values[~above], s=28, color=LIGHT, edgecolors="black",
                   linewidths=0.5, zorder=3)
        ax.scatter(x[above], values[above], s=28, color=DARK, edgecolors="black",
                   linewidths=0.5, zorder=3)
        ax.plot([position - 0.28, position + 0.28], [np.median(values)] * 2, color="black",
                linewidth=1.5, zorder=4)
        ax.text(position, top * 1.08, f"{int(above.sum())} of {len(values)}", ha="center",
                va="bottom", fontsize=15)
    ax.axhline(threshold, color="black", linestyle="--", linewidth=1.2, alpha=0.7, zorder=2)
    ax.text(3.5, threshold, f" {threshold:.2f}", ha="left", va="bottom", fontsize=13)
    ax.set_xlim(0.5, 3.6)
    ax.set_ylim(0, top * 1.2)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["\nSW", "\nSA", "Bivariate\nSW + SA"], fontsize=15)
    ax.tick_params(axis="y", labelsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_title(title, fontsize=20, **title_kwargs)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    ax.set_axisbelow(True)


def figure_spanning(results: pd.DataFrame, out_dir: Path, usetex: bool) -> None:
    """Draw the spanning figures.

    ``Figure_spanning``: the univariate R-squared comparison and the absolute t-statistics of
    the spanning-regression intercepts. ``Figure_spanning_slopes_intercepts``: the univariate slopes and the
    intercepts.
    """
    sizes, ratio_plot, lo, hi = _marker_encoding(results["beta_ratio"])
    rng = np.random.default_rng(SEED)

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.size"] = 13
    if not usetex:
        plt.rcParams["mathtext.fontset"] = "cm"

    # ---- Figure_spanning: comovement and significance ----------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    r2_sw = results["r2_sw"].to_numpy() * 100
    r2_sa = results["r2_sa"].to_numpy() * 100
    r2_gap = r2_sw - r2_sa
    norm_a = (TwoSlopeNorm(vmin=r2_gap.min(), vcenter=0, vmax=r2_gap.max())
              if r2_gap.min() < 0 < r2_gap.max()
              else Normalize(vmin=r2_gap.min(), vmax=r2_gap.max()))
    title, kwargs = _title("Panel A", r"$R^2$ Comparison", usetex)
    points_a = _scatter_panel(axes[0], r2_sw, r2_sa, r2_gap, sizes, norm_a,
                              results["characteristic"], r"$R^2_{SW} - R^2_{SA}$ (%)")
    axes[0].set_xlabel(r"$R^2$ from Sector-Wide (%)", fontsize=14)
    axes[0].set_ylabel(r"$R^2$ from Sector-Adjusted (%)", fontsize=14)
    axes[0].set_title(title, fontsize=20, **kwargs)

    tstats = [np.abs(results[c].to_numpy()) for c in ("t_sw", "t_sa", "t_both")]
    title, kwargs = _title("Panel B", "Statistical Significance", usetex)
    _strip_panel(axes[1], tstats, r"$|t|$-statistic of $\alpha$ (Newey–West)", title, kwargs,
                 rng)
    fig.tight_layout()
    _place_labels(axes[0], points_a)
    fig.savefig(out_dir / "Figure_spanning.pdf", bbox_inches="tight", dpi=300,
                metadata={"CreationDate": None})
    plt.close(fig)

    # ---- Figure_spanning_slopes_intercepts: slopes and intercepts -------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    norm_b = (TwoSlopeNorm(vmin=lo, vcenter=1, vmax=hi) if lo < 1 < hi
              else Normalize(vmin=lo, vmax=hi))
    title, kwargs = _title("Panel A", r"$\beta$ Comparison", usetex)
    points_b = _scatter_panel(axes[0], results["beta_sw"].to_numpy(),
                              results["beta_sa"].to_numpy(), ratio_plot, sizes, norm_b,
                              results["characteristic"], r"$\beta_{SW} / \beta_{SA}$")
    axes[0].set_xlabel(r"$\beta$ from Sector-Wide", fontsize=14)
    axes[0].set_ylabel(r"$\beta$ from Sector-Adjusted", fontsize=14)
    axes[0].set_title(title, fontsize=20, **kwargs)

    alphas = [results[c].to_numpy() for c in ("alpha_sw", "alpha_sa", "alpha_both")]
    title, kwargs = _title("Panel B", r"Spanning Regression $\alpha$", usetex)
    _box_panel(axes[1], alphas, r"$\alpha$ (annualized, %)", title, kwargs, rng,
               hline=dict(y=0, color="black", linestyle=":", linewidth=0.7, alpha=0.5))
    fig.tight_layout()
    _place_labels(axes[0], points_b)
    fig.savefig(out_dir / "Figure_spanning_slopes_intercepts.pdf", bbox_inches="tight", dpi=300,
                metadata={"CreationDate": None})
    plt.close(fig)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Factor structure of raw returns
# --------------------------------------------------------------------------------------


def _eigenvalue_shares(panel: pd.DataFrame) -> tuple:
    """Eigenvalues of the sample covariance matrix, descending, and their total."""
    demeaned = panel - panel.mean()
    cov = (demeaned.T @ demeaned).to_numpy() / len(demeaned)
    eigenvalues = np.linalg.eigvalsh(cov)[::-1]
    return eigenvalues, eigenvalues.sum()


def return_structure(returns: pd.DataFrame, sectors: dict) -> dict:
    """Principal components and own-sector spanning regressions for the return panel.

    The commodity panel keeps only commodities with at least 200 monthly returns in the
    sample window and only months with at least 30 of them, then fills the remaining gaps
    with zeros so that the covariance matrix is taken over a balanced panel. The zero fill
    is a demeaned-return imputation, so it shrinks the eigenvalues of the affected series
    toward zero rather than leaving them undefined.

    Sector portfolios are equal-weighted across every commodity in the sector that is
    present in the window, including those the 200-month screen excludes from the
    principal component panel, and are formed before the month screen.
    """
    kept = [c for c in returns.columns if returns[c].notna().sum() >= MIN_OBS_COMMODITY]

    panel = returns[kept]
    panel = panel[panel.notna().sum(axis=1) >= MIN_COMMODITIES_PER_MONTH].fillna(0.0)
    eig_ind, tot_ind = _eigenvalue_shares(panel)

    sector_returns = pd.DataFrame(
        {s: returns[[c for c in returns.columns if sectors[c] == s]].mean(axis=1)
         for s in SECTOR_ORDER},
        index=returns.index)
    eig_sec, tot_sec = _eigenvalue_shares(sector_returns.dropna())

    def spanning(own_only: bool) -> pd.DataFrame:
        rows = []
        for name in kept:
            y = returns[name].to_numpy()
            x = (sector_returns[sectors[name]].to_numpy().reshape(-1, 1) if own_only
                 else sector_returns.to_numpy())
            valid = ~np.isnan(y) & ~np.any(np.isnan(x), axis=1)
            if valid.sum() < MIN_OBS_SECTOR_REGRESSION:
                continue
            y_v = y[valid]
            x_v = np.column_stack([np.ones(valid.sum()), x[valid]])
            beta = np.linalg.lstsq(x_v, y_v, rcond=None)[0]
            r2 = 1 - np.var(y_v - x_v @ beta) / np.var(y_v)
            rows.append({"commodity": name, "sector": sectors[name], "r2": r2 * 100})
        return pd.DataFrame(rows)

    cumulative = np.cumsum(eig_ind / tot_ind)
    return {
        "kept": kept,
        "share_ind": eig_ind / tot_ind * 100,
        "share_sec": eig_sec / tot_sec * 100,
        "sector_months": int(sector_returns.dropna().shape[0]),
        "effective_rank": int(np.searchsorted(cumulative, 0.90) + 1),
        "participation_ratio": float(tot_ind ** 2 / (eig_ind ** 2).sum()),
        "r2_own": spanning(own_only=True),
        "r2_all": spanning(own_only=False),
    }


def figure_return_structure(structure: dict, out_dir: Path, usetex: bool) -> None:
    """Draw the 1x2 return-structure figure: eigenvalue shares, then own-sector fit."""
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.size"] = 13
    if not usetex:
        plt.rcParams["mathtext.fontset"] = "cm"

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    n_shown = 10
    positions = np.arange(n_shown)
    width = 0.4
    share_ind = structure["share_ind"][:n_shown]
    share_sec = np.concatenate(
        [structure["share_sec"], [np.nan] * (n_shown - len(structure["share_sec"]))])

    ax = axes[0]
    ax.bar(positions - width / 2, share_ind, width, label="Individual commodities",
           color=DARK, edgecolor="black", linewidth=0.5)
    ax.bar(positions + width / 2, share_sec, width, label="Sector portfolios",
           color=LIGHT, edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Share of total variance (%)")
    title, kwargs = _title("Panel A", "Principal component structure", usetex)
    ax.set_title(title, fontsize=14, **kwargs)
    ax.set_xticks(positions)
    ax.set_xticklabels([str(i + 1) for i in range(n_shown)])
    ax.legend(loc="upper right", frameon=False, fontsize=12)
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for offset, value in ((-width / 2, share_ind[0]), (width / 2, share_sec[0])):
        ax.annotate(f"{value:.1f}%", xy=(offset, value), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=11)

    ax = axes[1]
    own = [structure["r2_own"].loc[structure["r2_own"]["sector"] == s, "r2"].median()
           for s in SECTOR_ORDER]
    allfive = [structure["r2_all"].loc[structure["r2_all"]["sector"] == s, "r2"].median()
               for s in SECTOR_ORDER]
    positions = np.arange(len(SECTOR_ORDER))
    width = 0.38
    ax.bar(positions - width / 2, own, width, label="Own sector",
           color=DARK, edgecolor="black", linewidth=0.5)
    ax.bar(positions + width / 2, allfive, width, label="All five sectors",
           color=LIGHT, edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Sector")
    ax.set_ylabel(r"Median $R^2$ (%)")
    title, kwargs = _title("Panel B", "Variance explained by sector portfolios", usetex)
    ax.set_title(title, fontsize=14, **kwargs)
    ax.set_xticks(positions)
    ax.set_xticklabels(SECTOR_LABELS, fontsize=12)
    ax.legend(loc="upper right", frameon=False, fontsize=12)
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, 100)

    fig.tight_layout()
    fig.savefig(out_dir / "Figure_raw_return_structure.pdf", bbox_inches="tight", dpi=300,
                metadata={"CreationDate": None})
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------------


def report_spanning(results: pd.DataFrame) -> None:
    """Print the summary statistics of the spanning figures."""
    n = len(results)
    below = (results["r2_sw"] > results["r2_sa"]).sum()
    print(f"\nFigure_Spanning and Figure_spanning_slopes_intercepts: {n} characteristics")
    print("\nunivariate R-squared")
    print(f"  below the 45-degree line   {below} of {n} ({below / n:.0%})")
    print(f"  median R2 on sector-wide   {results['r2_sw'].median():.1%}")
    print(f"  median R2 on sector-adj    {results['r2_sa'].median():.1%}")
    print("\nunivariate slopes")
    print(f"  median beta sector-wide    {results['beta_sw'].median():.2f}")
    print(f"  median beta sector-adj     {results['beta_sa'].median():.2f}")
    print("\nintercepts, annualized %")
    print(f"  {'specification':22s} {'median |a|':>11s} {'|t|>1.96':>9s} {'|t|>1.645':>10s}")
    for label, alpha, tstat in (("sector-wide", "alpha_sw", "t_sw"),
                                ("sector-adjusted", "alpha_sa", "t_sa"),
                                ("bivariate SW + SA", "alpha_both", "t_both")):
        n5 = int((results[tstat].abs() > T_CRIT_5).sum())
        n10 = int((results[tstat].abs() > T_CRIT_10).sum())
        print(f"  {label:22s} {results[alpha].abs().median():11.2f} {n5:9d} {n10:10d}")


def report_structure(structure: dict) -> None:
    """Print the statistics of ``Figure_raw_return_structure``."""
    share_ind, share_sec = structure["share_ind"], structure["share_sec"]
    print(f"\nFigure_RawReturnStructure: {len(structure['kept'])} commodities")
    print("\nvariance shares")
    print(f"  PC1 individual             {share_ind[0]:.1f}%")
    print(f"  PC1 sector portfolios      {share_sec[0]:.1f}%")
    print(f"  first five individual      {share_ind[:5].sum():.1f}%")
    print(f"  first ten individual       {share_ind[:10].sum():.1f}%")
    print(f"  effective rank (90%)       {structure['effective_rank']}")
    print(f"  participation ratio        {structure['participation_ratio']:.1f}")
    print("\nmedian R-squared on sector portfolios, %")
    print(f"  {'sector':20s} {'own':>7s} {'all five':>9s}")
    for sector in SECTOR_ORDER:
        own = structure["r2_own"].loc[structure["r2_own"]["sector"] == sector, "r2"]
        allf = structure["r2_all"].loc[structure["r2_all"]["sector"] == sector, "r2"]
        print(f"  {sector:20s} {own.median():7.2f} {allf.median():9.2f}")
    print(f"  {'all commodities':20s} "
          f"{structure['r2_own']['r2'].median():7.2f} "
          f"{structure['r2_all']['r2'].median():9.2f}")


def main() -> int:
    warnings.filterwarnings("ignore", category=FutureWarning)

    root = project_root()
    out_dir = root / "Latex" / "FiguresNew"
    out_dir.mkdir(parents=True, exist_ok=True)

    with pd.HDFStore(root / "Data" / PANEL, "r") as store:
        members = store.select("/meta/membership").astype(bool)
        hml = {c: store.select(f"/hml/{c}").loc[SAMPLE[0]:SAMPLE[1]] for c in CONSTRUCTIONS}
        returns = store.select("/returns/monthly").loc[SAMPLE[0]:SAMPLE[1]]

    usetex = _usetex()
    if not usetex:
        print("LaTeX typesetting unavailable; panel titles fall back to mathtext.")

    names = [n for n in members.index[members["main"]] if n in hml["unadjusted"].columns]
    results = spanning_results(hml, names)
    figure_spanning(results, out_dir, usetex)
    report_spanning(results)

    structure = return_structure(returns, load_sectors())
    figure_return_structure(structure, out_dir, usetex)
    report_structure(structure)

    print(f"\nwritten to {out_dir.relative_to(root)}: Figure_spanning.pdf, Figure_spanning_slopes_intercepts.pdf, "
          "Figure_raw_return_structure.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
