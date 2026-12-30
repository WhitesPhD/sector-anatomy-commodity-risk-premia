"""Premia of the high-minus-low portfolios in expansions and recessions.

Run from anywhere::

    python code_package/20_figures_cycle_premia.py

Reads the high-minus-low returns ``/hml/{unadjusted,sector_wide,sector_adjusted}`` and the
main-sample definition ``/meta/sample`` and ``/meta/membership`` from the intermediate
``Data/commodity_panel.h5``, and the public recession indicator through
``lib.business_cycle.recession_months``. No Bloomberg file is read here.

Figures written
---------------
============================  ================
``Figure_premia_expansions``  expansion months
``Figure_premia_recessions``  recession months
============================  ================

Each is written as PDF into ``Latex/FiguresNew/``.

What is estimated
-----------------
For characteristic ``j`` and construction ``c``, ``r_{j,c,t}`` is the monthly return on the
high-minus-low tercile portfolio, high tercile minus low tercile, equal weights within
tercile, with the characteristic oriented by its sign in ``config/characteristic_signs.yaml``
before the sort (``03_build_portfolios.py``). With ``S`` the recession months ``R`` or the
remaining months ``E`` of the main sample, each bar is the arithmetic time-series average,
annualized and in percent,

    mu_{j,c}(S) = 100 * 12 * mean_{t in S}(r_{j,c,t}).

The high-minus-low portfolio is self-financing, so no risk-free rate is subtracted. The
dashed vertical line and the label above each panel give the median of ``mu_{j,c}(S)``
across the characteristics of that construction.

A bar is dark gray if the mean is significantly different from zero at the 5% level,
two-sided, with Newey-West standard errors, and light gray otherwise. The test comes from
one regression per characteristic and construction over all its months,

    r_{j,c,t} = a + b * 1[t in R] + e_t,

so that ``a`` is the expansion mean and ``a + b`` the recession mean, each tested against
zero with a HAC covariance of ``floor(4 (T/100)^(2/9))`` lags (``lib.inference``).
Estimating on the full sample keeps the months in calendar order, so the lags never join the
last month of one recession to the first month of the next.

Each characteristic uses every month of the main sample (``/meta/sample``) in which its
high-minus-low return exists; the number of months per regime is printed at run time.

Characteristics are ordered alphabetically by their short names in
``lib.labels.CHARACTERISTIC_LABELS``, the names every figure uses, and the three panels of a
figure share one horizontal axis. The axis starts from a fixed range per regime and is
widened outward to the next multiple of 5 if any bar falls outside it; widening is
reported.

What is assumed
---------------
Regime means are descriptive. The HAC covariance allows for heteroskedasticity, including a
different variance in each regime, and for serial correlation up to the lag length.

Recession months
----------------
FRED's daily ``USRECD`` aggregated to calendar months: a month is a recession month if the
indicator equals one on any of its days (``lib.business_cycle``). Every other month of the
sample is an expansion month.

Determinism
-----------
Nothing here is stochastic. The PDFs carry no creation date, so rerunning the script on the
same panel reproduces them byte for byte.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.business_cycle import recession_months  # noqa: E402
from lib.inference import newey_west_lags  # noqa: E402
from lib.labels import CHARACTERISTIC_LABELS  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402
from lib.rppca import CONSTRUCTIONS, LABELS, MONTHS, PANEL, PCT  # noqa: E402

SAMPLE = "main"

#: Two-sided significance level that sets the dark gray bars.
LEVEL = 0.05

REGIMES = ("expansion", "recession")

FILES = {
    "expansion": "Figure_premia_expansions",
    "recession": "Figure_premia_recessions",
}

#: Starting horizontal range per regime, in percent per year, before any widening.
XLIMITS = {"expansion": (-8.0, 15.0), "recession": (-14.0, 35.0)}
LIMIT_STEP = 5.0

#: Bar fills: significant at ``LEVEL``, and not.
FILL_SIGNIFICANT = "#808080"
FILL_OTHER = "#d3d3d3"

#: Requested typeface, then a fallback chain for machines without it. The first installed
#: family is used and reported at run time.
FONT_CANDIDATES: Tuple[str, ...] = ("Bookman Old Style", "Bookman", "ITC Bookman",
                                    "DejaVu Serif", "serif")

#: Figure size in inches, width and height.
FIGSIZE = (9.75, 6.0)


def _resolve_font(candidates: Sequence[str] = FONT_CANDIDATES) -> str:
    """First installed family in ``candidates``."""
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
    """``Latex/FiguresNew/``, the directory the Internet Appendix includes figures from."""
    path = project_root() / "Latex" / "FiguresNew"
    path.mkdir(parents=True, exist_ok=True)
    return path


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------


def load() -> Tuple[Dict[str, pd.DataFrame], List[str], Tuple[pd.Timestamp, pd.Timestamp]]:
    """Main-sample high-minus-low returns, the characteristic names and the sample window."""
    with pd.HDFStore(project_root() / "Data" / PANEL, "r") as store:
        windows = store.select("/meta/sample").set_index("sample")
        members = store.select("/meta/membership").astype(bool)
        first, last = windows.loc[SAMPLE, "start"], windows.loc[SAMPLE, "end"]
        names = list(members.index[members[SAMPLE]])
        hml = {c: store.select(f"/hml/{c}").loc[first:last, names] for c in CONSTRUCTIONS}
    return hml, names, (first, last)


# --------------------------------------------------------------------------------------
# Estimation
# --------------------------------------------------------------------------------------


def regime_means(hml: Dict[str, pd.DataFrame], names: List[str],
                 recessions: pd.PeriodIndex) -> pd.DataFrame:
    """One row per construction, characteristic and regime: mean and Newey-West test."""
    #: Contrasts on (a, b) giving the expansion mean ``a`` and the recession mean ``a + b``.
    contrasts = {"expansion": np.array([1.0, 0.0]), "recession": np.array([1.0, 1.0])}
    rows = []
    for c in CONSTRUCTIONS:
        for name in names:
            series = hml[c][name].dropna()
            flag = series.index.to_period("M").isin(recessions)
            exog = np.column_stack([np.ones(series.size), flag.astype(float)])
            fit = sm.OLS(series.to_numpy(), exog).fit(
                cov_type="HAC", cov_kwds={"maxlags": newey_west_lags(series.size)})
            for regime in REGIMES:
                part = series[flag] if regime == "recession" else series[~flag]
                test = fit.t_test(contrasts[regime])
                rows.append({
                    "construction": c,
                    "characteristic": name,
                    "label": label(name),
                    "regime": regime,
                    "months": int(part.size),
                    "mean": float(part.mean()) * MONTHS * PCT,
                    "t": float(np.squeeze(test.tvalue)),
                    "pvalue": float(np.squeeze(test.pvalue)),
                })
    frame = pd.DataFrame(rows)
    frame["significant"] = frame["pvalue"] < LEVEL
    return frame


def axis_limits(values: np.ndarray, start: Tuple[float, float]) -> Tuple[float, float]:
    """The starting range, widened outward to the next multiple of ``LIMIT_STEP``."""
    low, high = start
    if values.min() < low:
        low = np.floor(values.min() / LIMIT_STEP) * LIMIT_STEP
    if values.max() > high:
        high = np.ceil(values.max() / LIMIT_STEP) * LIMIT_STEP
    return float(low), float(high)


# --------------------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------------------


def _bar_panel(ax, data: pd.DataFrame, title: str, xlim: Tuple[float, float]) -> None:
    """Horizontal bars, one per characteristic in label order, first at the top."""
    data = data.sort_values("label", key=lambda s: s.str.lower())
    y = np.arange(len(data))
    values = data["mean"].to_numpy()
    fills = np.where(data["significant"].to_numpy(), FILL_SIGNIFICANT, FILL_OTHER)
    ax.barh(y, values, height=0.8, color=fills, linewidth=0, zorder=2)
    ax.set_ylim(len(data) - 0.5, -0.5)
    ax.set_xlim(*xlim)

    for i, v in enumerate(values):
        ax.text(v, i, f"{v:.2f}", ha="left", va="center", fontsize=6, color="black",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=0.2),
                zorder=3)

    median = float(np.median(values))
    ax.axvline(median, color="black", linestyle="--", linewidth=0.3, zorder=2.5)
    position = (median - xlim[0]) / (xlim[1] - xlim[0])
    ax.text(position, 1.01, f"Median: {median:.2f}", ha="center", va="bottom",
            fontsize=10, transform=ax.transAxes, zorder=3,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=0.2))
    ax.set_title(title, pad=25, fontsize=14)

    ax.set_yticks(y)
    ax.set_yticklabels(data["label"])
    for spine in ax.spines.values():
        spine.set_linewidth(0.3)
        spine.set_color("black")
    ax.tick_params(axis="x", labelsize=8, width=0.3, length=2, colors="black")
    ax.tick_params(axis="y", labelsize=7, width=0.3, length=2, colors="black")
    ax.grid(True, axis="x", linestyle="--", linewidth=0.2, alpha=0.7, zorder=0)
    ax.grid(False, axis="y")
    ax.set_axisbelow(True)


def draw(results: pd.DataFrame, regime: str, xlim: Tuple[float, float]) -> List[Path]:
    """Three panels side by side, unadjusted, sector-wide and sector-adjusted."""
    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "font.size": 10,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": False,
    })
    fig, axes = plt.subplots(1, len(CONSTRUCTIONS), figsize=FIGSIZE,
                             constrained_layout=True)
    for ax, c, name in zip(axes, CONSTRUCTIONS, "ABC"):
        part = results.loc[(results["construction"] == c) & (results["regime"] == regime)]
        _bar_panel(ax, part, LABELS[c], xlim)
        ax.text(0.0, 1.125, f"Panel {name}", fontsize=10, fontweight="bold", ha="left",
                va="bottom", transform=ax.transAxes)
    axes[0].set_ylabel("Characteristic-managed portfolios", fontsize=10)
    axes[1].set_xlabel("Return p.a. (%)", fontsize=10)

    directory = figures_dir()
    pdf = directory / f"{FILES[regime]}.pdf"
    fig.savefig(pdf, bbox_inches="tight", dpi=300, format="pdf", backend="pdf",
                metadata={"CreationDate": None})
    plt.close(fig)
    return [pdf]


# --------------------------------------------------------------------------------------
# Console report
# --------------------------------------------------------------------------------------


def report(results: pd.DataFrame, window: Tuple[pd.Timestamp, pd.Timestamp],
           recessions: pd.PeriodIndex) -> None:
    first, last = window
    main = pd.period_range(first, last, freq="M")
    n_names = results["characteristic"].nunique()
    print(f"main sample {main[0]} to {main[-1]}, {len(main)} months, "
          f"{n_names} characteristics, {len(CONSTRUCTIONS)} constructions")
    print(f"  recession months (USRECD): {int(recessions.isin(main).sum())}")
    print(f"  Newey-West lags on the {len(main)} main-sample months: {newey_west_lags(len(main))}")
    months = results.groupby("regime")["months"].agg(["min", "max"])
    for regime in REGIMES:
        lo, hi = months.loc[regime]
        span = f"{lo}" if lo == hi else f"{lo} to {hi}"
        print(f"  months per characteristic, {regime}: {span}")

    for regime in REGIMES:
        part = results.loc[results["regime"] == regime]
        wide = part.pivot(index="label", columns="construction", values="mean")
        flags = part.pivot(index="label", columns="construction", values="significant")
        wide = wide[list(CONSTRUCTIONS)].sort_index(key=lambda s: s.str.lower())
        print(f"\n{regime}: annualized mean high-minus-low return (%), "
              f"* significant at {LEVEL:.0%} (Newey-West)")
        print(f"  {'characteristic':16s}" + "".join(f"{LABELS[c]:>17s}" for c in CONSTRUCTIONS))
        for name, row in wide.iterrows():
            cells = "".join(f"{row[c]:16.2f}{'*' if flags.loc[name, c] else ' '}"
                            for c in CONSTRUCTIONS)
            print(f"  {name:16s}{cells}")

        print(f"\n  {'':28s}" + "".join(f"{LABELS[c]:>17s}" for c in CONSTRUCTIONS))
        by = part.groupby("construction")
        lines = [
            ("median (%)", lambda d: f"{d['mean'].median():17.2f}"),
        ]
        for title, cell in lines:
            print(f"  {title:28s}" + "".join(cell(by.get_group(c)) for c in CONSTRUCTIONS))


def main() -> int:
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()

    hml, names, window = load()
    recessions = recession_months()
    results = regime_means(hml, names, recessions)
    print(f"font family: {FONT_FAMILY}")
    report(results, window, recessions)

    written = []
    for regime in REGIMES:
        values = results.loc[results["regime"] == regime, "mean"].to_numpy()
        xlim = axis_limits(values, XLIMITS[regime])
        if xlim != XLIMITS[regime]:
            print(f"\n{regime}: horizontal axis widened from {XLIMITS[regime]} to {xlim}")
        written += draw(results, regime, xlim)
    print()
    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
