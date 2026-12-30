"""Business-cycle sensitivity of risk-adjusted returns.

Run from anywhere::

    python code_package/17_figure_delta_sr.py

Reads the high-minus-low returns ``/hml/{unadjusted,sector_wide,sector_adjusted}`` and the
main-sample definition ``/meta/sample`` and ``/meta/membership`` from the intermediate
``Data/commodity_panel.h5``, and the public recession indicator ``Data/USRECD.csv``. Writes
``Latex/FiguresNew/Figure_delta_sharpe_ratio.pdf``. No Bloomberg file is read here.

Statistic
---------
For characteristic ``j`` and construction ``c``, ``r_{j,c,t}`` is the monthly return on the
high-minus-low tercile portfolio, high tercile minus low tercile, equal weights within
tercile, with the characteristic oriented by its sign in ``config/characteristic_signs.yaml``
before the sort (``03_build_portfolios.py``). With ``R`` the recession months and ``E`` the
remaining months of the main sample,

    SR_{j,c}(S) = sqrt(12) * mean_{t in S}(r_{j,c,t}) / sd_{t in S}(r_{j,c,t}),

    Delta SR_{j,c} = SR_{j,c}(R) - SR_{j,c}(E),

with the sample standard deviation (``ddof = 1``). The high-minus-low portfolio is
self-financing, so no risk-free rate is subtracted. Each characteristic contributes one
point per construction: 46 characteristics, three constructions. The box of each
construction spans the interquartile range with the median marked, and the whiskers reach
the smallest and largest value, so no point is drawn as an outlier. Points are spread
horizontally by a uniform jitter for legibility only; the jitter carries no information and
is drawn with a fixed seed so that the figure is reproducible.

Each characteristic uses every month of the main sample, March 1987 to June 2024, in which
its high-minus-low return is observed. The statistic is descriptive; no test is computed.

Recession months
----------------
FRED's daily ``USRECD`` aggregated to calendar months: a month is a recession month if the
indicator equals one on any of its days. Each month is classified by its own indicator.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.business_cycle import recession_months  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402
from lib.rppca import CONSTRUCTIONS, LABELS, MONTHS, PANEL  # noqa: E402

FIGURE_NAME = "Figure_delta_sharpe_ratio"

SAMPLE = "main"

#: Seed of the horizontal jitter of the points. Nothing else in the script is stochastic.
SEED = 20260923

#: Half-width of the horizontal jitter, in units of the spacing between boxes.
JITTER = 0.12

#: Box fill per construction, darkest first, as grey levels.
FILLS = {"unadjusted": "#4a4a4a", "sector_wide": "#7a7a7a", "sector_adjusted": "#bdbdbd"}


def figures_dir() -> Path:
    """Output directory ``Latex/FiguresNew``, created if missing."""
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


def sharpe(returns: pd.Series) -> float:
    """Annualized Sharpe ratio of a monthly self-financing return."""
    return float(returns.mean() / returns.std() * np.sqrt(MONTHS))


def delta_sr(hml: Dict[str, pd.DataFrame], names: List[str],
             recessions: pd.PeriodIndex) -> pd.DataFrame:
    """One row per characteristic and construction: the two Sharpe ratios and their change."""
    rows = []
    for c in CONSTRUCTIONS:
        for name in names:
            series = hml[c][name].dropna()
            flag = series.index.to_period("M").isin(recessions)
            rec, exp = series[flag], series[~flag]
            sr_rec, sr_exp = sharpe(rec), sharpe(exp)
            rows.append({
                "construction": c,
                "characteristic": name,
                "sr_recession": sr_rec,
                "sr_expansion": sr_exp,
                "delta_sr": sr_rec - sr_exp,
                "n_recession": int(rec.size),
                "n_expansion": int(exp.size),
            })
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Median, quartiles, range and share below zero of ``Delta SR`` per construction."""
    out = {}
    for c in CONSTRUCTIONS:
        d = results.loc[results["construction"] == c]
        x = d["delta_sr"]
        out[c] = {
            "N": int(x.size),
            "median": x.median(),
            "q25": x.quantile(0.25),
            "q75": x.quantile(0.75),
            "min": x.min(),
            "max": x.max(),
            "share_negative": float((x < 0).mean()),
            "n_negative": int((x < 0).sum()),
        }
    return pd.DataFrame(out).T


# --------------------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------------------


def draw(results: pd.DataFrame) -> Path:
    """Box plot of ``Delta SR`` per construction with the characteristics overlaid."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 13,
        "axes.linewidth": 0.8,
    })
    fig, ax = plt.subplots(figsize=(8.95, 6.5))
    rng = np.random.default_rng(SEED)

    data = [results.loc[results["construction"] == c, "delta_sr"].to_numpy()
            for c in CONSTRUCTIONS]
    positions = np.arange(1, len(CONSTRUCTIONS) + 1)

    for pos, values in zip(positions, data):
        x = pos + rng.uniform(-JITTER, JITTER, size=values.size)
        ax.scatter(x, values, s=10, color="black", alpha=0.35, linewidths=0, zorder=1)

    boxes = ax.boxplot(
        data, positions=positions, widths=0.5, whis=(0, 100), showfliers=False,
        patch_artist=True,
        boxprops=dict(linewidth=0.8, edgecolor="black"),
        whiskerprops=dict(linewidth=0.8, color="black"),
        capprops=dict(linewidth=0.8, color="black"),
        medianprops=dict(linewidth=1.5, color="black"),
        zorder=2,
    )
    for patch, c in zip(boxes["boxes"], CONSTRUCTIONS):
        patch.set_facecolor(FILLS[c])
        patch.set_alpha(0.7)

    ax.axhline(0, color="black", linestyle=":", linewidth=0.8, alpha=0.6, zorder=0)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.8, alpha=0.3)
    ax.set_axisbelow(True)

    # Headroom above the highest whisker so the median labels clear it.
    low = min(v.min() for v in data)
    high = max(v.max() for v in data)
    span = high - low
    ax.set_ylim(low - 0.05 * span, high + 0.12 * span)

    label_y = blended_transform_factory(ax.transData, ax.transAxes)
    for pos, values in zip(positions, data):
        ax.text(pos, 0.97, f"median {np.median(values):+.2f}",
                transform=label_y, ha="center", va="baseline", fontsize=10,
                fontstyle="italic")

    ax.set_xticks(positions)
    ax.set_xticklabels([LABELS[c] for c in CONSTRUCTIONS])
    ax.set_xlim(0.5, len(CONSTRUCTIONS) + 0.5)
    ax.set_ylabel("ΔSR (recession − expansion, annualized)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()

    path = figures_dir() / f"{FIGURE_NAME}.pdf"
    fig.savefig(path, bbox_inches="tight", format="pdf", metadata={"CreationDate": None})
    plt.close(fig)
    return path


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

    print("\nDelta SR = SR(recession) - SR(expansion), annualized")

    def block(title: str, table: pd.DataFrame) -> None:
        print(f"\n{title}")
        print(f"  {'':16s}{'N':>4s}{'median':>9s}{'q25':>8s}{'q75':>8s}{'min':>8s}"
              f"{'max':>8s}{'<0':>9s}")
        for c, r in table.iterrows():
            print(f"  {LABELS[c]:16s}{int(r['N']):4d}{r['median']:+9.2f}{r['q25']:+8.2f}"
                  f"{r['q75']:+8.2f}{r['min']:+8.2f}{r['max']:+8.2f}"
                  f"{int(r['n_negative']):4d} ({r['share_negative']:.0%})")

    table = summarize(results)
    block("summary across characteristics", table)



def main() -> int:
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()

    hml, names, window = load()
    recessions = recession_months()
    results = delta_sr(hml, names, recessions)
    report(results, window, recessions)
    path = draw(results)
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
