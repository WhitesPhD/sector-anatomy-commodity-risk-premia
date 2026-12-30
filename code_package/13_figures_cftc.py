"""Trader positioning across the business cycle.

Run from anywhere::

    python code_package/13_figures_cftc.py

Reads the intermediate ``Data/cftc_monthly_positions.csv`` built by
``05_build_cftc_positions.py`` and the public recession indicator ``Data/USRECD.csv``,
and writes ``Latex/FiguresNew/Figure_cftc_positions_business_cycle.pdf``. No Bloomberg file is
read here, and nothing in the script is stochastic, so no seed is set.

Specification
-------------
For trader category ``k``, commodity ``i`` and month ``t``, ``NP_{i,t}^{(k)}`` is the net
position normalized by open interest, the same series ``06_table_cftc_segmentation.py``
decomposes. The figure plots

    bar(k, state) = mean over months t in state of  mean over i reported in t of NP_{i,t}^{(k)},

in percent. Each month weights equally and each commodity reported in a month weights
equally within it, so a month with few reported commodities counts as much as a full
cross-section.

The bars carry no error bars. The console reports a Welch two-sample ``t`` test on the two
groups of monthly means, oriented as expansion minus recession.

Cross-section
-------------
The statistic averages over commodities, not over sectors. The commodities included are
those carrying a sector in ``config/const.yaml``, read through
``lib.decomposition.load_sectors`` as in ``06_table_cftc_segmentation.py``. The ``sector``
column of the intermediate CSV is not read here.

Recession months
----------------
FRED's daily ``USRECD`` aggregated to calendar months: a month is a recession month if the
indicator equals one on any of its days. Each month is classified by its own indicator.
The count of recession months in the main sample, March 1987 to June 2024, and in the
positioning window is printed on every run.

Sample
------
Every commodity-month of the intermediate panel enters.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.decomposition import load_sectors  # noqa: E402
from lib.business_cycle import recession_months  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402

PANEL_NAME = "cftc_monthly_positions.csv"
FIGURE_NAME = "Figure_cftc_positions_business_cycle"

#: Column prefix to the label the figure uses, in plotting order.
CATEGORIES = {"ProdMerc": "Producers", "Swap": "Swap Dealers", "MMoney": "Managed Money"}

#: Main sample, over which the recession-month count is printed.
MAIN_SAMPLE = ("1987-03", "2024-06")


def figures_dir() -> Path:
    """Output directory ``Latex/FiguresNew``, created if missing."""
    path = project_root() / "Latex" / "FiguresNew"
    path.mkdir(parents=True, exist_ok=True)
    return path


def monthly_means(panel: pd.DataFrame, sectors: Dict[str, str]) -> pd.DataFrame:
    """Cross-sectional mean net position per month, in percent, one column per category.

    The cross-section is the commodities carrying a sector in ``config/const.yaml`` and
    reported in that month.
    """
    covered = panel[panel["commodity"].isin(sectors)]
    months = covered["date"].dt.to_period("M")
    return pd.DataFrame(
        {prefix: 100 * covered.groupby(months)[f"{prefix}_Net_OI"].mean()
         for prefix in CATEGORIES}
    )


def split(means: pd.DataFrame, recessions: pd.PeriodIndex) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Monthly means split into expansion months and recession months."""
    flag = means.index.isin(recessions)
    return means[~flag], means[flag]


def compute(panel: pd.DataFrame, sectors: Dict[str, str],
            recessions: pd.PeriodIndex) -> pd.DataFrame:
    """One row per trader category: the two bars, their difference and the Welch ``t``.

    The difference is recession minus expansion; the ``t`` is of expansion minus recession.
    """
    expansion, recession = split(monthly_means(panel, sectors), recessions)

    rows: List[dict] = []
    for prefix, label in CATEGORIES.items():
        left, right = expansion[prefix].dropna(), recession[prefix].dropna()
        test = stats.ttest_ind(left, right, equal_var=False)
        rows.append({
            "category": prefix,
            "label": label,
            "expansion": left.mean(),
            "recession": right.mean(),
            "difference": right.mean() - left.mean(),
            "t_expansion_minus_recession": float(test.statistic),
            "p_value": float(test.pvalue),
            "n_months_expansion": int(left.size),
            "n_months_recession": int(right.size),
        })
    return pd.DataFrame(rows)


def draw(results: pd.DataFrame) -> List[Path]:
    """Grouped bars, one pair per trader category."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 12,
        "axes.linewidth": 0.9,
        "figure.dpi": 150,
    })
    fig, ax = plt.subplots(figsize=(7.2, 5.0))

    width = 0.32
    centers = range(len(results))
    series = (
        ("expansion", "Expansions", "0.78", None, "0.35"),
        ("recession", "Recessions", "0.38", "///", "0.0"),
    )
    for offset, (column, label, color, hatch, text_color) in zip((-width / 2, width / 2), series):
        values = results[column].to_numpy()
        ax.bar([c + offset for c in centers], values, width, label=label,
               color=color, edgecolor="black", linewidth=0.9, hatch=hatch, zorder=2)
        for center, value in zip(centers, values):
            ax.annotate(f"{value:.1f}", (center + offset, value),
                        textcoords="offset points", xytext=(0, 5 if value >= 0 else -14),
                        ha="center", color=text_color, fontsize=11.5)

    ax.axhline(0, color="0.5", linewidth=0.8, zorder=1)
    ax.set_xticks(list(centers))
    ax.set_xticklabels(results["label"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Net position / Open interest (%)")
    ax.set_ylim(-30, 17)
    ax.set_yticks([-30, -20, -10, 0, 10])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper left", frameon=True, edgecolor="black", fontsize=12)
    fig.tight_layout()

    path = figures_dir() / f"{FIGURE_NAME}.pdf"
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return [path]


def report(panel: pd.DataFrame, sectors: Dict[str, str], results: pd.DataFrame,
           recessions: pd.PeriodIndex) -> None:
    """Print the plotted means, the Welch test and the recession-month counts."""
    covered = sorted(set(panel["commodity"]) & set(sectors))
    months = panel["date"].dt.to_period("M")
    print(f"{len(panel):,} commodity-months, {months.min()} to {months.max()}, "
          f"{len(covered)} commodities of the {len(sectors)} in the sector map")

    main = pd.period_range(*MAIN_SAMPLE, freq="M")
    print(f"\nrecession months (USRECD): {recessions.isin(main).sum()} of {len(main)} in the "
          f"main sample {MAIN_SAMPLE[0]} to {MAIN_SAMPLE[1]}, "
          f"{recessions.isin(months.unique()).sum()} of {months.nunique()} here")

    print("\nmonthly cross-sectional means, percent of open interest")
    print(f"  {'':15s} {'expansion':>10s} {'recession':>10s} {'difference':>11s} "
          f"{'t':>7s} {'p':>7s}")
    for _, row in results.iterrows():
        print(f"  {row['label']:15s} {row['expansion']:10.2f} {row['recession']:10.2f} "
              f"{row['difference']:11.2f} {row['t_expansion_minus_recession']:7.2f} "
              f"{row['p_value']:7.3f}")
    first = results.iloc[0]
    print(f"  months: {int(first['n_months_expansion'])} expansion, "
          f"{int(first['n_months_recession'])} recession")


def main() -> int:
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()

    panel = pd.read_csv(project_root() / "Data" / PANEL_NAME, parse_dates=["date"])
    sectors = load_sectors()
    recessions = recession_months()
    results = compute(panel, sectors, recessions)
    report(panel, sectors, results, recessions)
    for path in draw(results):
        print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
