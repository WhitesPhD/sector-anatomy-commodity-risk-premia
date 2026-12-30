"""Segmentation diagnostics on CFTC trader positions.

Run from anywhere::

    python code_package/06_table_cftc_segmentation.py

Reads the intermediate ``Data/cftc_monthly_positions.csv`` built by
``05_build_cftc_positions.py`` and writes ``Latex/TablesNew/Table_cftc_segmentation.tex``.
No raw file is read here.

Specification
-------------
For trader category ``k``, commodity ``i`` and month ``t``, let ``NP`` be the net position
normalized by open interest. It is split into the average over the commodities of its own
sector and the deviation from that average,

    NP_{i,t}^{(k)} = NP_{i,t}^{(k),SW} + NP_{i,t}^{(k),SA},
    NP_{i,t}^{(k),SW} = mean over j in s(i) of NP_{j,t}^{(k)}.

The average is taken over the commodities of the sector that are reported in month ``t``.
Unlike the characteristic decomposition in ``lib/decomposition.py``, the split is applied
to ``NP`` itself, with no rank transform.

Panel A is the sector-wide share of cross-sectional variance,
``R2_t = Var_i(NP^{SW}) / Var_i(NP)``, aggregated over months by both the mean and the
median.

Panel B is the pooled Pearson correlation, over all commodity-months, between a
speculator's component and the producers' component of the same type.

The hedging measure
-------------------
Panel B is computed twice. Under the net measure the producer leg is net
Producer/Merchant/Processor/User positions over open interest. The gross-short measure
replaces that leg with gross short Producer/Merchant/Processor/User positions over open
interest.

Gross short rises with hedging demand while net positions fall, so the gross-short leg
enters with a minus sign. The reported correlation then carries the same orientation as the
net-based figures: negative means the speculator takes the other side of hedging demand.
The correlation against ``+`` gross short is its exact negative.

Table layout
------------
The table has one column per trader category and carries the two hedging measures as
separate panels. Panel B is the net measure; Panel C is the same correlation with the
gross-short producer leg. Panel A carries the gross-short variance share as one further
row, filled only in the Producers column. Panel A gives the mean over months with the
median month in parentheses.

Sectors
-------
The sector map comes from ``config/const.yaml`` through ``lib.decomposition.load_sectors``,
the same map used for the characteristic decomposition.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import tables as tb  # noqa: E402
from lib.decomposition import load_sectors  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402

PANEL_NAME = "cftc_monthly_positions.csv"
TABLE_NAME = "Table_cftc_segmentation.tex"

CATEGORIES = {"Swap": "Swap Dealers", "MMoney": "Managed Money", "ProdMerc": "Producers"}

def wide(panel: pd.DataFrame, column: str) -> pd.DataFrame:
    """Months by commodities, from the long intermediate."""
    return panel.pivot(index="date", columns="commodity", values=column)


def sector_split(
    frame: pd.DataFrame, sectors: Dict[str, str]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split each month's cross-section into its sector average and the deviation from it.

    The average is over the commodities of the sector reported in that month.
    """
    data = frame[[c for c in frame.columns if c in sectors]]
    labels = pd.Index([sectors[c] for c in data.columns], name="sector")
    averaged = data.T.groupby(labels).transform("mean").T
    sector_wide = pd.DataFrame(averaged.to_numpy(), index=data.index, columns=data.columns)
    sector_wide = sector_wide.where(data.notna())
    return data, sector_wide, data - sector_wide


def variance_share(total: pd.DataFrame, sector_wide: pd.DataFrame) -> pd.Series:
    """Sector-wide share of cross-sectional variance, month by month."""
    return sector_wide.var(axis=1, ddof=0) / total.var(axis=1, ddof=0)


def pooled_correlation(left: pd.DataFrame, right: pd.DataFrame) -> Tuple[float, int]:
    """Pearson correlation over all commodity-months where both are observed."""
    joined = pd.concat([left.stack(), right.stack()], axis=1).dropna()
    return float(joined.corr().iloc[0, 1]), len(joined)


def compute(panel: pd.DataFrame, sectors: Dict[str, str]) -> pd.DataFrame:
    components: Dict[str, Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
    rows = []

    for prefix in CATEGORIES:
        total, sw, sa = sector_split(wide(panel, f"{prefix}_Net_OI"), sectors)
        components[prefix] = (total, sw, sa)
        share = variance_share(total, sw)
        rows.append({
            "panel": "A", "measure": "net", "category": prefix,
            "statistic": "sector-wide variance share (%)",
            "mean": 100 * share.mean(), "median": 100 * share.median(),
            "n_months": int(share.notna().sum()), "n_obs": int(total.notna().sum().sum()),
        })

    # The gross-short hedging leg, entered with a minus sign so that a larger hedging
    # demand moves it in the same direction as the net producer series.
    hedging = -wide(panel, "ProdMerc_Short_OI")
    total_h, sw_h, sa_h = sector_split(hedging, sectors)
    share_h = variance_share(total_h, sw_h)
    rows.append({
        "panel": "A", "measure": "gross short", "category": "ProdMerc",
        "statistic": "sector-wide variance share (%)",
        "mean": 100 * share_h.mean(), "median": 100 * share_h.median(),
        "n_months": int(share_h.notna().sum()), "n_obs": int(total_h.notna().sum().sum()),
    })

    legs = {
        "net": (components["ProdMerc"][1], components["ProdMerc"][2]),
        "gross short": (sw_h, sa_h),
    }
    for measure, (prod_sw, prod_sa) in legs.items():
        for prefix in ("Swap", "MMoney"):
            for tag, speculator, producer in (
                ("SW", components[prefix][1], prod_sw),
                ("SA", components[prefix][2], prod_sa),
            ):
                rho, n = pooled_correlation(speculator, producer)
                rows.append({
                    "panel": f"B_{tag}", "measure": measure, "category": prefix,
                    "statistic": f"corr with producer {tag}",
                    "mean": rho, "median": np.nan, "n_months": np.nan, "n_obs": n,
                })
    return pd.DataFrame(rows)


def cell(results: pd.DataFrame, panel: str, measure: str, category: str,
         statistic: str = "mean") -> float:
    """One number from the results frame, or ``nan`` if that combination is not computed."""
    hit = results[(results["panel"] == panel) & (results["measure"] == measure)
                  & (results["category"] == category)]
    return float(hit[statistic].iloc[0]) if len(hit) else float("nan")


def share(value) -> str:
    """A variance share in percent, to one decimal place."""
    return tb.pct(value, 1, already_percent=True)


def share_pair(mean_value, median_value) -> str:
    """The mean over months with the median month in parentheses."""
    if share(mean_value) == tb.MISSING:
        return tb.MISSING
    return f"{share(mean_value)} ({share(median_value)})"


def corr(value) -> str:
    """A correlation to three places, with a math minus so the column stays aligned."""
    text = tb.num(value, 3)
    return f"$-${text[1:]}" if text != tb.MISSING and text.startswith("-") else text


def caption_text(positions: pd.DataFrame, sectors: Dict[str, str]) -> str:
    """The caption, with the sample line computed from the data."""
    first, last = positions["date"].min(), positions["date"].max()
    n_commodities = len(set(positions["commodity"]) & set(sectors))
    text = (
        r"For each CFTC trader category $k$, commodity $i$ and month $t$, the net position "
        r"normalized by open interest is split into a sector-wide component, the average "
        r"over the commodities of the same sector reported in month $t$, and a "
        r"sector-adjusted component, the deviation from that average. Panel~A reports the "
        r"sector-wide share of cross-sectional variance, "
        r"$R_t^{2,(k)} = \mathrm{Var}_i(NP_{i,t}^{(k),SW}) / \mathrm{Var}_i(NP_{i,t}^{(k)})$, "
        r"as its mean over months, with the median month in parentheses; the "
        r"sector-adjusted share is the complement. The third row repeats the sector-wide "
        r"share with the producer leg measured by gross short rather than net positions. "
        r"Panels~B and~C report the correlation between a "
        r"speculator's component and the producers' component of the same type, pooled "
        r"across all commodity-months. Panel~B measures the producer leg by net "
        r"producer, merchant, processor and user positions, Panel~C by gross short "
        r"positions of the same category entered with a minus sign, so that in both panels "
        r"a negative correlation means the speculator holds the opposite side of producer "
        r"hedging. A dash marks a cell to which the measure does not apply. "
    )
    return text + (f"Sample: {first:%B %Y} to {last:%B %Y}, {n_commodities} commodities, "
                   f"{len(positions):,} commodity-months.")


def write_table(results: pd.DataFrame, positions: pd.DataFrame,
                sectors: Dict[str, str]) -> Path:
    """Emit the table, one column per trader category and one panel per hedging measure."""
    order = ["Swap", "MMoney", "ProdMerc"]
    net = [(cell(results, "A", "net", c), cell(results, "A", "net", c, "median"))
           for c in order]
    gross = (cell(results, "A", "gross short", "ProdMerc"),
             cell(results, "A", "gross short", "ProdMerc", "median"))

    table = tb.Table(
        "lccc",
        caption=caption_text(positions, sectors),
        label="tab:cftc_segmentation",
        title="Segmented risk transfer.",
    )
    table.header(["", *(CATEGORIES[c] for c in order)])
    table.rule()

    table.panel("Panel A: Variance decomposition")
    table.row(r"Sector-wide share (\%)", [share_pair(m, q) for m, q in net])
    table.row(r"Sector-adjusted share (\%)",
              [share_pair(100 - m, 100 - q) for m, q in net])
    table.row(r"Sector-wide share, gross short (\%)", [None, None, share_pair(*gross)])
    table.space()

    for name, measure in (("Panel B: Correlation with net producer positions", "net"),
                          ("Panel C: Correlation with gross short producer positions",
                           "gross short")):
        table.panel(name)
        for tag, label in (("SW", r"Sector-wide ($\rho^{SW}$)"),
                           ("SA", r"Sector-adjusted ($\rho^{SA}$)")):
            table.row(label, [cell(results, f"B_{tag}", measure, "Swap"),
                              cell(results, f"B_{tag}", measure, "MMoney"), None],
                      formatter=corr)
        if measure == "net":
            table.space()

    return table.write(tb.tables_dir() / TABLE_NAME,
                       script="06_table_cftc_segmentation.py")


def main() -> int:
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()

    data_dir = project_root() / "Data"
    panel = pd.read_csv(data_dir / PANEL_NAME, parse_dates=["date"])

    sectors = load_sectors()
    covered = sorted(set(panel["commodity"]) & set(sectors))
    print(f"{len(panel):,} commodity-months, {panel['date'].min():%Y-%m} to "
          f"{panel['date'].max():%Y-%m}, {len(covered)} commodities")

    results = compute(panel, sectors)

    def show(row: pd.Series) -> str:
        if row["panel"] == "A":
            got = f"mean {row['mean']:6.1f}  median {row['median']:6.1f}"
        else:
            got = f"{row['mean']:+.3f}"
        return f"  {CATEGORIES[row['category']]:15s} {row['measure']:12s} {got}"

    print("\nPanel A: sector-wide share of cross-sectional variance (%)")
    for _, row in results[results["panel"] == "A"].iterrows():
        print(show(row))
    for tag, label in (("B_SW", "sector-wide"), ("B_SA", "sector-adjusted")):
        print(f"\nPanel B: correlation with producer positions, {label} component")
        for _, row in results[results["panel"] == tag].iterrows():
            print(show(row))
    print(f"\nwrote {write_table(results, panel, sectors)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
