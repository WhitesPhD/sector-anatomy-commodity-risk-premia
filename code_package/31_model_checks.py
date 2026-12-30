"""Tests of the model of Appendix A against positions and returns (Table IA.23).

Sector-wide share gap
    Each month,

        g_t = share_t(managed money) - share_t(producers),

    where a share is the sector-wide share of the cross-sectional variance of net positions
    over open interest (``MMoney_Net_OI`` and ``ProdMerc_Net_OI``), computed as in
    ``06_table_cftc_segmentation.py``. The mean of ``g`` is tested with Newey-West standard
    errors.

Pricing by hedgers' exposure (Corollary 2)
    A factor holds, at month ``t``, weights proportional to one component of hedgers'
    exposure, scaled to gross exposure 2, over month ``t+1`` (``lib.model_tests``). Exposure
    is minus net Producer/Merchant/Processor/User positions over open interest or, in a
    second version, hedging pressure (hedgers' net short position over their gross
    positions). The sector-adjusted component prices the sector-adjusted tercile
    high-minus-low portfolios of the main-sample characteristics, the sector-wide component
    the sector-wide portfolios, and total exposure, with the two-component model, the
    unadjusted portfolios; each alone, with the commodity market factor, and against the
    market factor alone, with the GRS test of Gibbons, Ross and Shanken (1989), the median
    ``|alpha|`` and the median ``R^2``. The hedging-pressure version drops the
    hedging-pressure portfolio from the test assets.

Writes ``Table_model_checks`` to ``Latex/TablesNew/``. Nothing here is stochastic.

Run from anywhere::

    python code_package/31_model_checks.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import decomposition as dec, tables as tb  # noqa: E402
from lib.model_tests import MONTHS, PCT, channel_tests, mean_test, net_positions  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402

PANEL = "commodity_panel.h5"
POSITIONS = "cftc_monthly_positions.csv"
HEDGING = "hedging_press"


def load() -> dict:
    root = project_root()
    with pd.HDFStore(root / "Data" / PANEL, "r") as store:
        sample = store.select("/meta/sample").set_index("sample").loc["main"]
        start, end = pd.Timestamp(sample["start"]), pd.Timestamp(sample["end"])
        returns = store.select("/returns/monthly")
        members = store.select("/meta/membership").astype(bool)
        names = sorted(members.index[members["main"]])
        test = {key: store.select(f"/hml/{key}")[names]
                for key in ("unadjusted", "sector_wide", "sector_adjusted")}
        pressure = store.select(f"/characteristics/{HEDGING}")
    positions = pd.read_csv(root / "Data" / POSITIONS, parse_dates=["date"])
    positions["date"] = positions["date"] + pd.offsets.MonthEnd(0)
    return {"returns": returns, "test": test, "pressure": pressure, "positions": positions,
            "window": slice(start, end), "sectors": dec.load_sectors()}


def sector_wide_share(frame: pd.DataFrame, sectors: Dict[str, str]) -> pd.Series:
    """Sector-wide share of cross-sectional variance each month."""
    total, wide, _ = dec.decompose(frame, sectors, restandardize=False)
    return wide.var(axis=1, ddof=0) / total.var(axis=1, ddof=0)


def share_gap(data: dict) -> Dict[str, float]:
    managed = sector_wide_share(net_positions(data["positions"], "MMoney"), data["sectors"])
    producers = sector_wide_share(net_positions(data["positions"], "ProdMerc"), data["sectors"])
    gap = (managed - producers).dropna()
    test = mean_test(gap)
    return {"managed": float(managed.mean()), "producers": float(producers.mean()),
            "gap": test["mean"], "t": test["t"], "months": test["months"], "lags": test["lags"],
            "first": gap.index.min(), "last": gap.index.max()}


def cells(result: dict) -> List[str]:
    return [f"{result['p']:.3f}", f"{result['alpha']:.2f}", f"{result['r2']:.1f}"]


def mean_cell(block: dict) -> str:
    f = block["factor"]
    return f"\\multicolumn{{3}}{{c}}{{{f['mean'] * MONTHS * PCT:.2f} ({f['t']:.2f})}}"


def write_table(gap: Dict[str, float], dcot: dict, hp: dict) -> Path:
    caption = (
        "Panel~A reports the monthly sector-wide share of the cross-sectional variance of net "
        "positions over open interest (Table~7 of the main text, Panel~A) for managed money "
        "and producers, and the mean of their difference with a Newey--West $t$-statistic. "
        "Panels~B to~D price the tercile high-minus-low portfolios of the 46 main-sample "
        "characteristics with portfolios that hold each commodity in proportion to a "
        "component of hedgers' exposure, scaled to gross exposure 2 (Corollary~1 of "
        "Appendix~A): the sector-adjusted component $F^A$ on the sector-adjusted portfolios, "
        "the sector-wide component $F^W$, the sector mean of exposure, on the sector-wide "
        "portfolios, and total exposure $F^U$, with the two-component model $(F^W, F^A)$, on "
        "the unadjusted portfolios. Exposure is minus net Producer/Merchant/Processor/User "
        "positions over open interest (Positions) or hedging pressure, with its own portfolio "
        "dropped from the test assets. Each factor set is reported alone, with the commodity "
        "market factor, and against the market factor alone: the GRS $p$-value of "
        "\\citet{gibbons1989test}, and the medians across test assets of $|\\alpha|$ "
        "(annualized, percent) and of the time-series $R^2$ (percent). Factor means are "
        "annualized, in percent, with Newey--West $t$-statistics."
    )
    table = tb.Table("lccc|ccc", caption=caption, label="tab:model_checks",
                     title="Tests of the model.", size="small")
    table.panel("Panel A: Sector-wide share of position variance")
    table.raw_row(["Managed money (\\%)", f"\\multicolumn{{3}}{{c}}{{{gap['managed'] * PCT:.1f}}}",
                   "\\multicolumn{3}{c}{}"])
    table.raw_row(["Producers (\\%)", f"\\multicolumn{{3}}{{c}}{{{gap['producers'] * PCT:.1f}}}",
                   "\\multicolumn{3}{c}{}"])
    table.raw_row(["Difference", f"\\multicolumn{{3}}{{c}}{{{gap['gap'] * PCT:.1f} ({gap['t']:.2f})}}",
                   "\\multicolumn{3}{c}{}"])
    table.rule()
    first, last = dcot["sector_adjusted"], hp["sector_adjusted"]
    table.group([("", 1), (f"Positions, {first['first']:%Y}--{first['last']:%Y}", 3),
                 (f"Hedging pressure, {last['first']:%Y}--{last['last']:%Y}", 3)])
    table.header(["", "GRS $p$", "Med. $|\\alpha|$", "Med. $R^2$",
                  "GRS $p$", "Med. $|\\alpha|$", "Med. $R^2$"])
    panels = (
        ("Panel B: Sector-adjusted portfolios", "sector_adjusted", "$F^A$",
         (("F", "$F^A$"), ("F_MKT", "$F^A$ and market"), ("MKT", "Market only"))),
        ("Panel C: Sector-wide portfolios", "sector_wide", "$F^W$",
         (("F", "$F^W$"), ("F_MKT", "$F^W$ and market"), ("MKT", "Market only"))),
        ("Panel D: Unadjusted portfolios", "unadjusted", "$F^U$",
         (("F", "$F^U$"), ("F_MKT", "$F^U$ and market"), ("WA", "$F^W$ and $F^A$"),
          ("WA_MKT", "$F^W$, $F^A$ and market"), ("MKT", "Market only"))),
    )
    for title, key, symbol, specs in panels:
        table.rule()
        table.panel(title)
        table.raw_row([f"{symbol} mean (\\% p.a.)", mean_cell(dcot[key]), mean_cell(hp[key])])
        for tag, name in specs:
            table.raw_row([name, *cells(dcot[key][tag]), *cells(hp[key][tag])])
        table.raw_row(["Test assets", "", f"{dcot[key]['assets']}", "", "",
                       f"{hp[key]['assets']}", ""])
    path = tb.tables_dir() / "Table_model_checks.tex"
    path.write_text(table.render(script=Path(__file__).name))
    return path


def report(name: str, res: dict) -> None:
    for key in ("sector_adjusted", "sector_wide", "unadjusted"):
        b = res[key]
        print(f"\n{name}: {key} portfolios, {b['first']:%Y-%m} to {b['last']:%Y-%m}, "
              f"{b['months']} months, {b['assets']} test assets")
        print(f"  factor mean {b['factor']['mean'] * MONTHS * PCT:.2f}% a year "
              f"(t {b['factor']['t']:.2f})")
        for tag, r in b.items():
            if isinstance(r, dict) and "grs" in r:
                print(f"  {tag:7s} GRS {r['grs']:.2f}, p {r['p']:.3f}; median |alpha| "
                      f"{r['alpha']:.2f}%; median R2 {r['r2']:.1f}%"
                      + (f"; dropped {r['dropped']}" if r["dropped"] else ""))


def main() -> int:
    data = load()
    gap = share_gap(data)
    print(f"SECTOR-WIDE SHARE GAP ({gap['months']} months, {gap['first']:%Y-%m} to "
          f"{gap['last']:%Y-%m}; Newey-West lags {gap['lags']})")
    print(f"  mean share: managed money {gap['managed'] * PCT:.1f}%, producers "
          f"{gap['producers'] * PCT:.1f}%")
    print(f"  gap {gap['gap'] * PCT:.2f} percentage points (t {gap['t']:.2f})")
    dcot = channel_tests(-net_positions(data["positions"], "ProdMerc"), data)
    hp = channel_tests(data["pressure"], data, drop=(HEDGING,))
    report("POSITIONS", dcot)
    report("HEDGING PRESSURE", hp)
    path = write_table(gap, dcot, hp)
    print(f"\nwrote {path.relative_to(project_root())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
