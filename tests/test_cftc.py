"""Verify the CFTC market selection and the weekly-to-monthly step.

Four properties, on synthetic weekly reports so that no raw file is needed:

1. Only the markets in ``MARKETS`` are kept, and every commodity in ``MARKETS`` has a
   sector in ``config/const.yaml``.
2. The monthly observation is the last report date of the calendar month, and the
   positions, open interest and market label all come from that one report.
3. Where two selected markets are reported on that date, the larger open interest wins.
4. The result does not depend on row order in the source files.

Run: ``python tests/test_cftc.py``
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1] / "code_package"
sys.path.insert(0, str(root))

from lib import cftc  # noqa: E402

MAIN = "CORN - CHICAGO BOARD OF TRADE"
MINI = "MINI CORN - CHICAGO BOARD OF TRADE"
LUMBER_1 = "RANDOM LENGTH LUMBER - CHICAGO MERCANTILE EXCHANGE"
LUMBER_2 = "LUMBER - CHICAGO MERCANTILE EXCHANGE"

DATES = pd.to_datetime(["2011-05-03", "2011-05-10", "2011-05-24", "2011-05-31", "2011-06-07"])


def report(market, date, code, oi, pm_long, pm_short):
    return {
        "Market_and_Exchange_Names": market,
        "Report_Date_as_MM_DD_YYYY": date,
        "date": date,
        "CFTC_Contract_Market_Code": pd.NA,
        "CFTC_Commodity_Code": code,
        "Open_Interest_All": oi,
        "Prod_Merc_Positions_Long_ALL": pm_long,
        "Prod_Merc_Positions_Short_ALL": pm_short,
        "Swap_Positions_Long_All": 100,
        "Swap__Positions_Short_All": 40,
        "M_Money_Positions_Long_ALL": 70,
        "M_Money_Positions_Short_ALL": 30,
        "source_file": "synthetic",
    }


rows = []
for i, date in enumerate(DATES):
    rows.append(report(MAIN, date, 2, 1_000 + i, 200 + i, 500 + i))
    rows.append(report(MINI, date, 2, 20 + i, 9_999, 9_999))
# Two selected markets of one commodity reported on the month's last date (property 3).
rows.append(report(LUMBER_1, DATES[3], 58, 1_500, 300, 700))
rows.append(report(LUMBER_2, DATES[3], 58, 2_000, 310, 720))
raw = pd.DataFrame(rows)

checks = []


def check(label, passed, detail=""):
    checks.append(passed)
    print(f"  {'PASS' if passed else 'FAIL'}  {label}{(' — ' + detail) if detail else ''}")


# 1 -------------------------------------------------------------------------------------
selected = cftc.select_markets(raw, strict=False)
check(
    "only allow-listed markets survive",
    set(selected["Market_and_Exchange_Names"]) == {MAIN, LUMBER_1, LUMBER_2},
    f"kept {sorted(set(selected['Market_and_Exchange_Names']))}",
)
sectors = set(cftc.load_sectors())
missing = sorted(set(cftc.MARKETS) - sectors)
check("every commodity in MARKETS has a sector in const.yaml", not missing, str(missing))
check("MARKETS covers 32 commodities", len(cftc.MARKETS) == 32, f"{len(cftc.MARKETS)}")
claimed = [m for markets in cftc.MARKETS.values() for m in markets]
check("no market is claimed by two commodities", len(claimed) == len(set(claimed)))

# 2 -------------------------------------------------------------------------------------
monthly = cftc.monthly_positions(cftc.weekly_positions(selected))
corn_may = monthly[(monthly["commodity"] == "Corn") & (monthly["date"] == "2011-05-31")].iloc[0]
check(
    "monthly observation is the month's last report",
    corn_may["report_date"] == DATES[3] and corn_may["Open_Interest_All"] == 1_003,
    f"report {corn_may['report_date']:%Y-%m-%d}, OI {corn_may['Open_Interest_All']}",
)
check(
    "net equals gross long minus gross short",
    corn_may["ProdMerc_Net"] == 203 - 503
    and np.isclose(corn_may["ProdMerc_Net_OI"], (203 - 503) / 1_003),
)
check(
    "a market outside MARKETS never reaches the panel",
    not (monthly["ProdMerc_Long"] == 9_999).any(),
)
check(
    "month end is the stamped date and the report date is kept",
    corn_may["date"] == pd.Timestamp("2011-05-31"),
)

# 3 -------------------------------------------------------------------------------------
lumber = monthly[(monthly["commodity"] == "Lumber")].iloc[0]
check(
    "larger open interest wins when two markets share the date",
    lumber["cftc_market"] == LUMBER_2 and lumber["Open_Interest_All"] == 2_000,
    f"{lumber['cftc_market']}",
)

# 4 -------------------------------------------------------------------------------------
rng = np.random.default_rng(20260920)
identical = True
for _ in range(20):
    shuffled = raw.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)
    other = cftc.monthly_positions(cftc.weekly_positions(cftc.select_markets(shuffled, strict=False)))
    identical &= monthly.equals(other)
check("the monthly panel is invariant to row order", identical)

print()
print("CFTC selection behaves as specified." if all(checks) else "MISMATCH")
raise SystemExit(0 if all(checks) else 1)
