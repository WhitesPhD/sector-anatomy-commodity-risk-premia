"""CFTC Disaggregated Commitments of Traders positions for the paper's commodities.

Raw input
---------
``Data/COT/f_year_*.xls``, in Excel 97-2003 format (BIFF), so ``xlrd`` is required. Weekly
reports of futures-only positions, in numbers of contracts. Column names in
:data:`RAW_COLUMNS` are used exactly as they appear in the files. ``CFTC_Contract_Market_Code`` is optional: a file without it
gets a missing value.

Market selection
----------------
Markets are selected by an explicit allow-list of exact ``Market_and_Exchange_Names``
strings, one entry per commodity, given in :data:`MARKETS`. Names are matched exactly, not
as substrings.

Two rules make the selection independent of row order in the source files:

1. Rows are sorted on ``(commodity, report date, market name)``, never on date alone.
2. Where an allow-list still leaves two markets on the selected report date, the one with
   the larger open interest is taken, ties broken on market name.

Definitions
-----------
For trader category ``k`` in {producer/merchant/processor/user, swap dealer, managed
money}, commodity ``i`` and report date ``t``, the file gives gross long ``L`` and gross
short ``S`` in contracts. Net position and its open-interest normalization are

    Net_{k,i,t}    = L_{k,i,t} - S_{k,i,t}
    NP_{k,i,t}     = Net_{k,i,t} / OI_{i,t}
    ShortOI_{k,i,t} = S_{k,i,t} / OI_{i,t}
    LongOI_{k,i,t}  = L_{k,i,t} / OI_{i,t}

where ``OI`` is ``Open_Interest_All``. Monthly observations are the last report date of
each calendar month, stamped at the month end. ``d_*`` columns are first differences of
the normalized net positions between consecutive monthly observations of each commodity,
so they are missing in a commodity's first month.

Sectors come from ``config/const.yaml`` through :func:`lib.decomposition.load_sectors`,
which is the sector map used for the characteristic decomposition.
"""

from __future__ import annotations

import glob
from pathlib import Path
from typing import Dict, Sequence, Tuple

import pandas as pd

from .decomposition import load_sectors
from .raw_inputs import raw_data_dir

__all__ = [
    "COT_SUBDIR",
    "RAW_COLUMNS",
    "POSITION_FIELDS",
    "MARKETS",
    "load_dcot",
    "select_markets",
    "weekly_positions",
    "monthly_positions",
]

COT_SUBDIR = "COT"
FILE_GLOB = "f_year_*.xls"

#: Columns read from the raw files. ``CFTC_Contract_Market_Code`` may be absent from a file;
#: it is carried through to the output and not used for selection.
RAW_COLUMNS: Tuple[str, ...] = (
    "Market_and_Exchange_Names",
    "Report_Date_as_MM_DD_YYYY",
    "CFTC_Contract_Market_Code",
    "CFTC_Commodity_Code",
    "Open_Interest_All",
    "Prod_Merc_Positions_Long_ALL",
    "Prod_Merc_Positions_Short_ALL",
    "Swap_Positions_Long_All",
    "Swap__Positions_Short_All",
    "M_Money_Positions_Long_ALL",
    "M_Money_Positions_Short_ALL",
)

#: Trader category -> (output prefix, gross long field, gross short field).
POSITION_FIELDS: Dict[str, Tuple[str, str, str]] = {
    "producer/merchant/processor/user": (
        "ProdMerc",
        "Prod_Merc_Positions_Long_ALL",
        "Prod_Merc_Positions_Short_ALL",
    ),
    "swap dealer": ("Swap", "Swap_Positions_Long_All", "Swap__Positions_Short_All"),
    "managed money": ("MMoney", "M_Money_Positions_Long_ALL", "M_Money_Positions_Short_ALL"),
}

#: Commodity -> the exact market names that make up its series.
MARKETS: Dict[str, Sequence[str]] = {
    # ---- Energy ---------------------------------------------------------------------
    "WTI Crude Oil": (
        "CRUDE OIL, LIGHT SWEET - NEW YORK MERCANTILE EXCHANGE",
        "WTI-PHYSICAL - NEW YORK MERCANTILE EXCHANGE",
    ),
    "Brent Crude Oil": (
        "BRENT CRUDE OIL LAST DAY - NEW YORK MERCANTILE EXCHANGE",
        "BRENT LAST DAY - NEW YORK MERCANTILE EXCHANGE",
    ),
    "Natural Gas": (
        "NATURAL GAS - NEW YORK MERCANTILE EXCHANGE",
        "NAT GAS NYME - NEW YORK MERCANTILE EXCHANGE",
    ),
    "Heating Oil": (
        "NO. 2 HEATING OIL, N.Y. HARBOR - NEW YORK MERCANTILE EXCHANGE",
        "#2 HEATING OIL, NY HARBOR-ULSD - NEW YORK MERCANTILE EXCHANGE",
        "#2 HEATING OIL- NY HARBOR-ULSD - NEW YORK MERCANTILE EXCHANGE",
        "NY HARBOR USLD - NEW YORK MERCANTILE EXCHANGE",
        "NY HARBOR ULSD - NEW YORK MERCANTILE EXCHANGE",
    ),
    "Unlead. Gasoline": (
        "GASOLINE BLENDSTOCK (RBOB) - NEW YORK MERCANTILE EXCHANGE",
        "GASOLINE BLENDSTOCK (RBOB)  - NEW YORK MERCANTILE EXCHANGE",
        "GASOLINE RBOB - NEW YORK MERCANTILE EXCHANGE",
    ),
    "Ethanol": (
        "CHICAGO ETHANOL SWAP - NEW YORK MERCANTILE EXCHANGE",
        "CHICAGO ETHANOL - NEW YORK MERCANTILE EXCHANGE",
        "ETHANOL - NEW YORK MERCANTILE EXCHANGE",
    ),
    # ---- Grains & Oilseeds ----------------------------------------------------------
    "Corn": ("CORN - CHICAGO BOARD OF TRADE",),
    "Oats": ("OATS - CHICAGO BOARD OF TRADE",),
    "Rough Rice": ("ROUGH RICE - CHICAGO BOARD OF TRADE",),
    "Soybeans": ("SOYBEANS - CHICAGO BOARD OF TRADE",),
    "Soybean Meal": ("SOYBEAN MEAL - CHICAGO BOARD OF TRADE",),
    "Soybean Oil": ("SOYBEAN OIL - CHICAGO BOARD OF TRADE",),
    "Wheat (SRW)": (
        "WHEAT - CHICAGO BOARD OF TRADE",
        "WHEAT-SRW - CHICAGO BOARD OF TRADE",
    ),
    "Wheat (HRW)": (
        "WHEAT - KANSAS CITY BOARD OF TRADE",
        "WHEAT-HRW - CHICAGO BOARD OF TRADE",
    ),
    "Butter": ("BUTTER (CASH SETTLED) - CHICAGO MERCANTILE EXCHANGE",),
    "Cheese": ("CHEESE (CASH-SETTLED) - CHICAGO MERCANTILE EXCHANGE",),
    # ---- Livestock ------------------------------------------------------------------
    "Feeder Cattle": ("FEEDER CATTLE - CHICAGO MERCANTILE EXCHANGE",),
    "Lean Hogs": ("LEAN HOGS - CHICAGO MERCANTILE EXCHANGE",),
    "Live Cattle": ("LIVE CATTLE - CHICAGO MERCANTILE EXCHANGE",),
    # ---- Metals ---------------------------------------------------------------------
    "Aluminium": (
        "ALUMINUM MW US TR PLATTS SWAP - COMMODITY EXCHANGE INC.",
        "ALUMINUM MW US TR PLATTS - COMMODITY EXCHANGE INC.",
        "ALUMINUM MWP - COMMODITY EXCHANGE INC.",
    ),
    "Copper": (
        "COPPER-GRADE #1 - COMMODITY EXCHANGE INC.",
        "COPPER- #1 - COMMODITY EXCHANGE INC.",
    ),
    "Gold": ("GOLD - COMMODITY EXCHANGE INC.",),
    "Palladium": ("PALLADIUM - NEW YORK MERCANTILE EXCHANGE",),
    "Platinum": ("PLATINUM - NEW YORK MERCANTILE EXCHANGE",),
    "Silver": ("SILVER - COMMODITY EXCHANGE INC.",),
    # ---- Softs ----------------------------------------------------------------------
    "Cocoa": (
        "COCOA - NEW YORK BOARD OF TRADE",
        "COCOA - ICE FUTURES U.S.",
    ),
    "Coffee": (
        "COFFEE C - NEW YORK BOARD OF TRADE",
        "COFFEE C - ICE FUTURES U.S.",
    ),
    "Cotton": (
        "COTTON NO. 2 - NEW YORK BOARD OF TRADE",
        "COTTON NO. 2 - ICE FUTURES U.S.",
    ),
    "Orange Juice": ("FRZN CONCENTRATED ORANGE JUICE - ICE FUTURES U.S.",),
    "Sugar": (
        "SUGAR NO. 11 - NEW YORK BOARD OF TRADE",
        "SUGAR NO. 11 - ICE FUTURES U.S.",
    ),
    "Lumber": (
        "RANDOM LENGTH LUMBER - CHICAGO MERCANTILE EXCHANGE",
        "LUMBER - CHICAGO MERCANTILE EXCHANGE",
    ),
    "Milk": ("MILK, Class III - CHICAGO MERCANTILE EXCHANGE",),
}

def _market_to_commodity() -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for commodity, markets in MARKETS.items():
        for market in markets:
            if market in lookup:
                raise ValueError(f"{market!r} claimed by {lookup[market]} and {commodity}")
            lookup[market] = commodity
    return lookup


def load_dcot(cot_dir: Path | None = None) -> pd.DataFrame:
    """Read every ``f_year_*.xls`` file into one frame of weekly reports.

    Returns one row per market and report date, with ``date`` parsed and
    ``Market_and_Exchange_Names`` stripped of surrounding whitespace. Nothing is filtered:
    the frame holds every market in the files.
    """
    directory = Path(cot_dir) if cot_dir is not None else raw_data_dir() / COT_SUBDIR
    paths = sorted(glob.glob(str(directory / FILE_GLOB)))
    if not paths:
        raise FileNotFoundError(f"no {FILE_GLOB} files in {directory}")

    frames = []
    for path in paths:
        frame = pd.read_excel(path)
        present = [c for c in RAW_COLUMNS if c in frame.columns]
        missing = [
            c
            for c in RAW_COLUMNS
            if c not in frame.columns and c != "CFTC_Contract_Market_Code"
        ]
        if missing:
            raise KeyError(f"{Path(path).name} is missing {missing}")
        frame = frame[present].copy()
        if "CFTC_Contract_Market_Code" not in frame.columns:
            frame["CFTC_Contract_Market_Code"] = pd.NA
        frame["source_file"] = Path(path).name
        frames.append(frame)

    raw = pd.concat(frames, ignore_index=True)
    raw["date"] = pd.to_datetime(raw["Report_Date_as_MM_DD_YYYY"])
    raw["Market_and_Exchange_Names"] = raw["Market_and_Exchange_Names"].astype(str).str.strip()
    raw["CFTC_Contract_Market_Code"] = raw["CFTC_Contract_Market_Code"].astype("string")
    raw["CFTC_Commodity_Code"] = raw["CFTC_Commodity_Code"].astype(int)

    clashes = raw.duplicated(subset=["Market_and_Exchange_Names", "date"]).sum()
    if clashes:
        raise ValueError(f"{clashes} market-date pairs appear more than once in the raw files")
    return raw


def select_markets(raw: pd.DataFrame, strict: bool = True) -> pd.DataFrame:
    """Restrict the weekly reports to the markets in :data:`MARKETS` and label them.

    Adds ``commodity``, the key of :data:`MARKETS`, and ``sector`` from
    ``config/const.yaml``. With ``strict`` set, raises if any allow-list entry matches no
    row; pass ``strict=False`` for a frame that is not the full set of files.
    """
    lookup = _market_to_commodity()
    selected = raw[raw["Market_and_Exchange_Names"].isin(lookup)].copy()

    unmatched = sorted(set(lookup) - set(selected["Market_and_Exchange_Names"]))
    if unmatched and strict:
        raise ValueError(
            "no rows for these markets: "
            + "; ".join(unmatched)
        )

    selected["commodity"] = selected["Market_and_Exchange_Names"].map(lookup)
    sectors = load_sectors()
    unknown = sorted(set(selected["commodity"]) - set(sectors))
    if unknown:
        raise KeyError(f"no sector in const.yaml for {unknown}")
    selected["sector"] = selected["commodity"].map(sectors)
    return selected


def weekly_positions(selected: pd.DataFrame) -> pd.DataFrame:
    """Net and gross positions by trader category, in contracts and normalized by OI."""
    out = selected.copy()
    oi = out["Open_Interest_All"].where(out["Open_Interest_All"] > 0)
    for prefix, long_col, short_col in POSITION_FIELDS.values():
        out[f"{prefix}_Long"] = out[long_col]
        out[f"{prefix}_Short"] = out[short_col]
        out[f"{prefix}_Net"] = out[long_col] - out[short_col]
        out[f"{prefix}_Net_OI"] = out[f"{prefix}_Net"] / oi
        out[f"{prefix}_Long_OI"] = out[f"{prefix}_Long"] / oi
        out[f"{prefix}_Short_OI"] = out[f"{prefix}_Short"] / oi
    return out


def monthly_positions(weekly: pd.DataFrame) -> pd.DataFrame:
    """Collapse weekly reports to one observation per commodity-month.

    The observation is the last report date of the calendar month. Sorting is on
    ``(commodity, date, market name)`` and, where two markets share the selected date, the
    larger open interest wins with ties broken on market name, so the result does not
    depend on row order in the source files. One whole row is kept, rather than the last
    non-missing value of each column taken separately, so that the open interest, the
    positions and the market label always come from the same report.
    """
    frame = weekly.copy()
    frame["year_month"] = frame["date"].dt.to_period("M")
    frame = frame.sort_values(
        ["commodity", "year_month", "date", "Open_Interest_All", "Market_and_Exchange_Names"],
        ascending=[True, True, True, True, False],
        kind="mergesort",
    )
    monthly = frame.drop_duplicates(
        subset=["commodity", "year_month"], keep="last"
    ).reset_index(drop=True)

    monthly = monthly.rename(columns={"date": "report_date"})
    monthly["date"] = monthly["year_month"].dt.to_timestamp("M")

    columns = [
        "date",
        "commodity",
        "sector",
        "report_date",
        "Market_and_Exchange_Names",
        "CFTC_Commodity_Code",
        "CFTC_Contract_Market_Code",
        "Open_Interest_All",
    ]
    for prefix, _, _ in POSITION_FIELDS.values():
        columns += [
            f"{prefix}_Long",
            f"{prefix}_Short",
            f"{prefix}_Net",
            f"{prefix}_Long_OI",
            f"{prefix}_Short_OI",
            f"{prefix}_Net_OI",
        ]

    monthly = monthly[columns].rename(columns={"Market_and_Exchange_Names": "cftc_market"})
    return monthly.sort_values(["date", "commodity"], kind="mergesort").reset_index(drop=True)
