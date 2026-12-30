"""Contract-details and descriptive-statistics tables of the commodity futures.

Writes, from ``Data/commodity_panel.h5`` alone,

``Table_commodity_futures`` (``tab:commodity futures``)
    One row per commodity: sector, exchange, Bloomberg ticker, month of the first recorded
    price, delivery months and CFTC code.

``Table_commodity_statistics`` (``tab:commodity futures desc``)
    One row per commodity: descriptive statistics of monthly excess returns over the main
    sample.

Rows are grouped by sector using the sector column of ``/meta/commodities``, which the build
stage takes from ``config/const.yaml``. Sectors appear in the order in which they first occur
in that list and commodities keep their list order within a sector, so both tables, the
panel and the configuration share one ordering.

Sources of each column
----------------------
Sector and ticker
    ``/meta/commodities``. A commodity with more than one ticker in
    ``lib.raw_inputs.TICKER_TO_COMMODITY`` lists all of them, separated by a slash.
Start date
    The month of the first recorded settlement price. A return on day ``d`` implies a price
    on the trading day before ``d``, so the start is the earlier of the first date in
    ``/prices/fut_1_daily`` and the trading day preceding the first observation in
    ``/returns/daily``.
Delivery months
    ``lib.curve.DELIVERY_MONTHS``, the cycle the build stage uses for the maturity gaps of
    the curve characteristics. "1:12" denotes all twelve months.
Exchange and CFTC code
    :data:`CONTRACTS` below. Neither is held in the panel or the configuration. The CFTC
    code is the contract market code of the Commitments of Traders report.

Descriptive statistics
----------------------
For commodity ``i`` with monthly excess returns ``r_{i,t}``, ``t = 1..T_i``, the months of
the main sample in which the return is observed (``/meta/sample``, row ``main``):

* number of observations ``T_i``;
* annualized geometric mean, ``100 [prod_t (1 + r_{i,t})^(12/T_i) - 1]``;
* annualized volatility, ``100 sqrt(12) s_i``, with ``s_i`` the standard deviation of the
  monthly returns computed with divisor ``T_i``;
* annualized skewness, the bias-adjusted sample skewness of monthly returns divided by
  ``sqrt(12)``;
* annualized kurtosis, ``3 + k_i / 12``, with ``k_i`` the bias-adjusted sample excess
  kurtosis of monthly returns.

The last two are the skewness and kurtosis of a sum of twelve independent and identically
distributed monthly returns: skewness scales with ``1/sqrt(n)`` and excess kurtosis with
``1/n``. They therefore assume away serial dependence, which the final column measures.

* first-order autocorrelation, the correlation of ``r_{i,t}`` with ``r_{i,t-1}`` over the
  months in which both are observed. A missing month breaks the pair rather than joining
  the months on either side of it.

Returns enter as stored. No statistic here is stochastic, so no seed is needed.

Term structure and open interest
--------------------------------
The run also prints, over the months of the main sample in which the commodity has a return:

* the share of months in contango, in which the month-end price of the second contract
  (``/prices/fut_2_monthly``) exceeds that of the first (``/prices/fut_1_monthly``), among
  the months in which both prices are observed;
* mean month-end open interest, in contracts (``/liquidity/open_interest_monthly``).

Run from anywhere::

    python code_package/18_commodity_tables.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import tables as tb  # noqa: E402
from lib.curve import DELIVERY_MONTHS  # noqa: E402
from lib.raw_inputs import TICKER_TO_COMMODITY, project_root  # noqa: E402

PANEL = "commodity_panel.h5"
MONTHS = 12

#: Exchange and CFTC Commitments of Traders code of each contract. A contract with more
#: than one code lists them separated by a comma.
CONTRACTS: Dict[str, Tuple[str, str]] = {
    # Energy
    "Brent Crude Oil": ("ICE", "06765T"),
    "Gasoline": ("ICE", "ICE Website"),
    "WTI Crude Oil": ("NYMEX", "067651"),
    "Heating Oil": ("NYMEX", "022651"),
    "Natural Gas": ("NYMEX", "023651"),
    "Propane": ("NYMEX", "066651, 06665O"),
    "Unlead. Gasoline": ("NYMEX", "111652, 111659"),
    "Ethanol": ("CME", "025651"),
    # Grains & Oilseeds
    "Canola": ("ICE", "135731"),
    "Palm Oil": ("CME", "037021"),
    "Oats": ("CBOT", "004601, 004603"),
    "Rough Rice": ("CBOT", "039781, 039601"),
    "Corn": ("CBOT", "002601, 002602"),
    "Soybean Meal": ("CBOT", "026603"),
    "Soybean Oil": ("CBOT", "007601"),
    "Soybeans": ("CBOT", "005601, 005602"),
    "Wheat (SRW)": ("CBOT", "001601, 001602"),
    "Wheat (HRW)": ("CBOT", "001611, 001612"),
    "Barley": ("NDX", "NA"),
    "Cottonseed": ("NDX", "NA"),
    # Livestock
    "Butter": ("CME", "050642"),
    "Cheese": ("CME", "063731, 063642"),
    "Feeder Cattle": ("CME", "061641"),
    "Lean Hogs": ("CME", "054641, 054642"),
    "Live Cattle": ("CME", "057642"),
    "Pork Bellies": ("CME", "056641"),
    "Milk": ("CME", "052641"),
    # Metals
    "Aluminium": ("LME", "191693"),
    "Cobalt": ("CME", "188691"),
    "Copper": ("COMEX", "085691, 085692"),
    "Gold": ("COMEX", "088691"),
    "Palladium": ("NYMEX", "075651"),
    "Platinum": ("NYMEX", "076651"),
    "Silver": ("COMEX", "084691"),
    "Iron Ore": ("SGX", "195651"),
    "Lead": ("LME", "LME Website"),
    "Nickel": ("LME", "LME Website"),
    "Tin": ("LME", "LME Website"),
    "Zinc": ("LME", "LME Website"),
    # Softs
    "Cocoa": ("ICE", "073732"),
    "Coffee": ("ICE", "083731"),
    "Cotton": ("ICE", "033661"),
    "Orange Juice": ("ICE", "040701"),
    "Sugar": ("ICE", "080732"),
    "Lumber": ("CME", "058641, 058643"),
    "Rubber": ("TOCOM", "NA"),
}

#: Full names of the exchanges, in the order the caption lists them. Only those that
#: appear in the table are named.
EXCHANGES: Tuple[Tuple[str, str], ...] = (
    ("CBOT", "Chicago Board of Trade"),
    ("CME", "Chicago Mercantile Exchange"),
    ("COMEX", "New York Commodities Exchange"),
    ("ICE", "Intercontinental Exchange"),
    ("LME", "London Metal Exchange"),
    ("NYMEX", "New York Mercantile Exchange"),
    ("SGX", "Singapore Exchange"),
    ("NDX", "National Commodity \\& Derivatives Exchange"),
    ("TOCOM", "Tokyo Commodity Exchange"),
)

#: Width of each table relative to the text block. ``Table_commodity_futures``, one row per contract with its
#: caption, is set narrower so that it fits on one page.
WIDTH = {"Table_commodity_futures": r".74\textwidth", "Table_commodity_statistics": r".9\textwidth"}


# ======================================================================================
# Panel access
# ======================================================================================
def load(store: pd.HDFStore) -> Dict[str, object]:
    """Commodity metadata, the main-sample window, and the return and price histories."""
    meta = store.select("/meta/commodities").set_index("commodity")
    meta["sector"] = meta["sector"].str.strip()
    sample = store.select("/meta/sample").set_index("sample").loc["main"]
    return {
        "meta": meta,
        "start": pd.Timestamp(sample["start"]),
        "end": pd.Timestamp(sample["end"]),
        "months": int(sample["months"]),
        "monthly": store.select("/returns/monthly"),
        "daily_returns": store.select("/returns/daily"),
        "daily_prices": store.select("/prices/fut_1_daily"),
        "first_monthly": store.select("/prices/fut_1_monthly"),
        "second_monthly": store.select("/prices/fut_2_monthly"),
        "open_interest": store.select("/liquidity/open_interest_monthly"),
    }


def sector_order(meta: pd.DataFrame) -> List[Tuple[str, List[str]]]:
    """Sectors in order of first appearance, each with its commodities in panel order."""
    groups: Dict[str, List[str]] = {}
    for name, sector in meta["sector"].items():
        groups.setdefault(sector, []).append(name)
    return list(groups.items())


# ======================================================================================
# Contract details (``Table_commodity_futures``)
# ======================================================================================
def tickers(name: str, fallback: str) -> str:
    """Tickers mapped to ``name`` in ``TICKER_TO_COMMODITY``, or ``fallback`` if none."""
    found = [t for t, n in TICKER_TO_COMMODITY.items() if n == name]
    return "/".join(found) if found else fallback


def first_price_month(name: str, prices: pd.DataFrame, returns: pd.DataFrame) -> pd.Timestamp:
    """Date of the first recorded price, from the price file or implied by the returns."""
    candidates = []
    first_price = prices[name].first_valid_index()
    if first_price is not None:
        candidates.append(first_price)
    first_return = returns[name].first_valid_index()
    if first_return is not None:
        position = returns.index.get_loc(first_return)
        candidates.append(returns.index[position - 1] if position > 0 else first_return)
    if not candidates:
        raise ValueError(f"no price or return recorded for {name!r}")
    return min(candidates)


def splice_date(note: str) -> pd.Timestamp | None:
    """Date following ``starts`` in a note of ``/meta/commodities``, or None."""
    match = re.search(r"starts (\d{4}-\d{2}-\d{2})", str(note))
    return pd.Timestamp(match.group(1)) if match else None


def delivery(name: str) -> str:
    cycle = tuple(DELIVERY_MONTHS[name])
    return "1:12" if cycle == tuple(range(1, 13)) else ", ".join(str(m) for m in cycle)


def listing(items: Sequence[str]) -> str:
    """``a, b and c``."""
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def escape(text: str) -> str:
    return text.replace("&", r"\&")


def prose(name: str) -> str:
    """A commodity name as written in running text rather than in a table cell."""
    return name.replace("Unlead.", "Unleaded")


def sector_cell(sector: str, rows: int) -> str:
    """The sector name spanning its block of rows, broken after an ampersand."""
    text = escape(sector)
    if "\\&" in text:
        head, tail = (part.strip() for part in text.split("\\&", 1))
        text = f"\\begin{{tabular}}[c]{{@{{}}c@{{}}}}{head} \\&\\\\ {tail}\\end{{tabular}}"
    return f"\\multirow{{{rows}}}{{*}}{{{text}}}"


def contract_details(data: Dict[str, object]) -> pd.DataFrame:
    meta = data["meta"]
    missing = sorted(set(meta.index) - set(CONTRACTS))
    if missing:
        raise KeyError(f"no exchange or CFTC code recorded for {missing}")
    rows = []
    for name in meta.index:
        exchange, cftc = CONTRACTS[name]
        start = first_price_month(name, data["daily_prices"], data["daily_returns"])
        rows.append({
            "commodity": name,
            "sector": meta.at[name, "sector"],
            "exchange": exchange,
            "ticker": tickers(name, meta.at[name, "ticker"]),
            "start": start,
            "delivery": delivery(name),
            "cftc": cftc,
            "last_return": data["monthly"][name].last_valid_index(),
        })
    return pd.DataFrame(rows).set_index("commodity")


def table_contracts(data: Dict[str, object], details: pd.DataFrame) -> tb.Table:
    groups = sector_order(data["meta"])
    used = set(details["exchange"])
    exchanges = [f"the {full} ({short})" for short, full in EXCHANGES if short in used]
    unknown = used - {short for short, _ in EXCHANGES}
    if unknown:
        raise KeyError(f"exchange without a full name: {sorted(unknown)}")
    exchange_text = listing(exchanges)

    end = data["end"]
    ended = details[details["last_return"] < end].sort_values("last_return")
    ended_text = listing([f"{prose(name)} ({row.last_return:%B %Y})"
                          for name, row in ended.iterrows()])
    sizes = listing([f"{escape(sector)} ({len(names)})" for sector, names in groups])
    splice_text = "".join(
        f"{prose(name)} is quoted under {' until '.join(row.ticker.split('/'))} "
        f"starts in {splice:%B %Y}. "
        for name, row in details.iterrows()
        if (splice := splice_date(data["meta"].at[name, "note"])) is not None)

    table = tb.Table(
        "clllcll",
        title="Commodity futures.",
        caption=(
            f"For each of the {len(details)} commodity futures used in the empirical "
            "analysis, we report the sector it belongs to, the exchange on which it is "
            "traded, the Bloomberg ticker symbol, the month of the first recorded "
            "settlement price, the delivery months and the code in the Commitments of "
            "Traders reports issued by the Commodity Futures Trading Commission (CFTC). "
            f"The five sectors and their sizes are {sizes}. "
            f"{splice_text}"
            f"Returns are available through {end:%B %Y} except for {ended_text}. "
            f"The contracts are traded on {exchange_text}. For Brent Crude Oil and "
            "Aluminium the CFTC report does not cover the priced contract, and the code is "
            "that of the related contract from which positions are taken: the NYMEX Brent "
            "Last Day contract and the COMEX aluminum Midwest premium contract."
        ),
        label="tab:commodity futures",
        placement="p",
        arraystretch=1,
    )
    table.header(["Sector", r"\multicolumn{1}{c}{Commodity}", r"\multicolumn{1}{c}{Exchange}",
                  r"\multicolumn{1}{c}{Bloomberg}", "Start", r"\multicolumn{1}{c}{Delivery}",
                  r"\multicolumn{1}{c}{CFTC Code}"])
    table.header(["", r"\multicolumn{1}{c}{future}", "", r"\multicolumn{1}{c}{Ticker}",
                  "Date", r"\multicolumn{1}{c}{Months}", ""])
    table.rule()
    table.rule()
    for block, (sector, names) in enumerate(groups):
        if block:
            table.rule()
        for i, name in enumerate(names):
            row = details.loc[name]
            table.raw_row([sector_cell(sector, len(names)) if i == 0 else "", name,
                           row["exchange"], row["ticker"], f"{row['start']:%Y:%m}",
                           row["delivery"], row["cftc"]])
    return table


# ======================================================================================
# Descriptive statistics (``Table_commodity_statistics``)
# ======================================================================================
def autocorrelation(series: pd.Series) -> float:
    """First-order autocorrelation over adjacent months in which both returns exist."""
    pairs = pd.concat([series, series.shift(1)], axis=1).dropna()
    if len(pairs) < 3:
        return np.nan
    return float(pairs.iloc[:, 0].corr(pairs.iloc[:, 1]))


def describe(returns: pd.Series) -> Dict[str, float]:
    """The six statistics of the module docstring for one commodity."""
    held = returns.dropna()
    n = len(held)
    return {
        "obs": n,
        "mean": 100 * ((1 + held).prod() ** (MONTHS / n) - 1),
        "volatility": 100 * np.sqrt(MONTHS) * held.std(ddof=0),
        "skewness": held.skew() / np.sqrt(MONTHS),
        "kurtosis": 3 + held.kurt() / MONTHS,
        "autocorrelation": autocorrelation(returns),
        # Not tabulated: the annualized Sharpe ratio, printed at run time.
        "sharpe": MONTHS * held.mean() / (np.sqrt(MONTHS) * held.std(ddof=1)),
    }


def descriptive_statistics(data: Dict[str, object]) -> pd.DataFrame:
    window = data["monthly"].loc[data["start"]:data["end"]]
    months = len(window)
    if months != data["months"]:
        raise ValueError(f"main sample holds {months} months, /meta/sample says "
                         f"{data['months']}")
    stats = pd.DataFrame({name: describe(window[name]) for name in data["meta"].index}).T
    stats["sector"] = data["meta"]["sector"]
    return stats


def table_statistics(data: Dict[str, object], stats: pd.DataFrame) -> tb.Table:
    groups = sector_order(data["meta"])
    start, end = data["start"], data["end"]
    table = tb.Table(
        "llrrrrrr",
        title="Commodity futures descriptive statistics.",
        caption=(
            "For each commodity future we report the number of monthly observations, the "
            "annualized geometric average return, the annualized standard deviation, the "
            "skewness, the kurtosis and the first-order autocorrelation of monthly excess "
            f"returns from {start:%B %Y} to {end:%B %Y}. Skewness and kurtosis are "
            "annualized as for a sum of twelve independent monthly returns: the monthly "
            "skewness is divided by $\\sqrt{12}$, and the kurtosis is three plus the "
            "monthly excess kurtosis divided by 12. The autocorrelation pairs consecutive "
            "months only."
        ),
        label="tab:commodity futures desc",
        placement="t!",
        arraystretch=0.9,
    )
    table.header(["Sector", r"\multicolumn{1}{c}{Commodity}", r"\# of obs.", r"Mean (\%)",
                  r"Volatility (\%)", "Skewness", "Kurtosis", "Autocorr."])
    table.header(["", "", "", "p.a.", "p.a.", "p.a.", "p.a.", r"$\rho$(1)"])
    table.rule()
    table.rule()
    for block, (sector, names) in enumerate(groups):
        if block:
            table.rule()
        for i, name in enumerate(names):
            row = stats.loc[name]
            table.raw_row([
                sector_cell(sector, len(names)) if i == 0 else "",
                name,
                tb.count(row["obs"]),
                *(tb.num(row[k], 3) for k in
                  ("mean", "volatility", "skewness", "kurtosis", "autocorrelation")),
            ])
    return table


# ======================================================================================
# Output
# ======================================================================================


def term_structure(data: Dict[str, object]) -> pd.DataFrame:
    """Share of main-sample months in contango and mean open interest, per commodity."""
    window = slice(data["start"], data["end"])
    live = data["monthly"].loc[window].notna()
    first = data["first_monthly"].loc[window].reindex_like(live).where(live)
    second = data["second_monthly"].loc[window].reindex_like(live).where(live)
    both = first.notna() & second.notna()
    contango = ((second > first) & both).sum() / both.sum().replace(0, np.nan)
    open_interest = data["open_interest"].loc[window].reindex_like(live).where(live)
    return pd.DataFrame({"contango": contango, "open_interest": open_interest.mean()})


def report(details: pd.DataFrame, stats: pd.DataFrame, data: Dict[str, object]) -> None:
    print(f"{len(details)} commodities, main sample {data['start']:%Y-%m} to "
          f"{data['end']:%Y-%m} ({data['months']} months)")
    for sector, names in sector_order(data["meta"]):
        print(f"  {sector:18s} {len(names):2d}  {', '.join(names)}")

    print("\nTable_1 — first recorded price and last monthly return")
    for name, row in details.iterrows():
        print(f"  {name:18s} {row['exchange']:6s} {row['ticker']:6s} "
              f"{row['start']:%Y:%m}  last return {row['last_return']:%Y:%m}")

    n = len(stats)
    print("\nCROSS-SECTIONAL SUMMARY")
    print(f"  annualized Sharpe ratio (arithmetic mean over volatility) below 0.25: "
          f"{int((stats['sharpe'] < 0.25).sum())} of {n}")
    print(f"  |rho(1)| below 0.1: {int((stats['autocorrelation'].abs() < 0.1).sum())} of {n}")
    print(f"  annualized kurtosis above 3: {int((stats['kurtosis'] > 3).sum())} of {n}")
    top = stats.sort_values("volatility", ascending=False).head(3)
    print("  highest volatility: " + ", ".join(
        f"{name} {row['volatility']:.2f}" for name, row in top.iterrows()))
    top = stats.sort_values("autocorrelation", ascending=False).head(5)
    print("  highest rho(1): " + ", ".join(
        f"{name} {row['autocorrelation']:.2f}" for name, row in top.iterrows()))

    curve = term_structure(data)
    share = curve["contango"].dropna()
    print("\nTERM STRUCTURE AND OPEN INTEREST, main sample")
    print(f"  in contango in more than half of their months: {int((share > 0.5).sum())} of "
          f"{len(share)}")
    print("  in contango in more than 80% of their months: " + ", ".join(
        f"{name} {value:.0%}" for name, value in
        share[share > 0.8].sort_values(ascending=False).items()))
    print("  in contango in fewer than 40% of their months: " + ", ".join(
        f"{name} {value:.0%}" for name, value in share[share < 0.4].sort_values().items()))
    depth = curve["open_interest"].dropna().sort_values(ascending=False)
    print("  highest mean open interest: " + ", ".join(
        f"{name} {value:,.0f}" for name, value in depth.head(3).items()))
    print("  lowest mean open interest: " + ", ".join(
        f"{name} {value:,.0f}" for name, value in depth.tail(3).iloc[::-1].items()))


def main() -> int:
    path = project_root() / "Data" / PANEL
    with pd.HDFStore(path, "r") as store:
        data = load(store)

    details = contract_details(data)
    stats = descriptive_statistics(data)
    report(details, stats, data)

    out = tb.tables_dir()
    script = Path(__file__).name
    for name, table in (("Table_commodity_futures", table_contracts(data, details)),
                        ("Table_commodity_statistics", table_statistics(data, stats))):
        target = out / f"{name}.tex"
        target.write_text(tb.resized(table.render(script), WIDTH[name]))
        print(f"\nwritten: {target.relative_to(project_root())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
