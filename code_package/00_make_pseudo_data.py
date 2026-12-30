"""Write a pseudo dataset in place of the licensed raw inputs.

The futures prices, returns, volume, open interest and trader-position ratios used in the
paper come from Bloomberg and cannot be redistributed. This script simulates files with the
same names, formats, column names and date ranges, so that every program of the package runs
from the build stage onward. The simulated numbers are random draws: tables and figures
produced from them do not reproduce the paper.

Files written to ``Data/`` (or to ``SECTOR_COMMODITY_DATA`` when set)
--------------------------------------------------------------------
``Fut_{1st,2nd,3rd}_N_NoAdj.csv``
    Daily settlement prices, one column per Bloomberg ticker; ``;`` separator, decimal
    comma, dates as ``DD.MM.YYYY``, missing values as ``#N/A N/A``.
``Commodity_HDFStore.h5``
    The datasets of ``/Raw_data`` read by the build stage: returns of the first, second and
    third nearby contracts, prices, volume, open interest, trader-position ratios and the
    macroeconomic series.

The CFTC reports (``Data/COT/``) and the recession indicator (``Data/USRECD.csv``) are
public and are distributed as they are.

Run from anywhere::

    python code_package/00_make_pseudo_data.py

The script stops if one of its output files already exists, so that it cannot replace the
licensed files; pass ``--force`` to overwrite.

Simulation design
-----------------
Daily returns follow a factor model with one market factor, one factor per sector and a
fat-tailed idiosyncratic term. The first nearby price is the cumulated return. The log
spreads between the second and first and between the third and second nearby prices are
persistent autoregressive series with a seasonal term. Volume and open interest are
persistent log-normal series; volume is zero on a share of days for some commodities.
Twenty commodities start in July 1959, the others enter over time, and three stop trading
before June 2024. Open interest and
trader positions start in January 1986 and are missing for the four commodities that have
no CFTC report.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.raw_inputs import TICKER_TO_COMMODITY, raw_data_dir  # noqa: E402

SEED = 20261230
FIRST_DAY = "1959-07-08"
LAST_DAY = "2024-06-28"
POSITIONS_START = "1986-01-20"

#: Unleaded gasoline has two tickers: HU ends and XB starts around these dates.
HU_LAST_DAY = "2006-12-29"
XB_FIRST_DAY = "2005-10-03"

#: Commodities whose prices the build stage reads from the HDF store, not the price files.
HDF_ONLY_PRICES = ("Butter",)

NA_MARKER = "#N/A N/A"

#: Commodities that stop trading before the last day, and their last trading days.
DELISTED = ("Propane", "Pork Bellies", "Barley")
DELISTING_DAYS = ("2009-08-31", "2011-07-15", "2016-03-31")


def _config() -> dict:
    with open(Path(__file__).resolve().parent / "config" / "const.yaml") as handle:
        return yaml.full_load(handle)


def _ar1(rng, n_rows: int, n_cols: int, phi: float, stationary_sd: float) -> np.ndarray:
    """Columns of independent AR(1) paths with the given stationary standard deviation."""
    shocks = rng.standard_normal((n_rows, n_cols)) * stationary_sd * np.sqrt(1 - phi**2)
    out = np.empty_like(shocks)
    out[0] = rng.standard_normal(n_cols) * stationary_sd
    for t in range(1, n_rows):
        out[t] = phi * out[t - 1] + shocks[t]
    return out


def _start_dates(rng, names: list, sectors: list) -> pd.Series:
    """First trading day of each commodity: four per sector from the first day, others later."""
    start = {}
    seen = {}
    later = []
    for name, sector in zip(names, sectors):
        seen[sector] = seen.get(sector, 0) + 1
        if seen[sector] <= 4:
            start[name] = pd.Timestamp(FIRST_DAY)
        else:
            later.append(name)
    years = np.linspace(1962, 2008, len(later)).astype(int)
    for name, year in zip(later, years):
        start[name] = pd.Timestamp(year=int(year), month=int(rng.integers(1, 13)), day=1)
    return pd.Series(start)[names]


def _end_dates(names: list) -> pd.Series:
    """Last trading day of each commodity: three contracts are delisted before the end."""
    end = pd.Series(pd.Timestamp(LAST_DAY), index=names)
    for name, day in zip(DELISTED, DELISTING_DAYS):
        end[name] = pd.Timestamp(day)
    return end


def simulate(seed: int = SEED) -> dict:
    """Simulate every raw series; returns a dict of frames keyed by dataset name."""
    rng = np.random.default_rng(seed)
    cfg = _config()
    names = list(cfg["names_lst"])
    sectors = [s.strip() for s in cfg["sector_lst"]]
    with_positions = [n for n in cfg["names_lst_hp"] if n in names]

    days = pd.bdate_range(FIRST_DAY, LAST_DAY)
    T, N = len(days), len(names)
    start = _start_dates(rng, names, sectors)
    end = _end_dates(names)
    live = pd.DataFrame(
        {n: (days >= start[n]) & (days <= end[n]) for n in names}, index=days, columns=names
    )

    # ---- returns of the first nearby contract ------------------------------------
    market = rng.standard_normal(T) * 0.006
    sector_names = sorted(set(sectors))
    sector_factor = {s: rng.standard_normal(T) * 0.008 for s in sector_names}
    beta = rng.uniform(0.5, 1.5, N)
    sector_beta = rng.uniform(0.6, 1.4, N)
    idio_sd = rng.uniform(0.008, 0.018, N)
    idio = rng.standard_t(5, size=(T, N)) / np.sqrt(5 / 3) * idio_sd
    mean = rng.normal(0.02, 0.04, N) / 252
    log_ret = (
        mean
        + np.outer(market, beta)
        + np.column_stack([sector_factor[s] for s in sectors]) * sector_beta
        + idio
    )
    log_ret = np.clip(log_ret, -0.25, 0.25)

    # ---- prices of the three nearby contracts -------------------------------------
    level = rng.uniform(1.0, 500.0, N)
    t_years = (days - days[0]).days.values / 365.25
    season = np.sin(2 * np.pi * t_years)[:, None] * rng.uniform(0.0, 0.03, N)
    spread_12 = rng.normal(0.0, 0.01, N) + _ar1(rng, T, N, 0.995, 0.03) + season
    spread_23 = rng.normal(0.0, 0.01, N) + _ar1(rng, T, N, 0.995, 0.02) + 0.5 * season
    log_f1 = np.log(level) + np.cumsum(log_ret, axis=0)
    log_f2 = log_f1 + spread_12
    log_f3 = log_f2 + spread_23

    def frame(values):
        return pd.DataFrame(values, index=days, columns=names).where(live)

    prices = {
        "1st": frame(np.exp(log_f1)),
        "2nd": frame(np.exp(log_f2)),
        "3rd": frame(np.exp(log_f3)),
    }
    returns_daily = {leg: p.pct_change(fill_method=None) for leg, p in prices.items()}

    def compound(daily, rule):
        gross = (1 + daily).resample(rule).prod(min_count=1)
        return gross - 1

    out = {
        "Fut_1st_daily": prices["1st"],
        "Fut_2nd_daily": prices["2nd"],
        "Fut_3rd_daily": prices["3rd"],
        "return_series_daily": returns_daily["1st"],
        "return_series_weekly": compound(returns_daily["1st"], "W"),
        "return_series_monthly": compound(returns_daily["1st"], "ME"),
        "return_2nd_series_monthly": compound(returns_daily["2nd"], "ME"),
        "return_3rd_series_monthly": compound(returns_daily["3rd"], "ME"),
    }

    # ---- volume ----------------------------------------------------------------------
    log_volume = rng.uniform(5.0, 10.0, N) + _ar1(rng, T, N, 0.98, 0.5)
    volume = np.round(np.exp(log_volume + rng.standard_normal((T, N)) * 0.3))
    zero_share = np.where(rng.uniform(size=N) < 0.3, rng.uniform(0.02, 0.15, N), 0.0)
    volume[rng.uniform(size=(T, N)) < zero_share] = 0.0
    out["Fut_1st_Vol_daily"] = frame(volume)

    # ---- open interest and trader positions, weekly and monthly ------------------------
    position_days = days[days >= POSITIONS_START]
    P, M = len(position_days), len(with_positions)
    covered = live.loc[position_days, with_positions]

    def position_frame(values):
        return pd.DataFrame(values, index=position_days, columns=with_positions).where(covered)

    open_interest = position_frame(
        np.round(np.exp(rng.uniform(8.0, 12.0, M) + _ar1(rng, P, M, 0.999, 0.6)))
    )
    hedging = position_frame(
        1 / (1 + np.exp(-(rng.normal(0.4, 0.4, M) + _ar1(rng, P, M, 0.995, 0.8))))
    )
    speculative = position_frame(
        1 / (1 + np.exp(-(rng.normal(0.2, 0.4, M) + _ar1(rng, P, M, 0.995, 0.8))))
    )
    net_long = position_frame(
        np.round(np.exp(rng.uniform(6.0, 10.0, M) + _ar1(rng, P, M, 0.995, 0.5)))
    )
    out["OI_weekly"] = open_interest.resample("W").last()
    out["OI_monthly"] = open_interest.resample("ME").last()
    out["HP_weekly"] = hedging.resample("W").last()
    out["SP_weekly"] = speculative.resample("W").last()
    out["NL_weekly"] = net_long.resample("W").last()

    # ---- macroeconomic series, monthly ---------------------------------------------------
    months = out["return_series_monthly"].index
    K = len(months)
    cpi_mom = np.round(0.3 + _ar1(rng, K, 1, 0.6, 0.3)[:, 0], 1)
    other = pd.DataFrame(index=months)
    other["CPI_MoM"] = cpi_mom
    other["CPI_YoY"] = pd.Series(cpi_mom, index=months).rolling(12).sum().round(1)
    dollar = 100 * np.exp(np.cumsum(rng.standard_normal(K) * 0.02))
    other["USD_DXY"] = pd.Series(dollar, index=months).where(months >= "1971-01-31")
    other["USD_TWI_DB"] = pd.Series(
        dollar * np.exp(rng.standard_normal(K) * 0.01), index=months
    ).where(months >= "1971-01-31")
    other["US_1_Mth_TBill"] = np.round(np.abs(4 + _ar1(rng, K, 1, 0.98, 2.5)[:, 0]), 2)
    other["VIX_Index"] = pd.Series(
        np.round(np.exp(np.log(19) + _ar1(rng, K, 1, 0.85, 0.35)[:, 0]), 2), index=months
    ).where(months >= "1990-01-31")
    out["Other_monthly"] = other

    out["_prices_by_leg"] = prices
    return out


def _price_file(prices: pd.DataFrame, rng) -> pd.DataFrame:
    """One price file: ticker columns, the two unleaded-gasoline tickers, a few missing days."""
    columns = {}
    for ticker, name in TICKER_TO_COMMODITY.items():
        if name in HDF_ONLY_PRICES:
            continue
        series = prices[name]
        if ticker == "HU":
            series = series.where(series.index <= HU_LAST_DAY)
        elif ticker == "XB":
            series = series.where(series.index >= XB_FIRST_DAY)
        columns[ticker] = series
    out = pd.DataFrame(columns)
    return out.mask(rng.uniform(size=out.shape) < 0.005)


def write(data: dict, directory: Path, force: bool = False, seed: int = SEED) -> list:
    """Write the price files and the HDF store; returns the paths written."""
    rng = np.random.default_rng(seed + 1)
    targets = [directory / f"Fut_{leg}_N_NoAdj.csv" for leg in ("1st", "2nd", "3rd")]
    store_path = directory / "Commodity_HDFStore.h5"
    existing = [p for p in targets + [store_path] if p.exists()]
    if existing and not force:
        raise FileExistsError(
            "not overwriting " + ", ".join(p.name for p in existing) + "; pass --force"
        )

    gaps = None
    for leg, path in zip(("1st", "2nd", "3rd"), targets):
        table = _price_file(data["_prices_by_leg"][leg], rng)
        if gaps is None:
            gaps = table.isna()
        table.index = table.index.strftime("%d.%m.%Y")
        table.round(4).to_csv(path, sep=";", decimal=",", na_rep=NA_MARKER, index_label="")

    if store_path.exists():
        store_path.unlink()
    with pd.HDFStore(store_path, "w", complevel=9, complib="zlib") as store:
        for name, table in data.items():
            if name.startswith("_"):
                continue
            store.put(f"/Raw_data/{name}", table.astype("float64"), format="table")
    return targets + [store_path]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="overwrite existing files")
    args = parser.parse_args()

    directory = raw_data_dir()
    for path in write(simulate(), directory, force=args.force):
        print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
