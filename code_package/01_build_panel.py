"""Build ``Data/commodity_panel.h5``, the panel that every later script reads.

Settlement prices come from the raw price files (``lib.raw_inputs.load_futures_prices``),
except for the commodities in ``PRICE_FALLBACK``, whose prices come from the HDF store.
Returns come from the HDF store (``lib.raw_inputs.load_hdf_raw``).

Run from anywhere::

    python code_package/01_build_panel.py

Contents of the output file
---------------------------
``/meta/commodities``
    One row per commodity: ticker, sector, the source of its price series and a note.
``/prices/fut_{1,2,3}_{daily,monthly}``
    Settlement prices of the first, second and third nearby contracts; the monthly series
    holds the last price of each calendar month.
``/returns/{daily,weekly,monthly}`` and ``/returns/{second,third}_monthly``
    Futures returns, and monthly returns of the second and third nearby contracts.

``02_build_characteristics.py`` and ``03_build_portfolios.py`` add the characteristics and
the portfolio returns to the same file.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.raw_inputs import (  # noqa: E402
    load_futures_prices,
    load_hdf_raw,
    project_root,
)

OUTPUT_NAME = "commodity_panel.h5"

#: Commodities whose prices are read from the HDF store rather than the raw price files.
PRICE_FALLBACK = ("Butter",)

#: Commodity -> (ticker, earlier ticker): prices of the first ticker, completed with those of
#: the second.
SPLICED = {"Unlead. Gasoline": ("XB", "HU")}


def _load_config() -> pd.DataFrame:
    """Commodity names, tickers and sectors from ``config/const.yaml``."""
    with open(Path(__file__).resolve().parent / "config" / "const.yaml") as handle:
        cfg = yaml.full_load(handle)
    meta = pd.DataFrame(
        {
            "commodity": cfg["names_lst"],
            "ticker": [t.strip() for t in cfg["bbg_ticker_lst"]],
            "sector": [s.strip() for s in cfg["sector_lst"]],
        }
    )
    return meta


def _price_panel(leg: str, meta: pd.DataFrame) -> pd.DataFrame:
    """Daily prices of one nearby leg, one column per commodity."""
    raw = load_futures_prices(leg)
    group = {"1st": "Fut_1st", "2nd": "Fut_2nd", "3rd": "Fut_3rd"}[leg]

    out = {}
    for _, row in meta.iterrows():
        name, ticker = row["commodity"], row["ticker"]

        if name in SPLICED:
            late, early = SPLICED[name]
            out[name] = raw[late].combine_first(raw[early])
            continue

        if name in PRICE_FALLBACK:
            continue  # filled from the HDF store below

        if ticker in raw.columns:
            out[name] = raw[ticker]

    panel = pd.DataFrame(out)

    # Commodities in PRICE_FALLBACK from the HDF store, reindexed onto the raw files' dates.
    for name in PRICE_FALLBACK:
        try:
            stored = load_hdf_raw(f"{group}_daily")
        except KeyError:
            stored = load_hdf_raw(f"{group}_monthly")
        if name in stored.columns:
            panel[name] = stored[name].reindex(panel.index)

    return panel[[c for c in meta["commodity"] if c in panel.columns]]


def _month_end(daily: pd.DataFrame) -> pd.DataFrame:
    """Last observed price in each calendar month."""
    return daily.resample("ME").last()


def main() -> None:
    root = project_root()
    out_path = root / "Data" / OUTPUT_NAME

    meta = _load_config()
    print(f"commodities in config: {len(meta)}")

    # ---- prices -----------------------------------------------------------------
    prices_daily = {leg: _price_panel(leg, meta) for leg in ("1st", "2nd", "3rd")}

    provenance = []
    for _, row in meta.iterrows():
        name = row["commodity"]
        if name in PRICE_FALLBACK:
            src, note = "Commodity_HDFStore.h5", ""
        elif name in SPLICED:
            late, early = SPLICED[name]
            src = f"Fut_*_N_NoAdj.csv ({early} spliced to {late})"
            note = "HU until RBOB (XB) starts 2005-10-03"
        else:
            src, note = "Fut_*_N_NoAdj.csv", ""
        provenance.append(
            {
                "commodity": name,
                "ticker": row["ticker"],
                "sector": row["sector"],
                "price_source": src,
                "note": note,
            }
        )
    meta_out = pd.DataFrame(provenance)

    # ---- returns ----------------------------------------------------------------
    returns = {
        "daily": load_hdf_raw("return_series_daily"),
        "weekly": load_hdf_raw("return_series_weekly"),
        "monthly": load_hdf_raw("return_series_monthly"),
        "second_monthly": load_hdf_raw("return_2nd_series_monthly"),
        "third_monthly": load_hdf_raw("return_3rd_series_monthly"),
    }

    # ---- write ------------------------------------------------------------------
    if out_path.exists():
        out_path.unlink()
    with pd.HDFStore(out_path, "w", complevel=5, complib="blosc") as store:
        store.put("/meta/commodities", meta_out, format="table")
        for leg, key in (("1st", "fut_1"), ("2nd", "fut_2"), ("3rd", "fut_3")):
            store.put(f"/prices/{key}_daily", prices_daily[leg], format="table")
            store.put(f"/prices/{key}_monthly", _month_end(prices_daily[leg]), format="table")
        for name, frame in returns.items():
            store.put(f"/returns/{name}", frame, format="table")

    # ---- report -----------------------------------------------------------------
    print(f"\nwrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    with pd.HDFStore(out_path, "r") as store:
        for key in sorted(store.keys()):
            obj = store.select(key)
            shape = getattr(obj, "shape", None)
            if isinstance(obj, pd.DataFrame) and isinstance(obj.index, pd.DatetimeIndex):
                span = f"{obj.index.min().date()} -> {obj.index.max().date()}"
            else:
                span = ""
            print(f"  {key:34s} {str(shape):12s} {span}")

    missing = [c for c in meta["commodity"] if c not in prices_daily["1st"].columns]
    if missing:
        print(f"\nWARNING commodities with no price series: {missing}")
    print(f"\nprice columns: {prices_daily['1st'].shape[1]} of {len(meta)} commodities")


if __name__ == "__main__":
    main()
