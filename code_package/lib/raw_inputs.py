"""Entry point for every raw input.

Each raw input is read by one function, and ``RAW_INPUTS`` records its file names and
format. Raw inputs are read from ``Data/`` or, when the ``SECTOR_COMMODITY_DATA`` environment
variable is set, from the directory it names.

Raw inputs
----------
``Fut_{1st,2nd,3rd}_N_NoAdj.csv``
    Daily settlement prices of the first, second and third nearby contracts, one column per
    Bloomberg ticker (:func:`load_futures_prices`).
``Commodity_HDFStore.h5``
    HDF store whose ``/Raw_data`` group holds the datasets read by :func:`load_hdf_raw`.
``COT/f_year_*.xls``
    CFTC Disaggregated Commitments of Traders reports, weekly (``lib.cftc.load_dcot``).
``USRECD.csv``
    FRED's daily US recession indicator (:func:`load_recession_indicator`).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

import pandas as pd

__all__ = [
    "project_root",
    "raw_data_dir",
    "RAW_INPUTS",
    "TICKER_TO_COMMODITY",
    "NEARBY_LEGS",
    "load_futures_prices",
    "load_hdf_raw",
    "load_recession_indicator",
]

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------

_ENV_VAR = "SECTOR_COMMODITY_DATA"


def project_root() -> Path:
    """The first directory above this file that holds both ``Data/`` and ``code_package/``."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "Data").is_dir() and (parent / "code_package").is_dir():
            return parent
    raise RuntimeError(
        f"could not locate the project root above {here}; expected a directory "
        "containing Data/ alongside code_package/"
    )


def raw_data_dir() -> Path:
    """Directory of the raw inputs: ``SECTOR_COMMODITY_DATA`` if set, else ``Data/``."""
    override = os.environ.get(_ENV_VAR)
    if override:
        path = Path(override).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(f"{_ENV_VAR}={override!r} is not a directory")
        return path
    return project_root() / "Data"


# --------------------------------------------------------------------------------------
# Raw input registry
# --------------------------------------------------------------------------------------

#: File names and format of every raw input.
RAW_INPUTS: Dict[str, dict] = {
    "futures_prices_noadj": {
        "files": [f"Fut_{leg}_N_NoAdj.csv" for leg in ("1st", "2nd", "3rd")],
        "format": "csv",
        "sep": ";",
        "decimal": ",",
        "date_format": "%d.%m.%Y",
        "frequency": "daily, weekdays",
        "index": "trade date, unnamed first column",
        "columns": "Bloomberg tickers",
        "units": "USD per unit of the underlying",
        "na_values": ["#N/A N/A", "#N/A Invalid Security", "#N/A Field Not Applicable", ""],
    },
    "commodity_hdfstore": {
        "files": ["Commodity_HDFStore.h5"],
        "format": "hdf5 (pandas HDFStore, table format)",
        "group": "/Raw_data",
        "frequency": "daily, weekly and monthly datasets",
        "units": "returns as decimal fractions",
    },
    "cftc_positions": {
        "files": [f"COT/f_year_{y}.xls" for y in ("2006_2015",) + tuple(range(2016, 2025))],
        "format": "Excel 97-2003 workbook (.xls), read with xlrd",
        "frequency": "weekly",
        "columns": "positions by trader category, open interest, market name and code",
        "units": "number of contracts",
        "loader": "lib.cftc.load_dcot",
    },
    "recession_indicator": {
        "files": ["USRECD.csv"],
        "format": "csv",
        "frequency": "daily",
        "units": "0 or 1",
        "loader": "lib.raw_inputs.load_recession_indicator",
    },
}

NEARBY_LEGS = ("1st", "2nd", "3rd")

#: Bloomberg ticker to commodity name. ``HU`` and ``XB`` both map to ``Unlead. Gasoline``;
#: the build stage splices the two series.
TICKER_TO_COMMODITY: Dict[str, str] = {
    "CO": "Brent Crude Oil",
    "QS": "Gasoline",
    "CL": "WTI Crude Oil",
    "HO": "Heating Oil",
    "NG": "Natural Gas",
    "PN": "Propane",
    "HU": "Unlead. Gasoline",
    "XB": "Unlead. Gasoline",
    "RS": "Canola",
    "KO": "Palm Oil",
    "V6": "Butter",
    "CHE": "Cheese",
    "O": "Oats",
    "RR": "Rough Rice",
    "C": "Corn",
    "SM": "Soybean Meal",
    "BO": "Soybean Oil",
    "S": "Soybeans",
    "W": "Wheat (SRW)",
    "KW": "Wheat (HRW)",
    "FU": "Barley",
    "C7": "Cottonseed",
    "FC": "Feeder Cattle",
    "LH": "Lean Hogs",
    "LC": "Live Cattle",
    "PB": "Pork Bellies",
    "LA": "Aluminium",
    "CVT": "Cobalt",
    "HG": "Copper",
    "GC": "Gold",
    "PA": "Palladium",
    "PL": "Platinum",
    "SI": "Silver",
    "SCO": "Iron Ore",
    "LL": "Lead",
    "LN": "Nickel",
    "LT": "Tin",
    "LX": "Zinc",
    "CC": "Cocoa",
    "KC": "Coffee",
    "CT": "Cotton",
    "JO": "Orange Juice",
    "SB": "Sugar",
    "DL": "Ethanol",
    "LB": "Lumber",
    "DA": "Milk",
    "JN": "Rubber",
}


# --------------------------------------------------------------------------------------
# Loaders
# --------------------------------------------------------------------------------------


def load_futures_prices(leg: str = "1st") -> pd.DataFrame:
    """Daily settlement prices of one nearby leg, one column per Bloomberg ticker.

    ``leg`` is one of ``"1st"``, ``"2nd"``, ``"3rd"``. Returns a frame indexed by trade date
    (ascending ``DatetimeIndex``) with float64 columns.
    """
    if leg not in NEARBY_LEGS:
        raise ValueError(f"leg must be one of {NEARBY_LEGS}, got {leg!r}")

    spec = RAW_INPUTS["futures_prices_noadj"]
    path = raw_data_dir() / f"Fut_{leg}_N_NoAdj.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; set {_ENV_VAR} to the data directory")

    df = pd.read_csv(
        path,
        sep=spec["sep"],
        decimal=spec["decimal"],
        index_col=0,
        na_values=spec["na_values"],
        keep_default_na=True,
        dayfirst=True,
        parse_dates=True,
    )
    df.columns = [str(c).strip() for c in df.columns]
    df.index = pd.DatetimeIndex(df.index)
    df.index.name = "date"
    df = df.sort_index()
    df = df.astype("float64")
    return df


def load_recession_indicator() -> pd.Series:
    """FRED's daily ``USRECD`` recession indicator (1 in recession, 0 otherwise), by date."""
    path = raw_data_dir() / RAW_INPUTS["recession_indicator"]["files"][0]
    daily = pd.read_csv(path, parse_dates=["observation_date"])
    return daily.set_index("observation_date")["USRECD"].astype(int)


def load_hdf_raw(dataset: str, filename: str = "Commodity_HDFStore") -> pd.DataFrame:
    """Read one dataset from the ``/Raw_data`` group of an HDF store.

    Parameters
    ----------
    dataset
        Dataset name within ``/Raw_data``, e.g. ``"return_series_monthly"``.
    filename
        Store name without the ``.h5`` extension.
    """
    path = raw_data_dir() / f"{filename}.h5"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; set {_ENV_VAR} to the data directory")
    with pd.HDFStore(path, "r") as store:
        key = f"/Raw_data/{dataset}"
        if key not in store:
            raise KeyError(f"{key} not in {path.name}; available: {sorted(store.keys())}")
        return store.select(key)
