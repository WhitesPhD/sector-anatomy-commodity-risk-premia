"""Build the monthly CFTC trader-positioning panel from the Disaggregated COT files.

Run from anywhere::

    python code_package/05_build_cftc_positions.py

Reads ``Data/COT/f_year_*.xls`` and writes ``Data/cftc_monthly_positions.csv``, one row per
commodity-month.

Definitions and market selection are documented in ``lib/cftc.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import cftc  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402

OUTPUT_NAME = "cftc_monthly_positions.csv"


def main() -> int:
    out_dir = project_root() / "Data"

    raw = cftc.load_dcot()

    selected = cftc.select_markets(raw)
    weekly = cftc.weekly_positions(selected)
    monthly = cftc.monthly_positions(weekly)

    monthly.to_csv(out_dir / OUTPUT_NAME, index=False)

    print(f"\n{len(monthly):,} commodity-months, {monthly['date'].min():%Y-%m} to "
          f"{monthly['date'].max():%Y-%m}")

    print(f"\nwrote {out_dir / OUTPUT_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
