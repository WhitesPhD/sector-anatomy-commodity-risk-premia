"""Verify the price-based characteristics and the maturity-gap derivation.

Run: ``python tests/test_curve.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code_package"))

from lib import curve  # noqa: E402

TOL = 1e-10
results = []


def report(name, ok, detail=""):
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:36s} {detail}")


def test_gaps_against_documented_cycles():
    """Gaps must equal the spacing implied by each commodity's delivery months."""
    idx = pd.date_range("2015-01-31", periods=12, freq="ME")
    cases = {
        "WTI Crude Oil": 1,   # every month
        "Gold": 2,            # Feb Apr Jun Aug Oct Dec
        "Platinum": 3,        # Jan Apr Jul Oct
        "Palladium": 3,       # Mar Jun Sep Dec
    }
    ok = True
    for name, expected in cases.items():
        gaps = curve.maturity_gap_months(idx, name)
        if not ((gaps["gap_1_2"] == expected).all() and (gaps["gap_2_3"] == expected).all()):
            ok = False
    report("regular cycles give constant gaps", ok, "WTI 1, Gold 2, Platinum 3, Palladium 3")


def test_gaps_vary_for_irregular_cycles():
    """Sugar trades Mar/May/Jul/Oct, so its gaps must vary within the year."""
    idx = pd.date_range("2015-01-31", periods=12, freq="ME")
    gaps = curve.maturity_gap_months(idx, "Sugar")
    distinct = sorted(set(gaps["gap_1_2"].astype(int)))
    ok = len(distinct) > 1 and max(distinct) >= 5
    report("irregular cycles give varying gaps", ok, f"Sugar gap_1_2 takes values {distinct}")


def test_every_commodity_has_a_cycle():
    """All 46 commodities must have a delivery cycle recorded."""
    ok = len(curve.DELIVERY_MONTHS) == 46
    report("delivery cycle for all 46", ok, f"{len(curve.DELIVERY_MONTHS)} recorded")


def test_relative_basis_divides():
    """rel_basis must equal the two slopes each divided by its own maturity gap."""
    idx = pd.date_range("2015-01-31", periods=6, freq="ME")
    p1 = pd.DataFrame({"Gold": [100.0, 101, 102, 103, 104, 105]}, index=idx)
    p2 = pd.DataFrame({"Gold": [101.0, 102, 103, 104, 105, 106]}, index=idx)
    p3 = pd.DataFrame({"Gold": [103.0, 104, 105, 106, 107, 108]}, index=idx)
    got = curve.relative_basis(p1, p2, p3)

    gaps = curve.maturity_gap_months(idx, "Gold")
    near = np.log(p1["Gold"]) - np.log(p2["Gold"])
    far = np.log(p2["Gold"]) - np.log(p3["Gold"])
    expected = near / gaps["gap_1_2"] - far / gaps["gap_2_3"]
    ok = (got["Gold"] - expected).abs().max() < TOL
    report("rel_basis divides by maturity gaps", ok, "Gold, gaps of 2 months")


def test_value_window():
    """value must average prices from 66 to 55 months before t."""
    n = 80
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    px = pd.DataFrame({"A": np.arange(1.0, n + 1)}, index=idx)
    got = curve.value(px)
    t = 70
    expected = np.log(px["A"].iloc[t - 66 : t - 54].mean() / px["A"].iloc[t])
    ok = abs(expected - got["A"].iloc[t]) < TOL
    report("value window = t-66..t-55", ok, "12 monthly prices, 4.5 to 5.5 years prior")


def test_seasonality_uses_price():
    idx = pd.date_range("2000-01-31", periods=24, freq="ME")
    px = pd.DataFrame({"A": np.linspace(10, 20, 24)}, index=idx)
    got = curve.seasonality(px)
    t = 20
    expected = px["A"].iloc[t] / px["A"].iloc[t - 11 : t + 1].mean() - 1
    ok = abs(expected - got["A"].iloc[t]) < TOL
    report("seasonality = F / 12m mean - 1", ok, "price input")


def main() -> int:
    print(f"Definition checks, tolerance={TOL:g}\n")
    test_gaps_against_documented_cycles()
    test_gaps_vary_for_irregular_cycles()
    test_every_commodity_has_a_cycle()
    test_relative_basis_divides()
    test_value_window()
    test_seasonality_uses_price()
    print()
    if all(results):
        print("All price-based characteristics match their definitions.")
        return 0
    print("MISMATCH")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
