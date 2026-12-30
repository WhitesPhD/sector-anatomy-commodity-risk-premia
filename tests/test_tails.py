"""Verify tail_risk and systematic_tail_risk against direct evaluations.

Run: ``python tests/test_tails.py``
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code_package"))
from lib import tails  # noqa: E402

TOL = 1e-10
results = []


def report(name, ok, detail=""):
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:38s} {detail}")


def fixture(n=500, seed=99):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=n)
    mkt = pd.Series(rng.standard_t(5, n) * 0.01, index=idx)
    asset = pd.DataFrame({"A": 0.9 * mkt.values + rng.standard_t(5, n) * 0.008}, index=idx)
    return asset, mkt


def test_tail_risk_matches_definition():
    asset, mkt = fixture()
    got = tails.tail_risk(asset, window=252, percentile=10)
    r = asset["A"].to_numpy()[-252:]
    u = np.percentile(r, 10)
    tail = r[r <= u]
    expected = np.mean(np.log(tail / u))
    ok = abs(expected - got["A"].iloc[-1]) < TOL
    report("tail_risk = mean ln(r_k / u)", ok, f"K={len(tail)} of 252, threshold={u:.5f}")


def test_systematic_tail_risk_matches_definition():
    asset, mkt = fixture()
    k = 25
    got = tails.systematic_tail_risk(asset, mkt, window=252, k=k)
    a = -asset["A"].to_numpy()[-252:]
    m = -mkt.to_numpy()[-252:]
    a_s, m_s = np.sort(a)[::-1], np.sort(m)[::-1]
    var_a, var_m = a_s[k], m_s[k]
    alpha = k / np.sum(np.log(m_s[:k]) - np.log(var_m))
    tau = np.sum((a >= var_a) & (m >= var_m)) / k
    expected = tau * (var_a / var_m) ** (1 / alpha)
    ok = abs(expected - got["A"].iloc[-1]) < TOL
    report("system_tail_risk = tau*(VaRi/VaRm)^(1/a)", ok, f"tau={tau:.3f}, alpha_m={alpha:.3f}")


def test_alignment_survives_gaps():
    """With gaps in the asset, windows must still pair matching dates."""
    asset, mkt = fixture()
    holed = asset.copy()
    holed.iloc[100:110] = np.nan          # internal gap, market unaffected
    got = tails.systematic_tail_risk(holed, mkt, window=252, k=25)

    paired = pd.concat([holed["A"].rename("a"), mkt.rename("m")], axis=1).dropna()
    a = -paired["a"].to_numpy()[-252:]
    m = -paired["m"].to_numpy()[-252:]
    k = 25
    a_s, m_s = np.sort(a)[::-1], np.sort(m)[::-1]
    var_a, var_m = a_s[k], m_s[k]
    alpha = k / np.sum(np.log(m_s[:k]) - np.log(var_m))
    tau = np.sum((a >= var_a) & (m >= var_m)) / k
    expected = tau * (var_a / var_m) ** (1 / alpha)
    ok = abs(expected - got["A"].iloc[-1]) < TOL
    report("alignment holds across a 10-day gap", ok, "asset and market paired by date")


def main() -> int:
    print(f"Definition checks, tolerance={TOL:g}\n")
    test_tail_risk_matches_definition()
    test_systematic_tail_risk_matches_definition()
    test_alignment_survives_gaps()
    print()
    if all(results):
        print("Tail characteristics match their definitions.")
        return 0
    print("MISMATCH")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
