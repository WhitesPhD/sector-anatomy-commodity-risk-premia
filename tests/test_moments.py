"""Verify the vectorized moment implementations against brute-force definitions.

The functions in ``lib/moments.py`` expand the moment formulas into rolling raw moments so
that they run vectorized over the whole panel. Each one is checked here against a direct
windowed evaluation of its definition.

Run: ``python tests/test_moments.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code_package"))

from lib import moments  # noqa: E402

WINDOW = 60
TOL = 1e-12


def _fixture(n: int = 400, k: int = 3, seed: int = 20260919):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=n)
    mkt = pd.Series(rng.normal(0.0003, 0.011, n), index=idx, name="bmk")
    cols = {}
    for j in range(k):
        beta = 0.5 + 0.5 * j
        cols[f"C{j}"] = beta * mkt.values + rng.normal(0, 0.009, n)
    # deliberate skew and fat tails in one column so third and fourth moments are not ~0
    cols["C0"] = cols["C0"] + rng.standard_t(4, n) * 0.004
    return pd.DataFrame(cols, index=idx), mkt


def _windows(frame, window):
    for end in range(window, len(frame) + 1):
        yield end - 1, slice(end - window, end)


def _check(name, got, want_fn, returns, bmk, window):
    """Compare a vectorized result against a brute-force evaluation, window by window."""
    worst = 0.0
    compared = 0
    for pos, sl in _windows(returns, window):
        for col in returns.columns:
            r = returns[col].iloc[sl].to_numpy()
            m = bmk.iloc[sl].to_numpy()
            expected = want_fn(r, m)
            actual = got[col].iloc[pos]
            if np.isnan(expected) and np.isnan(actual):
                continue
            worst = max(worst, abs(expected - actual))
            compared += 1
    status = "PASS" if worst < TOL else "FAIL"
    print(f"  {status}  {name:22s} max abs diff {worst:.3e}  ({compared} window-columns)")
    return worst < TOL


def main() -> int:
    returns, bmk = _fixture()
    w = WINDOW
    ok = True
    print(f"Brute-force check, window={w}, tolerance={TOL:g}\n")

    ok &= _check(
        "realized_variance",
        moments.realized_variance(returns, w),
        lambda r, m: np.mean(r**2),
        returns, bmk, w,
    )
    ok &= _check(
        "realized_volatility",
        moments.realized_volatility(returns, w),
        lambda r, m: np.sqrt(np.mean(r**2)),
        returns, bmk, w,
    )
    ok &= _check(
        "realized_skewness",
        moments.realized_skewness(returns, w),
        lambda r, m: np.mean((r - r.mean()) ** 3) / np.mean((r - r.mean()) ** 2) ** 1.5,
        returns, bmk, w,
    )
    ok &= _check(
        "realized_kurtosis",
        moments.realized_kurtosis(returns, w),
        lambda r, m: np.mean((r - r.mean()) ** 4) / np.mean((r - r.mean()) ** 2) ** 2 - 3,
        returns, bmk, w,
    )
    ok &= _check(
        "coskewness",
        moments.coskewness(returns, bmk, w),
        lambda r, m: np.mean((r - r.mean()) * (m - m.mean()) ** 2)
        / (np.sqrt(np.mean((r - r.mean()) ** 2)) * np.mean((m - m.mean()) ** 2)),
        returns, bmk, w,
    )
    ok &= _check(
        "cokurtosis",
        moments.cokurtosis(returns, bmk, w),
        lambda r, m: np.mean((r - r.mean()) * (m - m.mean()) ** 3)
        / (np.sqrt(np.mean((r - r.mean()) ** 2)) * np.mean((m - m.mean()) ** 2) ** 1.5),
        returns, bmk, w,
    )
    ok &= _check(
        "semi_deviation",
        moments.semi_deviation(returns, w),
        lambda r, m: np.sqrt(np.mean(r[r <= 0] ** 2)) if (r <= 0).any() else np.nan,
        returns, bmk, w,
    )

    from scipy.stats import norm

    def cf(r, m):
        mu = r.mean()
        mu2 = np.mean((r - mu) ** 2)
        s = np.mean((r - mu) ** 3) / mu2**1.5
        k = np.mean((r - mu) ** 4) / mu2**2 - 3
        z = norm.ppf(0.05)
        zcf = z + (z**2 - 1) * s / 6 + (z**3 - 3 * z) * k / 24 - (2 * z**3 - 5 * z) * s**2 / 36
        return -(mu + zcf * np.sqrt(mu2))

    ok &= _check("var_cornish_fisher", moments.var_cornish_fisher(returns, w), cf, returns, bmk, w)

    print()
    if ok:
        print("All moment implementations match their definitions.")
        return 0
    print("MISMATCH")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
