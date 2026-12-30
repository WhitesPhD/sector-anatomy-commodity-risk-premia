"""Verify the beta and signal characteristics against their definitions.

Each check evaluates the definition directly on a small fixture and compares it against the
vectorized implementation, the same way ``test_moments.py`` does.

Run: ``python tests/test_betas_signals.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code_package"))

from lib import betas, signals  # noqa: E402

TOL = 1e-9
results = []


def report(name, ok, detail=""):
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:34s} {detail}")


def test_expanding_ar1_no_lookahead():
    """The residual at t must not change when later observations are appended."""
    rng = np.random.default_rng(7)
    x = pd.Series(rng.normal(0, 1, 200)).cumsum().diff().fillna(0.0)
    full = betas.expanding_ar1_residual(x, min_obs=36)
    truncated = betas.expanding_ar1_residual(x.iloc[:120], min_obs=36)
    overlap = truncated.dropna().index
    worst = (full.loc[overlap] - truncated.loc[overlap]).abs().max()
    report("expanding AR(1) has no look-ahead", worst < TOL, f"max drift {worst:.2e}")


def test_expanding_ar1_matches_ols():
    """At a given date the residual equals an OLS fit on data up to that date."""
    rng = np.random.default_rng(11)
    x = pd.Series(rng.normal(0, 1, 150))
    got = betas.expanding_ar1_residual(x, min_obs=36)
    t = 100
    y = x.iloc[1 : t + 1].to_numpy()
    z = x.iloc[0:t].to_numpy()
    coef = np.linalg.lstsq(np.column_stack([np.ones_like(z), z]), y, rcond=None)[0]
    expected = x.iloc[t] - (coef[0] + coef[1] * x.iloc[t - 1])
    report("expanding AR(1) matches direct OLS", abs(expected - got.iloc[t]) < TOL,
           f"diff {abs(expected - got.iloc[t]):.2e}")


def test_intermediate_momentum_window():
    """mom_12_7 must cover exactly months t-12..t-7, six terms."""
    n = 40
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    r = pd.DataFrame({"A": np.arange(1, n + 1) / 1000.0}, index=idx)
    got = signals.intermediate_momentum(r)
    t = 30
    expected = np.prod(1.0 + r["A"].iloc[t - 12 : t - 6].to_numpy()) - 1.0
    ok = abs(expected - got["A"].iloc[t]) < TOL
    report("intermediate_momentum window", ok,
           f"covers {r.index[t-12].date()}..{r.index[t-7].date()} (6 months)")


def test_residual_momentum_horizon():
    """Six months must compound 126 daily residuals, twelve months 252."""
    rng = np.random.default_rng(3)
    n = 900
    idx = pd.bdate_range("2015-01-01", periods=n)
    mkt = pd.Series(rng.normal(0, 0.01, n), index=idx)
    r = pd.DataFrame({"A": 0.8 * mkt.values + rng.normal(0, 0.008, n)}, index=idx)
    got = signals.residual_momentum(r, mkt, months=6, estimation_window=504)

    import statsmodels.api as sm
    from statsmodels.regression.rolling import RollingOLS

    exog = sm.add_constant(mkt.rename("mkt").to_frame())
    params = RollingOLS(r["A"], exog, window=504).fit().params
    t = 800
    a, b = params["const"].iloc[t], params["mkt"].iloc[t]
    resid = r["A"].iloc[t - 125 : t + 1] - a - b * mkt.iloc[t - 125 : t + 1]
    expected = np.prod(1.0 + resid.to_numpy()) - 1.0
    ok = abs(expected - got["A"].iloc[t]) < TOL
    report("residual_momentum 6m = 126 days", ok, f"diff {abs(expected - got['A'].iloc[t]):.2e}")


def test_growth_oi_definition():
    """growth_oi must be the month-over-month difference of oi * price."""
    idx = pd.date_range("2010-01-31", periods=6, freq="ME")
    oi = pd.DataFrame({"A": [100.0, 110, 120, 130, 140, 150]}, index=idx)
    px = pd.DataFrame({"A": [10.0, 11, 9, 12, 12, 13]}, index=idx)
    got = signals.growth_rate_open_interest(oi, px)
    expected = (oi["A"] * px["A"]).diff()
    ok = (got["A"] - expected).abs().max() < TOL
    report("growth_oi = diff(oi * price)", ok, "monthly difference of oi * price")


def test_bab_shrinkage():
    """bab must reduce to 0.4 + 0.6 * beta_ts."""
    rng = np.random.default_rng(5)
    n = 1200
    idx = pd.bdate_range("2012-01-01", periods=n)
    mkt = pd.Series(rng.normal(0, 0.01, n), index=idx)
    r = pd.DataFrame({"A": 1.3 * mkt.values + rng.normal(0, 0.006, n)}, index=idx)
    got = betas.betting_against_beta(r, mkt, vol_window=252, corr_window=750)

    li, lm = np.log1p(r["A"]), np.log1p(mkt)
    si = li.rolling(252).std(ddof=0)
    sm_ = lm.rolling(252).std(ddof=0)
    rho = li.rolling(3).sum().rolling(750).corr(lm.rolling(3).sum())
    expected = 0.4 + 0.6 * (rho * si / sm_)
    ok = (got["A"] - expected).abs().max() < TOL
    report("bab uses log returns + shrinkage", ok, "0.4 + 0.6 * rho * sigma_i / sigma_m")


def main() -> int:
    print(f"Definition checks, tolerance={TOL:g}\n")
    test_expanding_ar1_no_lookahead()
    test_expanding_ar1_matches_ols()
    test_intermediate_momentum_window()
    test_residual_momentum_horizon()
    test_growth_oi_definition()
    test_bab_shrinkage()
    print()
    if all(results):
        print("All beta and signal characteristics match their definitions.")
        return 0
    print("MISMATCH")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
