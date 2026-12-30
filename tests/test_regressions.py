"""Verify the Dimson beta against its definition and check it for look-ahead.

Run: ``python tests/test_regressions.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code_package"))

from lib import regressions  # noqa: E402

TOL = 1e-9
WINDOW, MAX_LAG, STEP = 60, 21, 5
results = []


def report(name, ok, detail=""):
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:52s} {detail}")


rng = np.random.default_rng(7)
days = pd.bdate_range("2020-01-01", periods=240)
market = pd.Series(rng.normal(0, 0.01, len(days)), index=days)
returns = pd.DataFrame({"a": 0.8 * market + rng.normal(0, 0.01, len(days))}, index=days)

dimson = regressions.dimson_beta(returns, market, window=WINDOW, max_lag=MAX_LAG, step=STEP)

# the value at day d does not move when market returns after d are changed
d = 180
altered = market.copy()
altered.iloc[d + 1:] = rng.normal(0, 0.05, len(days) - d - 1)
dimson_altered = regressions.dimson_beta(returns, altered, window=WINDOW, max_lag=MAX_LAG,
                                         step=STEP)
report("value at day d uses no market return after d",
       np.allclose(dimson.iloc[:d + 1], dimson_altered.iloc[:d + 1], atol=TOL, equal_nan=True))

# the value at day d is the direct regression on the window ending MAX_LAG days earlier
offsets = list(range(STEP, MAX_LAG + 1, STEP))
end = d - max(offsets)
rows = range(end - WINDOW + 1, end + 1)
X = pd.DataFrame({"mkt": market.iloc[list(rows)].to_numpy()})
for k in offsets:
    X[f"lag{k}"] = [market.iloc[i - k] for i in rows]
    X[f"lead{k}"] = [market.iloc[i + k] for i in rows]
fit = sm.OLS(returns["a"].iloc[list(rows)].to_numpy(), sm.add_constant(X)).fit()
direct = float(fit.params.drop("const").sum())
report("value at day d equals the regression ending MAX_LAG days earlier",
       abs(dimson["a"].iloc[d] - direct) < TOL, f"{dimson['a'].iloc[d]:.6f} vs {direct:.6f}")

# the last day of the sample carries a value
report("defined on the last day of the sample", bool(np.isfinite(dimson["a"].iloc[-1])))

print()
print("Dimson beta matches its definition." if all(results) else "MISMATCH")
raise SystemExit(0 if all(results) else 1)
