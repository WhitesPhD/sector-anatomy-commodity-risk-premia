"""Verify the Driscoll-Kraay covariance estimator.

Run: ``python tests/test_driscoll_kraay.py``
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code_package"))
from lib.inference import driscoll_kraay  # noqa: E402

results = []


def report(name, ok, detail=""):
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:56s} {detail}")


rng = np.random.default_rng(20260924)
T = 300
x = rng.standard_normal(T)
y = 0.5 * x + rng.standard_normal(T)
X = sm.add_constant(x)
fit = sm.OLS(y, X).fit()
for lags in (0, 3, 7):
    nw = fit.get_robustcov_results(cov_type="HAC", maxlags=lags, use_correction=False).cov_params()
    dk = driscoll_kraay(X, fit.resid, np.arange(T), lags)
    gap = float(np.abs(dk - nw).max())
    report(f"one unit: equals Newey-West with {lags} lags", gap < 1e-12, f"max gap {gap:.1e}")

# Several units sharing a common shock each period: the scores are correlated across units,
# which Driscoll-Kraay allows for and heteroskedasticity-robust errors ignore.
N, T = 5, 400
common = rng.standard_normal(T)
xs = np.tile(common, N) + 0.1 * rng.standard_normal(N * T)
ys = 0.3 * xs + np.tile(rng.standard_normal(T), N) + rng.standard_normal(N * T)
periods = np.tile(np.arange(T), N)
Xp = sm.add_constant(xs)
fp = sm.OLS(ys, Xp).fit()
dk = driscoll_kraay(Xp, fp.resid, periods, 0)
hc = fp.get_robustcov_results(cov_type="HC0").cov_params()
report("common shocks: wider than White standard errors", dk[1, 1] > 2 * hc[1, 1],
       f"ratio {dk[1, 1] / hc[1, 1]:.1f}")
manual = np.zeros((T, 2))
np.add.at(manual, periods, Xp * fp.resid[:, None])
bread = np.linalg.inv(Xp.T @ Xp)
report("lag 0: sum of period score outer products",
       np.allclose(dk, bread @ manual.T @ manual @ bread, atol=0, rtol=1e-12))

print()
print("Driscoll-Kraay matches its definition." if all(results) else "MISMATCH")
raise SystemExit(0 if all(results) else 1)
