"""Verify the linear-weight construction: additivity, neutrality, lag and sign.

Run: ``python tests/test_linear_weights.py``
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code_package"))
from lib import portfolios as pf  # noqa: E402

TOL = 1e-12
results = []


def report(name, ok, detail=""):
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:52s} {detail}")


rng = np.random.default_rng(20260923)
idx = pd.date_range("2000-01-31", periods=24, freq="ME")
sizes = {"Energy": 5, "Metals": 7, "Softs": 3}
cols, sectors = [], {}
for sector, n in sizes.items():
    for i in range(n):
        cols.append(f"{sector}{i}")
        sectors[f"{sector}{i}"] = sector

signal = pd.DataFrame(rng.standard_normal((len(idx), len(cols))), index=idx, columns=cols)
signal = signal.mask(rng.random(signal.shape) < 0.1)          # scattered missing signals
signal.iloc[3, :6] = np.nan                                      # a month below ten
returns = pd.DataFrame(rng.standard_normal((len(idx), len(cols))) * 0.05,
                       index=idx, columns=cols)
returns = returns.mask(rng.random(returns.shape) < 0.05)        # returns missing at random

w = pf.linear_weights(signal, sectors)
u, sw, sa = w["unadjusted"], w["sector_wide"], w["sector_adjusted"]
live = u.notna().any(axis=1)

gap = (u - sw - sa).abs().max().max()
report("weights are additive, w = w_SW + w_SA", gap < TOL, f"max gap {gap:.1e}")

net = max(frame[live].sum(axis=1).abs().max() for frame in (u, sw, sa))
report("each construction is dollar-neutral", net < TOL, f"max |sum w| {net:.1e}")

gross = (u[live].abs().sum(axis=1) - 2).abs().max()
report("unadjusted gross exposure is one per side", gross < TOL, f"max gap {gross:.1e}")

labels = pd.Series(sectors)
flat = all(sw.loc[d, labels.index[labels == s]].dropna().nunique() <= 1
           for d in idx[live] for s in sizes)
report("sector-wide weight is common within a sector", flat)

within = max(sa.loc[d, labels.index[labels == s]].sum() for d in idx[live] for s in sizes)
report("sector-adjusted weights sum to zero within a sector", abs(within) < TOL,
       f"max |sum| {abs(within):.1e}")

thin = signal.notna().sum(axis=1) < pf.MIN_ASSETS
report("months below ten commodities carry no weights",
       thin.any() and not live[thin].any() and live[~thin].all(),
       f"{int(thin.sum())} thin months")

r = {k: pf.linear_returns(returns, v) for k, v in w.items()}
gap_r = (r["unadjusted"] - r["sector_wide"] - r["sector_adjusted"]).abs().max()
report("returns are additive with missing returns", gap_r < TOL, f"max gap {gap_r:.1e}")

manual = (u.iloc[5] * returns.iloc[6]).sum()
report("weights formed at t-1 earn the return of t",
       abs(r["unadjusted"].iloc[6] - manual) < TOL)
report("no return in the first month", np.isnan(r["unadjusted"].iloc[0]))

flipped = pf.linear_weights(signal, sectors, sign=-1.0)
neg = max((flipped[k] + w[k]).abs().max().max() for k in w)
report("reversing the sign negates all three portfolios", neg < TOL, f"max gap {neg:.1e}")

print()
print("Linear weights match their definitions." if all(results) else "MISMATCH")
raise SystemExit(0 if all(results) else 1)
