"""Verify the tercile sort and high-minus-low construction.

Run: ``python tests/test_portfolios.py``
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
    print(f"  {'PASS' if ok else 'FAIL'}  {name:46s} {detail}")


idx = pd.date_range("2000-01-31", periods=4, freq="ME")

# distinct signals: standard equal-sized terciles
cols = [f"c{i}" for i in range(12)]
sig = pd.DataFrame(np.tile(np.arange(12.0), (4, 1)), index=idx, columns=cols)
r = pf.tercile_ranks(sig)
sizes = r.iloc[0].value_counts().sort_index().tolist()
report("distinct signals give equal-sized terciles", sizes == [4, 4, 4], f"sizes {sizes}")
report("lowest signal in tercile 1, highest in tercile 3",
       r.iloc[0]["c0"] == 1 and r.iloc[0]["c11"] == 3)

# tied blocks, the sector-wide case: 43 assets in 5 blocks of 11/14/9/3/6
blocks = {"Metals": (11, 0.2), "Grains": (14, 0.1), "Softs": (9, 0.0),
          "Livestock": (3, -0.1), "Energy": (6, -0.2)}
names, vals, owner = [], [], []
for sec, (k, v) in blocks.items():
    for i in range(k):
        names.append(f"{sec}{i}"); vals.append(v); owner.append(sec)
tied = pd.DataFrame([vals] * 4, index=idx, columns=names)
rt = pf.tercile_ranks(tied)
row = rt.iloc[0]
same = all(row[[n for n, o in zip(names, owner) if o == sec]].nunique() == 1 for sec in blocks)
report("no sector is split across terciles", same)
alloc = {sec: int(row[[n for n, o in zip(names, owner) if o == sec]].iloc[0]) for sec in blocks}
report("sectors ordered by signal into terciles",
       alloc["Metals"] == 3 and alloc["Energy"] == 1,
       f"{alloc}")
counts = row.value_counts().sort_index().to_dict()
report("tercile sizes track thirds as closely as blocks allow",
       sum(counts.values()) == 43, f"sizes {counts}, target 14.3")

# the signal is lagged: returns in month t use the signal from t-1
rets = pd.DataFrame(0.0, index=idx, columns=cols)
rets.iloc[2] = [1.0] * 6 + [0.0] * 6           # only month 3 has returns
s2 = pd.DataFrame(0.0, index=idx, columns=cols)
s2.iloc[1] = list(range(12))                    # signal only in month 2
legs = pf.tercile_returns(rets, pf.tercile_ranks(s2.replace(0.0, np.nan)), lag=1)
report("signal at t-1 drives returns at t",
       abs(legs["P1"].iloc[2] - 1.0) < TOL and abs(legs["P3"].iloc[2] - 0.0) < TOL,
       "low tercile from month 2 earns month 3 return")

# equal weighting within tercile
rets2 = pd.DataFrame(np.tile(np.arange(12.0), (4, 1)), index=idx, columns=cols)
legs2 = pf.tercile_returns(rets2, pf.tercile_ranks(sig), lag=1)
report("terciles are equal-weighted", abs(legs2["P1"].iloc[1] - np.mean([0, 1, 2, 3])) < TOL)

# sign flips HML but leaves the tercile set unchanged
h_pos, legs_p = pf.high_minus_low(rets2, sig, sign=1.0)
h_neg, legs_n = pf.high_minus_low(rets2, sig, sign=-1.0)
report("sign flip negates HML", abs((h_pos + h_neg).dropna()).max() < TOL)
report("sign flip only relabels the terciles",
       abs(legs_p["P1"] - legs_n["P3"]).dropna().max() < TOL)

# too small a cross-section is left unsorted
small = sig.iloc[:, :8]
report("fewer than 10 commodities are not sorted", pf.tercile_ranks(small).notna().sum().sum() == 0)

# Equivariance under a sign flip, on cross-sections built to tie. Ties are what the
# sector-wide leg faces every month: few distinct values, so a tercile boundary must fall
# inside a block of equal signals and two placements can be equally close to equal thirds.
rng2 = np.random.default_rng(11)
worst = 0.0
for trial in range(400):
    n_assets = int(rng2.integers(10, 47))
    n_distinct = int(rng2.integers(2, 7))
    row = rng2.integers(0, n_distinct, n_assets).astype(float)
    up = pf._assign_row(row, 3)
    down = pf._assign_row(-row, 3)
    worst = max(worst, float(np.abs(up - (4 - down)).max()))
report("tied terciles are mirror images under a sign flip", worst == 0.0,
       f"400 tied cross-sections, max label discrepancy {worst:g}")

print()
print("Portfolio construction matches its definition." if all(results) else "MISMATCH")
raise SystemExit(0 if all(results) else 1)
