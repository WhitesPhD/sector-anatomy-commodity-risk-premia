"""Verify the sector decomposition against its definition.

Run: ``python tests/test_decomposition.py``
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code_package"))
from lib import decomposition as dec  # noqa: E402

TOL = 1e-12
results = []


def report(name, ok, detail=""):
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:44s} {detail}")


rng = np.random.default_rng(4)
idx = pd.date_range("2000-01-31", periods=6, freq="ME")
cols = [f"c{i}" for i in range(9)]
sectors = {c: ("A" if i < 4 else "B" if i < 7 else "C") for i, c in enumerate(cols)}
raw = pd.DataFrame(rng.normal(0, 1, (6, 9)), index=idx, columns=cols)
raw.iloc[2, 0] = 1e6          # outlier: sets the sector mean under the default ordering
raw.iloc[3, 5] = np.nan       # a missing commodity

z, S, v = dec.decompose(raw, sectors, restandardize=False)

report("unranked signal is returned on its own scale",
       float(z.max().max()) == 1e6)

# The default ordering projects the characteristic on its own scale, and the planted outlier
# puts that scale at 1e6, so these identities are checked to a tolerance relative to the
# magnitude of the values involved rather than to a fixed absolute one.
def close(a, b, scale):
    return abs(a - b) <= TOL * max(1.0, abs(scale))


ok = True
for d in idx:
    for sec in set(sectors.values()):
        members = [c for c in cols if sectors[c] == sec and pd.notna(z.loc[d, c])]
        if not members:
            continue
        vals = S.loc[d, members]
        mean = z.loc[d, members].mean()
        if vals.nunique() != 1 or not close(vals.iloc[0], mean, mean):
            ok = False
report("sector-wide is the sector mean, constant within sector", ok)

ok = True
for d in idx:
    for sec in set(sectors.values()):
        members = [c for c in cols if sectors[c] == sec and pd.notna(z.loc[d, c])]
        if not members:
            continue
        if not close(v.loc[d, members].sum(), 0.0, z.loc[d, members].abs().max()):
            ok = False
report("sector-adjusted sums to zero within each sector", ok)

report("components add back to the input signal",
       float((z - (S + v)).abs().max().max()) <= TOL * float(z.abs().max().max()))

lhs = z.var(axis=1, ddof=0)
rhs = S.var(axis=1, ddof=0) + v.var(axis=1, ddof=0)
report("variance splits exactly: Var(z) = Var(S) + Var(v)",
       float((lhs - rhs).abs().max()) < TOL)

# The outlier month, under both orderings. The default, which 03_build_portfolios.py uses,
# projects the raw characteristic, so a single extreme commodity sets its sector's mean;
# ranking first bounds that mean to [-0.5, 0.5].
month = idx[2]
sec_a = [c for c in cols if sectors[c] == "A"]
raw_mean = float(S.loc[month, sec_a[0]])
_, S_ranked, _ = dec.decompose(raw, sectors, restandardize=False, rank_first=True)
ranked_mean = float(S_ranked.loc[month, sec_a[0]])

report("default ordering: one outlier sets its sector mean",
       raw_mean > 1e5, f"raw value 1e6 -> sector mean {raw_mean:,.0f}")
report("rank_first bounds the sector mean under an outlier",
       abs(ranked_mean) <= 0.5, f"same month -> sector mean {ranked_mean:+.3f}")

zr, Sr, vr = dec.decompose(raw, sectors, restandardize=True)
ok = True
for d in idx:
    a = S.loc[d].dropna()
    b = Sr.loc[d].reindex(a.index)
    if len(a) > 1 and not np.allclose(a.rank().to_numpy(), b.rank().to_numpy()):
        ok = False
report("re-standardizing preserves the ordering", ok, "tercile membership unchanged")

shares = dec.variance_shares(raw, sectors)
report("variance shares sum to one",
       float((shares.share_sector_wide + shares.share_sector_adjusted - 1).abs().max()) < TOL)

# the sector map in config/const.yaml covers all 46 commodities
real = dec.load_sectors()
report("sector recorded for all 46 commodities", len(real) == 46,
       f"{len(set(real.values()))} sectors")

print()
print("Decomposition matches its definition." if all(results) else "MISMATCH")
raise SystemExit(0 if all(results) else 1)
