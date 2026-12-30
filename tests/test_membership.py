"""Verify the sample-membership rule.

A characteristic belongs to a sample when at least ten commodities carry it in every
signal month, from the month before the sample starts to the month before it ends.

Run: ``python tests/test_membership.py``
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1] / "code_package"
sys.path.insert(0, str(root))
spec = importlib.util.spec_from_file_location("build", root / "02_build_characteristics.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)

idx = pd.date_range("1999-10-31", "2001-06-30", freq="ME")
cols = [f"c{i}" for i in range(12)]


def frame(n_available_by_month):
    out = pd.DataFrame(np.nan, index=idx, columns=cols)
    for date, n in n_available_by_month.items():
        out.loc[date, cols[:n]] = 1.0
    return out


full = frame({d: 12 for d in idx})
late = frame({d: (12 if d >= pd.Timestamp("2000-02-29") else 0) for d in idx})
dip = frame({d: (9 if d == pd.Timestamp("2000-08-31") else 12) for d in idx})
edge = frame({d: (12 if d >= pd.Timestamp("1999-12-31") else 0) for d in idx})

samples = {"s": ("2000-01-31", "2001-06-30")}
got = build.membership({"full": full, "late": late, "dip": dip, "edge": edge}, samples)["s"]
expected = {"full": True, "late": False, "dip": False, "edge": True}

ok = True
for name, want in expected.items():
    passed = bool(got[name]) == want
    ok &= passed
    print(f"  {'PASS' if passed else 'FAIL'}  {name:5s} expected {want!s:5s} got {bool(got[name])}")
print()
print("Membership rule behaves as specified." if ok else "MISMATCH")
raise SystemExit(0 if ok else 1)
