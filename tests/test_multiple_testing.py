"""Verify the Benjamini-Hochberg correction.

Run: ``python tests/test_multiple_testing.py``
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code_package"))
from lib.inference import benjamini_hochberg  # noqa: E402

results = []


def report(name, ok, detail=""):
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:52s} {detail}")


# Worked example: m = 5, q = 0.05, thresholds 0.01, 0.02, 0.03, 0.04, 0.05. The largest k with
# p_(k) <= k q / m is k = 3 (0.025 <= 0.03), so the three smallest are rejected even though
# p_(2) = 0.021 exceeds its own threshold of 0.02: the procedure steps up.
p = np.array([0.041, 0.001, 0.025, 0.021, 0.30])
got = benjamini_hochberg(p, 0.05)
report("worked example, step-up rejects three", got.tolist() == [False, True, True, True, False],
       str(got.tolist()))

rng = np.random.default_rng(20260924)
agree = True
for _ in range(500):
    m = int(rng.integers(1, 250))
    pv = np.concatenate([rng.uniform(size=m // 2), rng.uniform(0, 0.02, size=m - m // 2)])
    q = float(rng.choice([0.05, 0.10]))
    agree &= np.array_equal(benjamini_hochberg(pv, q), multipletests(pv, q, "fdr_bh")[0])
report("matches statsmodels fdr_bh on 500 random sets", bool(agree))

pn = np.array([0.001, np.nan, 0.04, 0.2])
got = benjamini_hochberg(pn, 0.10)
ref = multipletests(pn[~np.isnan(pn)], 0.10, "fdr_bh")[0]
report("missing p-values are skipped, not rejected",
       not got[1] and np.array_equal(got[~np.isnan(pn)], ref), str(got.tolist()))
report("no rejection when nothing qualifies",
       not benjamini_hochberg(np.array([0.5, 0.9]), 0.10).any())

print()
print("Benjamini-Hochberg matches its definition." if all(results) else "MISMATCH")
raise SystemExit(0 if all(results) else 1)
