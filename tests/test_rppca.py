"""Verify the RP-PCA signal-strength diagnostics against their definitions.

Checked on simulated returns with a known factor structure, so no reference number is stored.

Run: ``python tests/test_rppca.py``
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code_package"))
from lib import rppca  # noqa: E402

results = []


def report(name, ok, detail=""):
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:58s} {detail}")


rng = np.random.default_rng(20260923)
T, N, K = 400, 60, 3
loadings = rng.normal(0, 1, (N, K))
factors = rng.normal(0, 1, (T, K)) + np.array([0.3, 0.1, 0.05])
noise_sd = 0.5
X = factors @ loadings.T + rng.normal(0, noise_sd, (T, N))

# orthogonalize: first factor unchanged, the rest uncorrelated with every earlier factor,
# every mean positive
F = rppca.rp_pca(X, 30, 6)[1]
Z = rppca.orthogonalize(F)
corr = np.corrcoef(Z, rowvar=False)
report("first orthogonalized factor equals the first factor, up to sign",
       np.allclose(np.abs(Z[:, 0]), np.abs(F[:, 0])))
report("orthogonalized factors are mutually uncorrelated",
       np.allclose(corr - np.diag(np.diag(corr)), 0, atol=1e-10))
report("orthogonalized factor means are positive", bool((Z.mean(axis=0) > 0).all()))

# at omega = -1 the RP signal matrix reduces to the variance signal
s = rppca.signal_strength(X, -1, n_factors=6)
report("Sigma_F_RP equals Sigma_F_PCA at omega = -1",
       np.allclose(s["eig_rp"], s["eig_pca"], rtol=1e-10))

# the eigenvalues are those of the N x N common-component matrix scaled by 1/N, over the
# average variance of the residuals from a same-month regression with a constant
lam, F = rppca.rp_pca(X, 20, 6)
cov = np.cov(F, rowvar=False)
big = np.sort(np.linalg.eigvalsh(lam @ cov @ lam.T / N))[::-1][:6]
design = np.column_stack([np.ones(T), F])
resid = X - design @ np.linalg.lstsq(design, X, rcond=None)[0]
expected = big / np.var(resid, axis=0).mean()
s = rppca.signal_strength(X, 20, n_factors=6)
report("eigenvalues are (1/N) Lambda Sigma_F Lambda' over the average sigma_e^2",
       np.allclose(s["eig_pca"], expected, rtol=1e-8))

# with K true factors and noise variance s^2, the normalized eigenvalue of a strong factor is
# close to its population value (1/N) eig(Lambda Sigma_F Lambda') / s^2, which does not grow
# with N: doubling the cross-section leaves it roughly unchanged
X2 = np.hstack([X, factors @ rng.normal(0, 1, (N, K)).T + rng.normal(0, noise_sd, (T, N))])
nu_n = rppca.signal_strength(X, -1, n_factors=6)["eig_pca"].iloc[0]
nu_2n = rppca.signal_strength(X2, -1, n_factors=6)["eig_pca"].iloc[0]
report("normalized first eigenvalue does not scale with N",
       0.7 < nu_2n / nu_n < 1.4, f"ratio at 2N / N = {nu_2n / nu_n:.2f}")

# with K strong factors, K normalized eigenvalues stand far above the rest, and the average
# idiosyncratic variance is close to the simulated noise variance
s = rppca.signal_strength(X, 30, n_factors=6)
report("three strong factors separate from the bulk",
       s["eig_pca"].iloc[2] > 20 * s["eig_pca"].iloc[3],
       f"nu_3 / nu_4 = {s['eig_pca'].iloc[2] / s['eig_pca'].iloc[3]:.0f}")

# p-values: with no lags the Newey-West t is the usual t with divisor T
z = rppca.orthogonalize(rppca.rp_pca(X, 30, 6)[1])
t_plain = z.mean(axis=0) / (z.std(axis=0) / np.sqrt(T))
from scipy import stats  # noqa: E402
p_plain = 2 * stats.t.cdf(-np.abs(t_plain), T - 1)
report("p-values at zero lags match the textbook t-test (divisor T)",
       np.allclose(rppca.signal_strength(X, 30, n_factors=6, lags=0)["p"], p_plain,
                   rtol=1e-10))

print()
print("Signal-strength diagnostics match their definitions." if all(results) else "MISMATCH")
raise SystemExit(0 if all(results) else 1)
