"""Verify the SPCA estimator against its definitions.

Checked on simulated returns with a known factor structure, so no reference number is stored.

Run: ``python tests/test_spca.py``
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code_package"))
from lib import spca  # noqa: E402

results = []


def report(name, ok, detail=""):
    results.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {name:66s} {detail}")


def relative(a, b):
    a, b = np.ravel(a), np.ravel(b)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


# Simulated returns: N test assets on K latent factors with positive premia. One observable
# factor loads on the first two latent factors, plus its own noise.
rng = np.random.default_rng(20260923)
T, N, K = 600, 60, 3
premia = np.array([0.010, 0.005, 0.003])
factors = premia[:, None] + rng.normal(0, 0.04, (K, T))
betas = rng.normal(1.0, 0.8, (N, K))
R = betas @ factors + rng.normal(0, 0.03, (N, T))
eta_true = np.array([0.8, -0.5, 0.0])
g = (eta_true @ factors + rng.normal(0, 0.01, T))[None, :]

# ---- selection -----------------------------------------------------------------------
scores = rng.normal(size=N)
keep = spca.select_assets(scores, 10)
report("select_assets keeps the n_select largest scores",
       keep.sum() == 10 and scores[keep].min() > scores[~keep].max())
report("select_assets keeps every asset when n_select >= N",
       spca.select_assets(scores, N).all() and spca.select_assets(scores, N + 5).all())

# ---- with every asset selected, SPCA is PCA ------------------------------------------
Rbar = R - R.mean(axis=1, keepdims=True)
gbar = g - g.mean(axis=1, keepdims=True)
U, S, Vt = np.linalg.svd(Rbar, full_matrices=False)
path = spca.spca_path(R, g, N, 5)
report("N_0 = N: eigenvalues are the squared singular values of the demeaned returns",
       relative(path.eigenvalues, S[:5] ** 2) < 1e-10,
       f"max rel. diff {relative(path.eigenvalues, S[:5] ** 2):.1e}")
report("N_0 = N: latent factors are the right singular vectors, up to sign",
       np.allclose(np.abs(np.sum(path.factors * Vt[:5], axis=1)), 1.0, atol=1e-10))
report("latent factors are orthonormal",
       np.allclose(path.factors @ path.factors.T, np.eye(5), atol=1e-10))

# closed form under PCA: gamma_k = u_k' mean(r) / s_k, eta_k = gbar v_k
closed = sum((gbar @ Vt[k]) * (U[:, k] @ R.mean(axis=1)) / S[k] for k in range(5))
fit = spca.spca_fit(R, g, N, 5)
report("N_0 = N: Gamma = sum_k (gbar v_k)(u_k' mean(r) / s_k)",
       relative(fit.risk_premium, closed) < 1e-10,
       f"max rel. diff {relative(fit.risk_premium, closed):.1e}")

# ---- definitions of the fit ----------------------------------------------------------
fit = spca.spca_fit(R, g, 25, K)
report("Gamma is eta' gamma", relative(fit.risk_premium, fit.path.eta @ fit.path.gamma) < 1e-12)
report("alpha = mean(g) - Gamma", relative(fit.alpha, g.mean(axis=1) - fit.risk_premium) < 1e-12)
B = fit.path.loadings
f = B @ R
fbar = f - f.mean(axis=1, keepdims=True)
beta_g = gbar @ fbar.T @ np.linalg.inv(fbar @ fbar.T)
report("mimicking portfolio: projection of g on the factor portfolios, mapped to weights",
       relative(fit.mimicking, beta_g @ B) < 1e-10)
report("in-sample R2 is one minus the residual share of the projection on the factors",
       abs(1 - np.sum((gbar - beta_g @ fbar) ** 2) / np.sum(gbar ** 2) - fit.r2) < 1e-12)
report("SDF weights are the tangency portfolio of the factor portfolios",
       relative(fit.sdf, f.mean(axis=1) @ np.linalg.solve(fbar @ fbar.T / T, B)) < 1e-10)
report("loadings vanish off the selected assets",
       np.all(fit.path.loadings[~fit.path.selected] == 0))
report("n_assets_used is the union of the assets selected across steps",
       fit.n_assets_used == int(fit.path.selected.any(axis=0).sum()))

# the latent factors recover the premium of g implied by the factors' sample means,
# eta_true' mean(f), and the population premium eta_true' premia lies within three
# standard errors
sample_premium = eta_true @ factors.mean(axis=1)
report("Gamma is close to the in-sample premium of g",
       abs(fit.risk_premium[0] - sample_premium) < 5e-4,
       f"{fit.risk_premium[0]:.5f} against {sample_premium:.5f}")
report("the population premium of g is within three standard errors",
       abs(fit.risk_premium[0] - eta_true @ premia) < 3 * fit.se[0],
       f"|{fit.risk_premium[0]:.4f} - {eta_true @ premia:.4f}| < 3 x {fit.se[0]:.4f}")

# ---- invariances ---------------------------------------------------------------------
order = rng.permutation(N)
permuted = spca.spca_fit(R[order], g, 25, K)
report("invariant to the order of the test assets",
       relative(permuted.risk_premium, fit.risk_premium) < 1e-10
       and relative(permuted.mimicking, fit.mimicking[:, order]) < 1e-8)
scaled = spca.spca_fit(3.0 * R, 2.0 * g, 25, K)
report("Gamma scales with g and not with the units of the test assets",
       relative(scaled.risk_premium, 2.0 * fit.risk_premium) < 1e-10)
report("t-statistic invariant to both scalings", relative(scaled.tstat, fit.tstat) < 1e-8)

# ---- exact spanning ------------------------------------------------------------------
# returns with an exact K-factor structure and an observable factor that is a portfolio of
# the test assets: K steps span it, in and out of sample
exact = betas @ factors
portfolio = (rng.normal(size=N) @ exact)[None, :]
exact_fit = spca.spca_fit(exact[:, :400], portfolio[:, :400], N, K, variance=False)
report("an exactly spanned factor is mimicked with R2 = 1 in sample",
       abs(exact_fit.r2 - 1) < 1e-10, f"1 - R2 = {1 - exact_fit.r2:.1e}")
exact_oos = spca.out_of_sample_recursive(exact, portfolio, 14, k_max=K, window=400)
report("... and recursively out of sample, with the top decile selected",
       abs(exact_oos.r2[K - 1] - 1) < 1e-10, f"1 - R2 = {1 - exact_oos.r2[K - 1]:.1e}")

# ---- Newey-West long-run cross-moment ------------------------------------------------
x = rng.normal(size=(200, 3))
y = rng.normal(size=(200, 2))
brute = x.T @ y
for s in range(1, 5):
    for t in range(s, 200):
        brute += (1 - s / 5) * (np.outer(x[t], y[t - s]) + np.outer(x[t - s], y[t]))
report("newey_west_cross equals its defining double sum",
       relative(spca.newey_west_cross(x, y, 4), brute / 200) < 1e-12)
report("newey_west_cross at zero lags is x'y / T",
       relative(spca.newey_west_cross(x, y, 0), x.T @ y / 200) < 1e-14)
report("the Wald statistic is positive with a p-value in [0, 1]",
       fit.wald > 0 and 0 <= fit.wald_pvalue <= 1)

# ---- selection share -----------------------------------------------------------------
report("top decile: ceil(0.10 N), 14 of 138",
       spca.top_decile(138) == 14 and spca.top_decile(140) == 14 and spca.top_decile(141) == 15
       and spca.top_decile(5) == 1)

# ---- recursive out of sample -----------------------------------------------------------
window, n0, kk = 450, 6, 4
rec = spca.out_of_sample_recursive(R, g, n0, k_max=kk, window=window)
report("one evaluation month per month after the first window",
       np.array_equal(rec.months, np.arange(window, T)))

# month t is priced by months before t only: altering every month from t0 on leaves the
# evaluation of months window ... t0 - 1 unchanged, bit for bit
t0 = 520
R_alt, g_alt = R.copy(), g.copy()
R_alt[:, t0:] = rng.normal(0, 0.1, (N, T - t0))
g_alt[:, t0:] = rng.normal(0, 0.1, (1, T - t0))
alt = spca.out_of_sample_recursive(R_alt, g_alt, n0, k_max=kk, window=window)
keep = rec.months < t0
report("the estimate applied to month t uses no data from t or later",
       np.array_equal(rec.hedge_error[keep], alt.hedge_error[keep])
       and np.array_equal(rec.sdf[keep], alt.sdf[keep])
       and np.array_equal(rec.benchmark[keep], alt.benchmark[keep])
       and np.array_equal(rec.target[keep], alt.target[keep]))
report("... while months from t on do change",
       not np.allclose(rec.sdf[~keep], alt.sdf[~keep]))

# with a single evaluation month the recursion is one direct fit on every earlier month
last = spca.out_of_sample_recursive(R, g, n0, k_max=kk, window=T - 1)
direct_fit = spca.spca_fit(R[:, :T - 1], g[:, :T - 1], n0, kk, variance=False)
g_prior, r_prior = g[:, :T - 1].mean(axis=1), R[:, :T - 1].mean(axis=1)
ghat = g_prior + direct_fit.mimicking @ (R[:, T - 1] - r_prior)
report("single evaluation month: hedge error of a direct fit",
       relative(last.hedge_error[0, kk - 1], g[:, T - 1] - ghat) < 1e-10)
report("single evaluation month: SDF return of a direct fit",
       relative(last.sdf[0, kk - 1], direct_fit.sdf @ R[:, T - 1]) < 1e-10)
g_prev = g[:, :T - 1]
position = g_prev.mean() / g_prev.var()
report("single evaluation month: benchmark is the mean-variance position in g",
       relative(last.benchmark[0], position * g[0, T - 1]) < 1e-10)

# the statistics are the stated functions of the realized series
r2_def = 1 - (rec.hedge_error[:, :, 0] ** 2).sum(axis=0) / (rec.target[:, 0] ** 2).sum()
sr_def = rec.sdf.mean(axis=0) / rec.sdf.std(axis=0, ddof=1) * np.sqrt(12)
bm_def = rec.benchmark.mean() / rec.benchmark.std(ddof=1) * np.sqrt(12)
report("R2_OOS = 1 - sum (g - ghat)^2 / sum (g - prior mean)^2",
       relative(rec.r2, r2_def) < 1e-12)
report("Sharpe ratios: mean over standard deviation (T - 1), times sqrt(12)",
       relative(rec.sharpe, sr_def) < 1e-12 and abs(rec.benchmark_sharpe - bm_def) < 1e-12)
report("hedging improves with the latent factors that span g",
       rec.r2[1] > rec.r2[0] and rec.r2[1] > 0.8, f"R2_OOS by K: {np.round(rec.r2, 3)}")

# ---- explained variance ----------------------------------------------------------------
shares = spca.eigenvalue_shares(path.eigenvalues)
report("eigenvalue shares sum to 100", abs(shares.sum() - 100) < 1e-12)
pca = spca.pca_eigenvalues(R.T, 5)
report("with N_0 = N the SPCA shares equal the PCA shares",
       relative(shares, spca.eigenvalue_shares(pca)) < 1e-10)

# ---- the per-factor driver -------------------------------------------------------------
result = spca.estimate_factor(R, g, k_max=3, window=window, variance=False)
report("estimate_factor: top decile, full-sample fits, recursive evaluation",
       result.n_select == spca.top_decile(N)
       and relative(result.fits[3].risk_premium,
                    spca.spca_fit(R, g, spca.top_decile(N), 3).risk_premium) < 1e-14
       and len(result.oos.months) == T - window)

print()
print("SPCA matches its definitions." if all(results) else "MISMATCH")
raise SystemExit(0 if all(results) else 1)
