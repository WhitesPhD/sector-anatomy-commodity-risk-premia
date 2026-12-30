"""Latent-factor pricing of the three test-asset constructions with RP-PCA.

Estimates the stochastic discount factor from the test assets of the main sample with the
risk-premium PCA (RP-PCA) of Lettau and Pelger (2020), and computes its in-sample and
out-of-sample pricing diagnostics for each construction. Reads the test assets through
``lib.rppca.load_test_assets`` and the recession months through
``lib.business_cycle.recession_months``. Writes ``Table_signal_strength.tex``, ``Table_sdf_performance.tex``,
``Table_sdf_penalties.tex``, ``Table_sdf_business_cycle.tex`` and ``Table_sdf_out_of_sample.tex`` to
``Latex/TablesNew/``.

Estimator
---------
Let ``X`` be the ``T x N`` matrix of test-asset excess returns, annualized by multiplying the
monthly return by 12 so that intercepts are annualized. RP-PCA takes the eigenvectors of

    Sigma_RP = X'X / T + omega * xbar xbar'                                            (1)

where ``xbar`` is the ``N``-vector of sample means. ``omega = -1`` returns the sample
covariance matrix with divisor ``T`` and so recovers standard PCA; ``omega = 0`` applies PCA to
the uncentered second-moment matrix. Positive ``omega`` overweights the mean, which is what
selects factors that explain cross-sectional differences in average return rather than only
comovement. The baseline is ``omega = 30``.

The loading matrix ``Lambda`` is the first ``K`` eigenvectors, ordered by eigenvalue and
orthonormal (``Lambda'Lambda = I``). Factors are the corresponding portfolios of test assets,
``F = X Lambda``, with each column signed so that its mean is positive.

Normalizations
--------------
* **Scale of X.** Multiplying returns by 12 leaves (1) proportional to itself, so the
  eigenvectors, the cross-sectional R-squared, the Sharpe ratio and the variance shares are
  unchanged. It scales the first-pass intercepts, so ``RMS_alpha`` is annualized; it is
  reported in percent.
* **Scale of Lambda.** Unit-norm eigenvectors rather than the ``Lambda'Lambda / N = I``
  convention of Lettau and Pelger. Every statistic computed here is invariant to it.
* **Rotation of F.** The factors are not orthogonalized before the diagnostics are computed.
  Each of the four statistics is invariant to a nonsingular rotation of the factor span, so
  orthogonalizing would not change them. The tangency weights are ``Sigma_F^{-1} mu_F``, the
  rotation-invariant form, which reduces to ``b_MV,k = mu_k / sigma_k^2`` factor by factor
  when the factors are orthogonal.

Diagnostics, for K = 1 ... 8
----------------------------
First pass, asset by asset, over the whole estimation sample:

    X_nt = alpha_n + F_t psi_n' + eps_nt

* ``RMS_alpha = sqrt(alpha'alpha / N)``, annualized, in percent.
* ``sigma_eps^2 = sum_t Var_n(eps_nt) / sum_t Var_n(X_nt) * 100``, the variance across test
  assets of the first-pass residuals relative to that of returns, each summed over months.
* Cross-sectional ``R^2``: regress the ``N``-vector of average returns on the loadings with an
  intercept, ``R^2 = (rbar' M B (B' M B)^{-1} B' M rbar) / (rbar' M rbar)`` with
  ``M = I - 11'/N``. ``B`` is the RP-PCA loading matrix ``Lambda``.
* ``SR``: annualized Sharpe ratio of the tangency portfolio in the factors,
  ``b_MV = Sigma_F^{-1} mu_F``.

Out-of-sample design
--------------------
* **Recursive, expanding, never rolling.** The first estimation window is the first 120 months
  of the sample. For each month ``t`` from month 121 to the last, RP-PCA is re-estimated on
  every observation strictly before ``t``, and the resulting loadings price month ``t``.
  Nothing from month ``t`` or later enters the estimate that prices it.
* **What is re-estimated each month.** Everything: the eigenvectors ``Lambda``, the factors,
  the first-pass loadings ``beta`` from regressing the training returns on the training
  factors, and the tangency weights ``Sigma_F^{-1} mu_F`` from the training factors.
* **What is held fixed.** Only the test-asset menu, the penalty ``omega = 30``, the number of
  factors ``K``, and the sign convention (positive factor mean). No parameter is carried over
  from the full sample.
* **Pricing error.** ``alpha_t = X_t (I - beta (beta'beta)^{-1} beta')``, the part of month
  ``t``'s realized cross-section orthogonal to the loading space estimated through ``t-1``.
  ``RMS_alpha`` is the root mean square over assets of the time average of ``alpha_t``.
* **Sharpe ratio.** Realized: the month-``t`` return on the tangency portfolio formed at
  ``t-1``, ``X_t Lambda b_MV``, averaged and scaled by its own standard deviation.
* **Cross-sectional R-squared.** With loadings that change every month there is no single
  cross-sectional regression, so the statistic is written in pricing-error form,
  ``1 - abar' M abar / (rbar' M rbar)``, where ``abar`` is the average out-of-sample pricing
  error and ``rbar`` the average out-of-sample return: the share of cross-sectional dispersion
  in average realized returns that the recursively estimated exposures remove. It can go
  negative.

Recession Sharpe ratios under the null
--------------------------------------
In ``Table_sdf_business_cycle.tex`` the tangency weights are held at their full-sample values within
each regime. The run prints ``null_tangency_sharpe``: the average, over ``NULL_DRAWS``
simulated samples, of the annualized in-sample tangency Sharpe ratio of ``BASELINE_K``
independent standard normal factors with zero means, over as many months as there are
recession months. It is the tangency Sharpe ratio that weights re-estimated within the
recession months attain when no factor earns a premium.

Determinism
-----------
The estimator is an eigendecomposition, the estimation windows are fixed, and factor signs
are pinned by requiring a positive mean. The only stochastic step is the null simulation
above, drawn from a generator seeded with ``SEED``.

Run from anywhere::

    python code_package/09_latent_factors.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import tables as tb  # noqa: E402
from lib.business_cycle import recession_months  # noqa: E402
from lib.rppca import (  # noqa: E402
    COLUMNS, CONSTRUCTIONS, GROUPS, HEADER, KMAX, LABELS, MONTHS, PCT, SIGNAL_HEADER, block,
    first_pass, in_sample, load_test_assets, resized, rp_pca, signal_block, signal_caption,
    regime_diagnostics, signal_strength, tangency_sharpe, unexplained_variance_share,
)
from lib.raw_inputs import project_root  # noqa: E402


#: Penalty weights of ``Table_signal_strength.tex`` and ``Table_sdf_performance.tex``. ``-1`` is standard PCA, ``0`` is PCA
#: on the second-moment matrix, ``30`` is the baseline.
OMEGAS = (-1, 0, 20, 30)
BASELINE_OMEGA = 30

#: Penalty weights of ``Table_sdf_penalties.tex``, the diagnostics of ``Table_sdf_performance.tex`` at other penalties.
APPENDIX_OMEGAS = (10, 40, 50)


#: First recursive estimation window, in months.
OOS_WINDOW = 120

SEED = 20260920

#: Latent factors in the baseline SDF.
BASELINE_K = 7

#: Simulated samples for the recession Sharpe ratio under the null.
NULL_DRAWS = 20_000


def null_tangency_sharpe(months: int, k: int, draws: int = NULL_DRAWS,
                         seed: int = SEED) -> float:
    """Mean in-sample tangency Sharpe ratio of ``k`` zero-mean factors over ``months`` months.

    The factors are independent standard normal; the Sharpe ratio is annualized exactly as
    in the tables (``lib.rppca.tangency_sharpe``).
    """
    rng = np.random.default_rng(seed)
    return float(np.mean([tangency_sharpe(rng.standard_normal((months, k)))
                          for _ in range(draws)]))


# -- out of sample -------------------------------------------------------------------------
def out_of_sample_recursive(X: np.ndarray, omega: float, k_max: int = KMAX,
                            window: int = OOS_WINDOW) -> pd.DataFrame:
    """Recursive expanding-window out-of-sample diagnostics.

    Month ``t`` is priced by an RP-PCA estimated on months ``0 ... t-1`` only, for every ``t``
    from ``window`` to the end of the sample. See the module docstring for what is
    re-estimated and what is held fixed.
    """
    T, N = X.shape
    months = range(window, T)
    errors = {k: np.zeros((len(months), N)) for k in range(1, k_max + 1)}
    tangency = np.zeros((len(months), k_max))

    for i, t in enumerate(months):
        train, nxt = X[:t], X[t]
        lam, factors = rp_pca(train, omega, k_max)
        for k in range(1, k_max + 1):
            _, beta, _ = first_pass(train, factors[:, :k])
            projection = beta @ np.linalg.solve(beta.T @ beta, beta.T)
            errors[k][i] = nxt - nxt @ projection
            mu = factors[:, :k].mean(axis=0)
            cov = np.atleast_2d(np.cov(factors[:, :k], rowvar=False))
            tangency[i, k - 1] = nxt @ (lam[:, :k] @ np.linalg.solve(cov, mu))

    realized = X[window:]
    mean_returns = realized.mean(axis=0)
    centering = np.eye(N) - np.ones((N, N)) / N
    total = mean_returns @ centering @ mean_returns

    rows = []
    for k in range(1, k_max + 1):
        mean_error = errors[k].mean(axis=0)
        rows.append({
            "K": k,
            "sigma_eps": unexplained_variance_share(errors[k], realized),
            "rms_alpha": float(np.sqrt((mean_error ** 2).mean()) * PCT),
            "r2": float(1.0 - (mean_error @ centering @ mean_error) / total) * PCT,
            "sr": float(tangency[:, k - 1].mean() / tangency[:, k - 1].std(ddof=1)
                        * np.sqrt(MONTHS)),
        })
    return pd.DataFrame(rows).set_index("K")


# -- tables ------------------------------------------------------------------------------------


def write_table_4(results: Dict[int, Dict[str, pd.DataFrame]], months: int, period: str,
                  n_assets: int, n_chars: int) -> Path:
    caption = (
        "Diagnostics for the stochastic discount factor implied by latent factors extracted "
        "by RP-PCA at penalty weights $\\omega = -1, 0, 20, 30$, where $\\omega = -1$ is "
        "standard PCA and $\\omega = 0$ applies PCA to the second-moment matrix. "
        f"$\\varphi(F_{{1-k}})$ is the SDF spanned by the first $k$ factors, $k = 1, \\ldots, {KMAX}$. "
        "$\\overline{\\sigma}_\\epsilon^2 = \\sum_t \\widehat{\\mathrm{Var}}_n(\\epsilon_{nt}) / "
        "\\sum_t \\widehat{\\mathrm{Var}}_n(X_{nt})$, in percent, is the dispersion across test "
        "assets of the residuals relative to that of returns, summed over months, with "
        "$\\epsilon$ the residual of the "
        "first-pass regression $X_{nt} = \\alpha_n + \\widehat{F}_t \\psi_n^\\top + "
        "\\epsilon_{nt}$. $\\overline{RMS}_\\alpha = \\sqrt{\\widehat{\\alpha}^\\top "
        "\\widehat{\\alpha} / N}$ is the root mean square of the first-pass intercepts, "
        "annualized and in percent. $R^2(\\%)$ is from the cross-sectional regression of "
        "average returns $\\overline{X}_n$ on the estimated factor loadings with an "
        "intercept. SR is the annualized Sharpe ratio of the tangency portfolio "
        "$\\widehat{F}\\widehat{b}_{MV}^\\top$ with $\\widehat{b}_{MV} = "
        "\\widehat{\\Sigma}_F^{-1}\\widehat{\\mu}_F$. Test assets are the "
        f"{n_assets} tercile portfolios formed from the {n_chars} main-sample "
        "characteristics, built separately under each construction and priced by factors "
        f"extracted from the same construction. Sample: {months} months, {period}."
    )
    table = tb.Table(COLUMNS, caption=caption, label="tab:SDF",
                     title="Asset pricing performance.", placement="t!")
    table.group(GROUPS)
    table.header(HEADER)
    table.rule()
    for position, omega in enumerate(OMEGAS):
        if position:
            table.rule()
        block(table, rf"$\omega = {omega}$", results[omega])
    path = tb.tables_dir() / "Table_sdf_performance.tex"
    path.write_text(resized(table.render(script="09_latent_factors.py")))
    return path


def write_table_4_app(results: Dict[int, Dict[str, pd.DataFrame]], months: int, period: str,
                      n_assets: int, n_chars: int) -> Path:
    caption = (
        "Diagnostics for the stochastic discount factor implied by latent factors extracted "
        "by RP-PCA at penalty weights "
        f"$\\omega = {', '.join(str(w) for w in APPENDIX_OMEGAS)}$, for "
        f"$\\varphi(F_{{1-k}})$ with $k = 1, \\ldots, {KMAX}$. The statistics are those of "
        "Table~4 of the main text. Test assets are the "
        f"{n_assets} tercile portfolios formed from the {n_chars} main-sample "
        f"characteristics. Sample: {months} months, {period}."
    )
    table = tb.Table(COLUMNS, caption=caption, label="tab:SDF app",
                     title="SDF pricing performance for different penalty weights.",
                     placement="t!", arraystretch=0.8)
    table.group(GROUPS)
    table.header(HEADER)
    table.rule()
    for position, omega in enumerate(APPENDIX_OMEGAS):
        if position:
            table.rule()
        block(table, rf"$\omega = {omega}$", results[omega])
    path = tb.tables_dir() / "Table_sdf_penalties.tex"
    path.write_text(resized(table.render(script="09_latent_factors.py")))
    return path


def write_table_rec_vs_exp(regimes: Dict[str, Dict[str, pd.DataFrame]], months: int,
                           n_recession: int, period: str, n_assets: int, n_chars: int) -> Path:
    caption = (
        "Diagnostics for the stochastic discount factor implied by latent factors extracted "
        f"by RP-PCA at $\\omega = {BASELINE_OMEGA}$, for $\\varphi(F_{{1-k}})$ with "
        f"$k = 1, \\ldots, {KMAX}$, in expansions (Panel A) and recessions (Panel B). A month "
        "is classified as a recession if the FRED recession indicator USRECD equals one on "
        f"any day of that month ({n_recession} of the {months} months). The factors, their "
        "loadings and the tangency weights $\\widehat{b}_{MV} = "
        "\\widehat{\\Sigma}_F^{-1}\\widehat{\\mu}_F$ are estimated on the full sample and held "
        "fixed; the statistics are evaluated on the months of each regime. "
        "$\\overline{\\sigma}_\\epsilon^2$ and $\\overline{RMS}_\\alpha$ are defined as in "
        "Table~4 of the main text, from first-pass regressions of the test-asset returns on the "
        "factors over the months of the regime. $R^2(\\%)$ is from the cross-sectional "
        "regression of the regime's average returns on the full-sample loadings. SR is the "
        "annualized Sharpe ratio, over the months of the regime, of the tangency portfolio "
        "with the full-sample weights. Test assets are the "
        f"{n_assets} tercile portfolios formed from the {n_chars} main-sample characteristics. "
        f"Sample: {months} months, {period}."
    )
    table = tb.Table(COLUMNS, caption=caption, label="tab:SDF exp",
                     title="SDF pricing performance over the business cycle.", placement="t!")
    for position, (regime, name) in enumerate((("expansion", "Panel A: Expansions"),
                                               ("recession", "Panel B: Recessions"))):
        if position:
            table.rule()
        table.panel(name)
        table.group(GROUPS)
        table.header(HEADER)
        table.rule()
        block(table, rf"$\omega = {BASELINE_OMEGA}$", regimes[regime])
    path = tb.tables_dir() / "Table_sdf_business_cycle.tex"
    path.write_text(resized(table.render(script="09_latent_factors.py")))
    return path


def write_table_6(in_sample_results: Dict[str, pd.DataFrame],
                  oos_results: Dict[str, pd.DataFrame], months: int, period: str, oos_months: int,
                  n_assets: int, n_chars: int) -> Path:
    caption = (
        "In-sample and out-of-sample diagnostics for the stochastic discount factor at the "
        f"baseline penalty $\\omega = {BASELINE_OMEGA}$, for $\\varphi(F_{{1-k}})$ with "
        f"$k = 1, \\ldots, {KMAX}$. Panel A estimates RP-PCA once on the full sample. Panel B "
        f"is recursive: the first estimation window is {OOS_WINDOW} months, and for each "
        "subsequent month the loadings, factors and tangency weights are re-estimated on every "
        "observation before that month and used to price it, so that no parameter pricing a "
        f"month is estimated using it. Panel B covers {oos_months} months. Columns are as in "
        "Table~4 of the main text; in Panel B, $\\overline{\\sigma}_\\epsilon^2$ and "
        "$\\overline{RMS}_\\alpha$ are computed from the out-of-sample pricing errors and SR "
        "is the realized out-of-sample Sharpe ratio of the tangency portfolio. Test assets are "
        f"the {n_assets} tercile portfolios formed from the "
        f"{n_chars} main-sample characteristics. Sample: {months} months, {period}."
    )
    table = tb.Table(COLUMNS, caption=caption, label="tab:SDF OOS",
                     title="SDF out-of-sample results.", placement="t!")
    table.group(GROUPS)
    table.header(HEADER)
    table.rule()
    table.panel("Panel A: In-sample pricing performance")
    block(table, rf"$\omega = {BASELINE_OMEGA}$", in_sample_results)
    table.rule()
    table.panel("Panel B: Out-of-sample pricing performance")
    block(table, rf"$\omega = {BASELINE_OMEGA}$", oos_results)
    path = tb.tables_dir() / "Table_sdf_out_of_sample.tex"
    path.write_text(resized(table.render(script="09_latent_factors.py")))
    return path


def write_table_3(results: Dict[int, Dict[str, pd.DataFrame]], months: int, period: str,
                  lags: int,
                  n_assets: int, n_chars: int) -> Path:
    caption = (
        "Eigenvalues and factor statistics of the latent factors extracted by PCA "
        "($\\omega = -1$) and RP-PCA ($\\omega = 0, 20, 30$), for the eight largest "
        "eigenvalues. " + signal_caption(str(lags)) + " Test assets are the "
        f"{n_assets} tercile portfolios formed from the {n_chars} main-sample "
        f"characteristics. Sample: {months} months, {period}."
    )
    table = tb.Table(COLUMNS, caption=caption, label="tab:signal strength",
                     title="Latent factors diagnostics.", placement="t!")
    table.group(GROUPS)
    table.header(SIGNAL_HEADER)
    table.rule()
    for position, omega in enumerate(OMEGAS):
        if position:
            table.rule()
        signal_block(table, rf"$\omega = {omega}$", results[omega])
    path = tb.tables_dir() / "Table_signal_strength.tex"
    path.write_text(resized(table.render(script="09_latent_factors.py")))
    return path


# -- reporting ---------------------------------------------------------------------------------
def _print_frame(title: str, results: Dict[str, pd.DataFrame], column: str, dp: int = 2) -> None:
    print(f"\n  {title}")
    print(f"    {'K':>2s}" + "".join(f"{LABELS[c]:>18s}" for c in CONSTRUCTIONS))
    for k in range(1, KMAX + 1):
        print(f"    {k:2d}" + "".join(f"{results[c].loc[k, column]:18.{dp}f}"
                                      for c in CONSTRUCTIONS))


def main() -> int:
    np.random.seed(SEED)
    assets, names, index = load_test_assets()
    n_assets = assets[CONSTRUCTIONS[0]].shape[1]
    months = len(index)
    period = f"{index[0]:%B %Y} to {index[-1]:%B %Y}"

    print(f"{len(names)} main-sample characteristics, {n_assets} test assets per construction")
    print(f"{months} complete months, {index[0]:%Y-%m} to {index[-1]:%Y-%m}")
    print(f"returns scaled by {MONTHS} so that intercepts are annualized; "
          f"percent scaling applied at output")

    X = {c: assets[c].to_numpy() * MONTHS for c in CONSTRUCTIONS}

    # ---- Table_signal_strength.tex ----------------------------------------------------------------------
    lags = int(np.floor(4 * (months / 100) ** (2 / 9)))
    strength = {omega: {c: signal_strength(X[c], omega, lags=lags) for c in CONSTRUCTIONS}
                for omega in OMEGAS}
    path_3 = write_table_3(strength, months, period, lags, n_assets, len(names))
    print(f"\nwrote {path_3.relative_to(project_root())}")
    print("  first normalized eigenvalue, Sigma_F_PCA at omega = -1 / Sigma_F_RP at omega = 30: "
          + ", ".join(f"{LABELS[c]} {strength[-1][c].loc[1, 'eig_pca']:.1f} / "
                      f"{strength[BASELINE_OMEGA][c].loc[1, 'eig_rp']:.1f}" for c in CONSTRUCTIONS))
    print("  factor means significant at 5%, of 8: " + "; ".join(
        f"omega = {omega}: " + ", ".join(
            f"{LABELS[c]} {int((strength[omega][c]['p'].iloc[:8] < 0.05).sum())}"
            for c in CONSTRUCTIONS) for omega in OMEGAS))

    # ---- Table_sdf_performance.tex and Table_sdf_penalties.tex --------------------------------------------------
    results = {omega: {c: in_sample(X[c], omega) for c in CONSTRUCTIONS} for omega in OMEGAS}
    path_4 = write_table_4(results, months, period, n_assets, len(names))
    appendix = {omega: {c: in_sample(X[c], omega) for c in CONSTRUCTIONS}
                for omega in APPENDIX_OMEGAS}
    path_4_app = write_table_4_app(appendix, months, period, n_assets, len(names))
    print(f"wrote {path_4_app.relative_to(project_root())}")
    print(f"\nwrote {path_4.relative_to(project_root())}")

    print("\nTable_4.tex --- cross-sectional R-squared (%), by penalty weight")
    for omega in OMEGAS:
        _print_frame(f"omega = {omega}", results[omega], "r2")

    # ---- Table_sdf_business_cycle.tex ------------------------------------------------------------
    recession = index.to_period("M").isin(recession_months())
    regimes = {
        "expansion": {c: regime_diagnostics(X[c], BASELINE_OMEGA, ~recession)
                      for c in CONSTRUCTIONS},
        "recession": {c: regime_diagnostics(X[c], BASELINE_OMEGA, recession)
                      for c in CONSTRUCTIONS},
    }
    path_cycle = write_table_rec_vs_exp(regimes, months, int(recession.sum()), period,
                                        n_assets, len(names))
    print(f"\nwrote {path_cycle.relative_to(project_root())}")
    print(f"  {int(recession.sum())} recession months of {months}")
    print(f"  null: mean in-sample tangency Sharpe ratio of {BASELINE_K} zero-mean factors "
          f"over {int(recession.sum())} months, {NULL_DRAWS:,} draws: "
          f"{null_tangency_sharpe(int(recession.sum()), BASELINE_K):.2f}")
    for regime in ("expansion", "recession"):
        for column in ("r2", "sr"):
            _print_frame(f"{regime}, {column}", regimes[regime], column)

    # ---- Table_sdf_out_of_sample.tex -------------------------------------------------------------------
    print(f"\nestimating recursive out-of-sample, window {OOS_WINDOW}, "
          f"{months - OOS_WINDOW} months priced")
    oos = {c: out_of_sample_recursive(X[c], BASELINE_OMEGA) for c in CONSTRUCTIONS}

    path_6 = write_table_6(results[BASELINE_OMEGA], oos, months, period, months - OOS_WINDOW,
                           n_assets, len(names))
    print(f"wrote {path_6.relative_to(project_root())}")

    _print_frame("Table_sdf_out_of_sample.tex --- recursive out-of-sample R-squared (%)", oos, "r2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
