"""Risk-premium PCA: the estimator, its diagnostics and the test-asset loader.

Used by ``09_latent_factors.py`` (``Table_signal_strength.tex``, ``Table_sdf_performance.tex``, ``Table_sdf_penalties.tex``,
``Table_sdf_business_cycle.tex`` and ``Table_sdf_out_of_sample.tex``), by ``15_alternative_samples.py``
(``Table_sdf_recent_sample.tex`` and ``Table_sdf_extended_sample.tex``) and by other scripts that need the same
estimator or test assets. The estimator, the normalizations and the statistics are documented
in the docstring of ``09_latent_factors.py``.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .raw_inputs import project_root
from . import tables as tb

PANEL = "commodity_panel.h5"

CONSTRUCTIONS = ("unadjusted", "sector_wide", "sector_adjusted")

LABELS = {"unadjusted": "Unadjusted", "sector_wide": "Sector-wide",
          "sector_adjusted": "Sector-adjusted"}

#: Largest factor count in the SDF diagnostics, ``K = 1 ... KMAX``.
KMAX = 8

#: Months annualization and the percent scaling applied to intercepts.
MONTHS = 12

PCT = 100


#: Factors in the signal-strength diagnostics: the number the tables display, which is also
#: the model whose residuals define the idiosyncratic variance.
SIGNAL_FACTORS = 8

#: Small counts spelled out in caption prose.
_WORDS = {6: "six", 8: "eight", 12: "twelve"}



# -- estimator and in-sample diagnostics -----------------------------------------------
def rp_pca(X: np.ndarray, omega: float, k_max: int) -> Tuple[np.ndarray, np.ndarray]:
    """Loadings and factors from the RP-PCA of ``X``.

    ``X`` is ``T x N``. Returns ``Lambda`` (``N x k_max``, orthonormal columns ordered by
    eigenvalue) and ``F = X Lambda`` (``T x k_max``), each factor signed to have a positive
    mean so that the tangency weights and the reported loadings are reproducible.
    """
    T = X.shape[0]
    xbar = X.mean(axis=0)
    sigma = X.T @ X / T + omega * np.outer(xbar, xbar)
    sigma = (sigma + sigma.T) / 2.0
    values, vectors = np.linalg.eigh(sigma)
    lam = vectors[:, ::-1][:, :k_max]
    factors = X @ lam
    signs = np.sign(factors.mean(axis=0))
    signs[signs == 0] = 1.0
    return lam * signs, factors * signs


def first_pass(X: np.ndarray, F: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OLS of every asset on a constant and the factors.

    Returns the intercepts (``N``), the loadings ``psi`` (``N x k``) and the residuals
    (``T x N``).
    """
    design = np.column_stack([np.ones(len(X)), F])
    coef = np.linalg.lstsq(design, X, rcond=None)[0]
    return coef[0], coef[1:].T, X - design @ coef


def cross_sectional_r2(mean_returns: np.ndarray, loadings: np.ndarray) -> float:
    """R-squared of average returns on loadings, cross-sectionally, with an intercept.

    The tables pass the RP-PCA loading matrix ``Lambda`` as ``loadings``.
    """
    n = len(mean_returns)
    centering = np.eye(n) - np.ones((n, n)) / n
    centered = centering @ loadings
    y = centering @ mean_returns
    explained = y @ centered @ np.linalg.solve(centered.T @ centered, centered.T @ y)
    total = y @ y
    return float(explained / total) if total > 0 else 0.0


def tangency_sharpe(F: np.ndarray) -> float:
    """Annualized Sharpe ratio of the tangency portfolio in the factors."""
    mu = F.mean(axis=0)
    cov = np.atleast_2d(np.cov(F, rowvar=False))
    sdf = F @ np.linalg.solve(cov, mu)
    return float(sdf.mean() / sdf.std(ddof=1) * np.sqrt(MONTHS))


def unexplained_variance_share(residuals: np.ndarray, X: np.ndarray) -> float:
    """``sigma_eps^2`` of the tables, in percent.

    ``sum_t Var_n(eps_nt) / sum_t Var_n(X_nt)``: in each month, the variance across test
    assets of the residuals and of the returns (divisor ``N - 1``), each summed over months.
    ``residuals`` and ``X`` are ``T x N``.
    """
    return float(residuals.var(axis=1, ddof=1).sum() / X.var(axis=1, ddof=1).sum() * PCT)


def in_sample(X: np.ndarray, omega: float, k_max: int = KMAX) -> pd.DataFrame:
    """Every in-sample diagnostic, one row per factor count."""
    lam, factors = rp_pca(X, omega, k_max)
    mean_returns = X.mean(axis=0)
    rows = []
    for k in range(1, k_max + 1):
        alpha, _, residuals = first_pass(X, factors[:, :k])
        rows.append({
            "K": k,
            "sigma_eps": unexplained_variance_share(residuals, X),
            "rms_alpha": float(np.sqrt((alpha ** 2).mean()) * PCT),
            "r2": cross_sectional_r2(mean_returns, lam[:, :k]) * PCT,
            "sr": tangency_sharpe(factors[:, :k]),
        })
    return pd.DataFrame(rows).set_index("K")


def regime_diagnostics(X: np.ndarray, omega: float, in_regime: np.ndarray,
                       k_max: int = KMAX) -> pd.DataFrame:
    """The diagnostics of ``in_sample`` evaluated on the months of one regime.

    The factors, their loadings and the tangency weights ``Sigma_F^{-1} mu_F`` are estimated
    on the full sample and held fixed; only the evaluation is restricted to the months where
    ``in_regime`` is true. ``sigma_eps`` and ``rms_alpha`` come from the first-pass
    regressions of the regime's returns on the regime's factor realizations; ``r2`` is the
    cross-sectional R-squared of the regime's average returns on the full-sample loadings;
    ``sr`` is the annualized Sharpe ratio, over the regime's months, of the tangency portfolio
    formed with the full-sample weights.
    """
    lam, factors = rp_pca(X, omega, k_max)
    X_regime, F_regime = X[in_regime], factors[in_regime]
    mean_returns = X_regime.mean(axis=0)
    rows = []
    for k in range(1, k_max + 1):
        alpha, _, residuals = first_pass(X_regime, F_regime[:, :k])
        cov = np.atleast_2d(np.cov(factors[:, :k], rowvar=False))
        weights = np.linalg.solve(cov, factors[:, :k].mean(axis=0))
        sdf = F_regime[:, :k] @ weights
        rows.append({
            "K": k,
            "sigma_eps": unexplained_variance_share(residuals, X_regime),
            "rms_alpha": float(np.sqrt((alpha ** 2).mean()) * PCT),
            "r2": cross_sectional_r2(mean_returns, lam[:, :k]) * PCT,
            "sr": float(sdf.mean() / sdf.std(ddof=1) * np.sqrt(MONTHS)),
        })
    return pd.DataFrame(rows).set_index("K")


def orthogonalize(F: np.ndarray) -> np.ndarray:
    """Sequentially orthogonalized factors, each with its mean kept and signed positive.

    Factor ``k`` is replaced by its residual from a regression, with an intercept, on factors
    ``1 ... k-1``, plus that intercept, so the first factor is unchanged and the others are
    uncorrelated with every factor before them (Gram-Schmidt). ``signal_strength`` computes
    its per-factor Sharpe ratios and means from these factors.
    """
    T, K = F.shape
    Z = F.copy()
    for k in range(1, K):
        design = np.column_stack([np.ones(T), F[:, :k]])
        coef = np.linalg.lstsq(design, F[:, k], rcond=None)[0]
        Z[:, k] = F[:, k] - F[:, :k] @ coef[1:]
    return Z * np.where(Z.mean(axis=0) < 0, -1.0, 1.0)


def signal_strength(X: np.ndarray, omega: float, n_factors: int = SIGNAL_FACTORS,
                    lags: int | None = None) -> pd.DataFrame:
    """Normalized eigenvalues and orthogonalized factor statistics, as in ``Table_signal_strength.tex``.

    The eigenvalues of the common-component covariance are normalized by the average
    idiosyncratic variance ``sigma_e^2 = (1/N) sum_i sigma_e,i^2``, which makes them
    signal-to-noise ratios. The RP-PCA objective is an average over the ``N x T`` panel, so
    the eigenvalues are those of ``(1/N) Lambda Sigma_F Lambda'``; equivalently, the unscaled
    eigenvalue is divided by the *sum* of the residual variances. Without the ``1/N`` the
    ratio grows with the number of test assets and is not comparable across samples. Two
    matrices are reported, both from the RP-PCA factors extracted at ``omega``:

    * ``Sigma_F_PCA``: ``Lambda Sigma_F Lambda'``, the variance signal;
    * ``Sigma_F_RP``: ``Lambda (Sigma_F + (1 + omega) mu_F mu_F') Lambda'``, the signal in the
      RP-PCA objective, which reduces to the first at ``omega = -1``.

    With orthonormal loadings the nonzero eigenvalues of these ``N x N`` matrices are those
    of the ``K x K`` matrices inside them, which is how they are computed. ``Sigma_F`` is the
    sample covariance of the factors (divisor ``T - 1``).

    ``sigma_e,i^2`` is the variance (divisor ``T``) of the residual from the time-series
    regression of test asset ``i`` on a constant and the ``n_factors`` factors, in the same
    month.

    The factor statistics are for the orthogonalized factors (``orthogonalize``): annualized
    Sharpe ratio (standard deviation with divisor ``T``), annualized mean in percent, and
    the two-sided p-value of the mean from a Newey-West t-statistic with Bartlett weights at
    ``lags`` (default ``floor(4 (T/100)^(2/9))``), referred to ``t(T-1)``.

    ``X`` is ``T x N``, annualized (monthly returns times 12). Returns one row per factor.
    """
    T, N = X.shape
    lags = int(np.floor(4 * (T / 100) ** (2 / 9))) if lags is None else lags
    _, F = rp_pca(X, omega, n_factors)
    Z = orthogonalize(F)

    cov = np.cov(F, rowvar=False)
    mu = F.mean(axis=0)
    eig_pca = np.sort(np.linalg.eigvalsh(cov))[::-1]
    eig_rp = np.sort(np.linalg.eigvalsh(cov + (1 + omega) * np.outer(mu, mu)))[::-1]

    design = np.column_stack([np.ones(T), F])
    coef = np.linalg.lstsq(design, X, rcond=None)[0]
    idio = np.var(X - design @ coef, axis=0).mean()

    mean = Z.mean(axis=0)
    demeaned = Z - mean
    long_run = (demeaned ** 2).sum(axis=0)
    for lag in range(1, lags + 1):
        long_run += 2 * (1 - lag / (lags + 1)) * (demeaned[lag:] * demeaned[:-lag]).sum(axis=0)
    t_stat = mean / np.sqrt(long_run / T ** 2)
    p_value = 2 * stats.t.cdf(-np.abs(t_stat), T - 1)

    return pd.DataFrame({
        "eig_pca": eig_pca / N / idio,
        "eig_rp": eig_rp / N / idio,
        "sr": mean / Z.std(axis=0) * np.sqrt(MONTHS),
        "mu": mean * PCT,
        "p": p_value,
    }, index=pd.RangeIndex(1, n_factors + 1, name="factor"))


# -- data -----------------------------------------------------------------------------
def load_test_assets(
    sample: str = "main",
) -> Tuple[Dict[str, pd.DataFrame], List[str], pd.DatetimeIndex]:
    """The three sets of tercile portfolios for one sample, on one grid of complete months.

    ``sample`` is ``"main"``, ``"extended"`` or ``"recent"``. Its window and its
    characteristics are read from the panel (``/meta/sample`` and ``/meta/membership``, both
    written by ``02_build_characteristics.py``), so the three samples are defined in one place.

    A characteristic contributes three columns, ``P1`` to ``P3``. The three constructions are
    aligned to the same months so that the columns of the three matrices refer to the same
    cross-section, which is what makes the R-squared columns comparable. RP-PCA needs a
    balanced panel, so any month in which a test asset has no return is dropped; the months
    kept are returned as the index.
    """
    path = project_root() / "Data" / PANEL
    with pd.HDFStore(path, "r") as store:
        windows = store.select("/meta/sample").set_index("sample")
        members = store.select("/meta/membership").astype(bool)
        first, last = windows.loc[sample, "start"], windows.loc[sample, "end"]
        names = [n for n in members.index[members[sample]]]
        legs = {c: {k: store.select(f"/test_assets/{c}_P{k}").loc[first:last]
                    for k in (1, 2, 3)} for c in CONSTRUCTIONS}

    assets = {}
    for c in CONSTRUCTIONS:
        frame = pd.concat({f"P{k}": legs[c][k][names] for k in (1, 2, 3)}, axis=1)
        frame.columns = [f"{name}_{leg}" for leg, name in frame.columns]
        assets[c] = frame.sort_index(axis=1)

    index = assets[CONSTRUCTIONS[0]].index
    for c in CONSTRUCTIONS:
        index = index.intersection(assets[c].dropna().index)
    return {c: assets[c].loc[index] for c in CONSTRUCTIONS}, names, index


# -- table layout shared by the SDF-diagnostics tables ---------------------------------
STATS = [r"$\overline{\sigma}_\epsilon^2$", r"$\overline{RMS}_{\alpha}$",
          r"$R^2(\%)$", "SR"]

#: Two stub columns, then four statistics per construction with a blank spacer between them.
COLUMNS = "ll|rrrr|rrrrr|rrrrr"

GROUPS = [("", 2), (LABELS["unadjusted"], 4), (LABELS["sector_wide"], 5),
           (LABELS["sector_adjusted"], 5)]

HEADER = ["RP weight", "SDF"] + STATS + [""] + STATS + [""] + STATS



def sdf_label(k: int) -> str:
    return r"$\varphi(F_{1})$" if k == 1 else rf"$\varphi(F_{{1-{k}}})$"


def block(table: tb.Table, stub: str, results: Dict[str, pd.DataFrame]) -> None:
    """One ``K = 1 ... 8`` block of rows, the three constructions side by side."""
    for k in range(1, KMAX + 1):
        cells = [stub if k == 1 else "", sdf_label(k)]
        for position, c in enumerate(CONSTRUCTIONS):
            if position:
                cells.append("")
            row = results[c].loc[k]
            cells += [tb.num(row["sigma_eps"]), tb.num(row["rms_alpha"]),
                      tb.num(row["r2"]), tb.num(row["sr"])]
        table.raw_row(cells)


#: Tables with sixteen columns are set at the width of the text block.
resized = tb.resized



#: Column headings of the signal-strength rows (``Table_signal_strength.tex`` and the second panel of
#: ``Table_sdf_recent_sample.tex`` and ``Table_sdf_extended_sample.tex``), laid out in the same sixteen columns
#: as the SDF diagnostics.
SIGNAL_STATS = [r"$\Sigma^F_{PCA}$", r"$\Sigma^F_{RP}$", r"$\text{SR}_k$", r"$\mu_{F,k}$"]
SIGNAL_HEADER = ["RP weight", "Eigenvalue"] + SIGNAL_STATS + [""] + SIGNAL_STATS + [""] + SIGNAL_STATS
#: Rows shown per penalty weight.
SIGNAL_ROWS = 8
#: A factor mean is set in bold when its two-sided p-value is below this.
SIGNAL_LEVEL = 0.05


def signal_block(table: tb.Table, stub: str, results: Dict[str, pd.DataFrame]) -> None:
    """One block of eight factors, the three constructions side by side."""
    for k in range(1, SIGNAL_ROWS + 1):
        cells = [stub if k == 1 else "", rf"$\nu_{{{k}}}$"]
        for position, c in enumerate(CONSTRUCTIONS):
            if position:
                cells.append("")
            row = results[c].loc[k]
            mean = tb.num(row["mu"])
            cells += [tb.num(row["eig_pca"]), tb.num(row["eig_rp"]), tb.num(row["sr"]),
                      rf"\textbf{{{mean}}}" if row["p"] < SIGNAL_LEVEL else mean]
        table.raw_row(cells)


def signal_caption(lags: str) -> str:
    """Definitions shared by every table that reports the signal-strength rows."""
    return (
        "$\\Sigma^F_{PCA} = \\Lambda\\Sigma_F\\Lambda^\\top$ and $\\Sigma^F_{RP} = "
        "\\Lambda\\left(\\Sigma_F + (1+\\omega)\\mu_F\\mu_F^\\top\\right)\\Lambda^\\top$, where "
        "$\\Lambda$ are the RP-PCA loadings and $\\mu_F$ and $\\Sigma_F$ the mean and covariance "
        "of the factors; the two coincide at $\\omega = -1$. The eigenvalues of "
        "$N^{-1}\\Sigma^F_{PCA}$ and "
        "$N^{-1}\\Sigma^F_{RP}$ are normalized by the average idiosyncratic variance "
        "$\\overline{\\sigma}_e^2 = N^{-1}\\sum_{i=1}^N \\sigma_{e,i}^2$, and are therefore "
        "signal-to-noise ratios; $\\sigma_{e,i}^2$ is the variance of the residual from the "
        "time-series regression of test asset $i$ on a constant and the "
        f"{_WORDS.get(SIGNAL_FACTORS, SIGNAL_FACTORS)} factors. $\\text{{SR}}_k$ and "
        "$\\mu_{F,k}$ are the annualized Sharpe ratio and the annualized mean, in percent, of "
        "the $k$th factor after sequential orthogonalization on factors $1, \\ldots, k-1$; the "
        "mean is in \\textbf{bold} when it is significant at the 5\\% level, with Newey--West "
        f"standard errors at {lags} lags."
    )
