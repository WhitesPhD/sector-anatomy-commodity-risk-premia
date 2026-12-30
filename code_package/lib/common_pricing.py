"""Pricing one cross-section of test assets with RP-PCA factors extracted from another.

Used for ``Table_common_test_assets.tex`` (``10_descriptive_tables.py``), where factors extracted
from the sector-wide and sector-adjusted tercile portfolios price the unadjusted ones, and for
the same exercise on a subset of characteristics (``07_effective_dimension.py``).

Unlike ``lib.rppca``, the factors are extracted one ``k`` at a time and the second-pass
regression uses the extraction panel's loadings, demeaned across assets.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

__all__ = ["rp_pca", "price"]


def _gram_schmidt(factors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Sequentially orthogonalize columns and orient each to a positive mean.

    Returns ``(Z, H)`` with ``Z = factors @ H``. Each column of ``Z`` is the corresponding
    column of ``factors`` with the fitted values of a regression on the preceding columns
    removed, the intercept retained, so the factor means are not destroyed; the accompanying
    rotation lets the loadings be rotated to match, leaving ``loadings @ Z'`` unchanged.
    """
    n_obs, k = factors.shape
    rotation = np.eye(k)
    out = np.zeros((n_obs, k))
    out[:, 0] = factors[:, 0]
    ones = np.ones((n_obs, 1))
    for j in range(k - 1):
        design = np.hstack([ones, factors[:, : j + 1]])
        coefficients = np.linalg.solve(design.T @ design, design.T @ factors[:, j + 1])
        out[:, j + 1] = factors[:, j + 1] - factors[:, : j + 1] @ coefficients[1:]
        rotation[j + 1, : j + 1] = -coefficients[1:]
    flip = np.where(out.mean(axis=0) < 0, -1.0, 1.0)
    return out * flip, (rotation * flip[:, None]).T


def rp_pca(returns: np.ndarray, omega: float, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Risk-premium PCA of Lettau and Pelger (2020), ``k`` factors.

    ``returns`` is months by assets. Factors are the leading eigenvectors of
    ``X'X/T + omega * mean(X)'mean(X)``, which overweights the cross-section of mean returns
    relative to ordinary PCA, and are then orthogonalized in order. Returns ``(F, psi)`` with
    ``F`` months by ``k`` and ``psi`` assets by ``k``.

    The factor set at ``k`` is not the first ``k`` columns of the factor set at ``k + 1``:
    the loadings are rotated by an inverse triangular matrix whose entries depend on every
    factor extracted, so each ``k`` is extracted separately.
    """
    n_obs, n_assets = returns.shape
    panel = returns.T
    mean = panel.mean(axis=1, keepdims=True)
    second_moment = (panel @ panel.T) / n_obs + omega * (mean @ mean.T)
    values, vectors = np.linalg.eig(second_moment)
    vectors = np.real(vectors[:, np.argsort(np.real(values))])

    loadings = vectors[:, n_assets - k:]
    factors = loadings.T @ panel
    loadings = np.fliplr(loadings)
    factors = np.flipud(factors)
    if k > 1:
        orthogonal, rotation = _gram_schmidt(factors.T)
        factors = orthogonal.T
        loadings = np.linalg.solve(rotation, loadings.T).T
        flip = np.where(factors.mean(axis=1) < 0, -1.0, 1.0)
        factors, loadings = factors * flip[:, None], loadings * flip[None, :]
    return factors.T, loadings


def price(test_assets: np.ndarray, factors: np.ndarray,
          loadings: np.ndarray) -> Dict[str, float]:
    """Price one cross-section with a factor set extracted from another.

    ``RMS_alpha`` is the root-mean-square intercept of the first-pass time-series
    regressions of each test asset on the factors. ``R2`` is the cross-sectional fit of the
    second-pass regression of mean test-asset returns on the extraction panel's loadings,
    with no intercept and both sides demeaned across assets.
    """
    n_obs, n_assets = test_assets.shape
    factors, loadings = factors.copy(), loadings.copy()
    flip = np.where(factors.mean(axis=0) < 0, -1.0, 1.0)
    factors, loadings = factors * flip, loadings * flip

    design = np.column_stack([np.ones(n_obs), factors])
    alpha = np.linalg.lstsq(design, test_assets, rcond=None)[0][0]

    mean = test_assets.mean(axis=0)
    centering = np.eye(n_assets) - np.ones((n_assets, n_assets)) / n_assets
    centered = centering @ loadings
    fitted = mean @ centering @ centered @ np.linalg.solve(
        centered.T @ centered, centered.T @ centering @ mean)
    total = float(mean @ centering @ mean)
    return {"rms_alpha": float(np.sqrt(alpha @ alpha / n_assets)),
            "r2": float(fitted) / total}
