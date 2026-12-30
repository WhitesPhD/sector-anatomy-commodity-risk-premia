"""Tercile sorts and high-minus-low portfolios.

Each month commodities are sorted into terciles on the lagged signal and held with equal
weight. The signal formed at month ``t-1`` is applied to returns at ``t``, so no portfolio
uses information from the month it is held.

Ties
----
Commodities carrying the same signal value are assigned to the same tercile. The sector-wide
leg requires this: every commodity in a sector shares its sector's average, so the signal
takes one value per sector. Splitting such a block would decide tercile membership by the
order of columns in the panel rather than by the signal.

Tercile boundaries are therefore placed between blocks of equal signal values, at the
positions closest to the equal-sized thirds. Where every value is distinct, this reduces to
the usual equal-sized terciles.

Tied boundary placements
------------------------
Two placements can be equally close to the equal-sized thirds, and the rule above does not by
itself say which to take. Ties are broken on the size of the middle tercile, and then on the
imbalance between the outer two. Both keys are unchanged when the cross-section is reversed,
so sorting a signal and sorting its negation give mirror-image terciles and the high-minus-low
series of a characteristic is the exact negation of the series obtained under the opposite
sign. That equivariance is verified over the whole panel in ``tests/test_portfolios.py``.

In the sector-wide leg the terciles are blocks of whole sectors, so their sizes vary from month
to month.

Linear weights
--------------
``linear_weights`` and ``linear_returns`` build a complementary construction in which the
unadjusted portfolio is the exact sum of its two components. Each month the signed
characteristic is rank-standardized, ``z = rank/(N+1) - 0.5``, and ``z`` itself is split into
its sector mean ``S`` and the deviation ``v = z - S``. Every commodity is held in proportion
to its value,

    w = z / c,   w_SW = S / c,   w_SA = v / c,   c = sum_i |z_i| / 2,

with the same ``c`` for all three, so ``w = w_SW + w_SA`` commodity by commodity and the
unadjusted return is the sum of the other two. Two choices keep that identity. The components
are taken from the ranked signal and are not ranked again, since ranking them separately is
not additive. And the three share one scaling constant, since scaling each by its own gross
exposure rescales the two components by different factors. Each portfolio is dollar-neutral:
``z`` is demeaned, and the sector means and the deviations from them each sum to zero across
commodities.

Unlike the tercile portfolios, whose components are formed from the characteristic on its own
scale (``lib.decomposition``), the linear-weight components are formed from the ranked
signal: a weight linear in the raw characteristic would be set by its most extreme values.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import yaml

__all__ = ["load_signs", "tercile_ranks", "tercile_returns", "high_minus_low",
           "linear_weights", "linear_returns"]

MIN_ASSETS = 10
N_TERCILES = 3


def load_signs() -> Dict[str, float]:
    """Characteristic to its orientation, from ``config/characteristic_signs.yaml``.

    The sign multiplies the signal before sorting, so that the high tercile holds the leg the
    characteristic's source study predicts earns more. It is a property of the characteristic
    and the same value applies to all three constructions.
    """
    path = Path(__file__).resolve().parents[1] / "config" / "characteristic_signs.yaml"
    with open(path) as handle:
        cfg = yaml.full_load(handle)
    return {name: float(entry["sign"]) for name, entry in cfg.items()}


def _assign_row(values: np.ndarray, n_terciles: int) -> np.ndarray:
    """Tercile labels 1..n for one month, keeping equal values together."""
    order = np.argsort(values, kind="mergesort")
    ordered = values[order]
    # block boundaries: cumulative counts of distinct values
    edges = [0] + [i + 1 for i in range(len(ordered) - 1) if ordered[i + 1] != ordered[i]]
    edges.append(len(ordered))
    n = len(ordered)

    targets = [n * k / n_terciles for k in range(1, n_terciles)]
    interior = edges[1:-1]
    if len(interior) < n_terciles - 1:
        # Fewer distinct values than terciles, so some tercile must stay empty. The blocks are
        # spread over the extremes rather than packed from the bottom, which keeps the labels
        # mirror-symmetric and leaves the high-minus-low portfolio defined: two distinct
        # values give the lowest and highest terciles, not the lowest two.
        n_blocks = len(edges) - 1
        labels_ordered = np.empty(n, dtype=float)
        for b, (start, stop) in enumerate(zip(edges[:-1], edges[1:])):
            position = 0.5 if n_blocks == 1 else b / (n_blocks - 1)
            labels_ordered[start:stop] = round(1 + position * (n_terciles - 1))
        out = np.empty(n, dtype=float)
        out[order] = labels_ordered
        return out
    else:
        pairs = [(i, j) for a, i in enumerate(interior) for j in interior[a + 1:]]
        cost = {p: (p[0] - targets[0]) ** 2 + (p[1] - targets[1]) ** 2 for p in pairs}
        best = min(cost.values())
        tied = [p for p in pairs if cost[p] <= best + 1e-9]
        # Ties are broken on two keys that are unchanged when the cross-section is reversed,
        # so that sorting a signal and sorting its negation give mirror-image terciles: take
        # the larger middle tercile first, then the smaller imbalance between the outer two.
        tied.sort(key=lambda p: (-(p[1] - p[0]), abs(p[0] - (n - p[1]))))
        cuts = list(tied[0])

    labels_ordered = np.ones(n, dtype=float)
    for c in cuts:
        labels_ordered[c:] += 1
    out = np.empty(n, dtype=float)
    out[order] = labels_ordered
    return out


def tercile_ranks(
    signal: pd.DataFrame,
    n_terciles: int = N_TERCILES,
    min_assets: int = MIN_ASSETS,
) -> pd.DataFrame:
    """Tercile membership, 1 for the lowest signal through ``n_terciles`` for the highest.

    Months with fewer than ``min_assets`` available commodities are left unassigned, since
    a cross-section that small cannot support a meaningful sort.
    """
    values = signal.to_numpy(dtype=float)
    out = np.full(values.shape, np.nan)
    for i, row in enumerate(values):
        available = ~np.isnan(row)
        if available.sum() < min_assets:
            continue
        out[i, available] = _assign_row(row[available], n_terciles)
    return pd.DataFrame(out, index=signal.index, columns=signal.columns)


def tercile_returns(
    returns: pd.DataFrame,
    ranks: pd.DataFrame,
    lag: int = 1,
) -> dict:
    """Equal-weighted return of each tercile, holding the signal from ``lag`` months earlier."""
    held = ranks.shift(lag).reindex(returns.index)
    labels = sorted(int(x) for x in pd.unique(ranks.values.ravel()) if pd.notna(x))
    out = {}
    for k in labels:
        member = held.eq(float(k))
        out[f"P{k}"] = returns.where(member).mean(axis=1, skipna=True)
    return out


def high_minus_low(
    returns: pd.DataFrame,
    signal: pd.DataFrame,
    sign: float = 1.0,
    n_terciles: int = N_TERCILES,
    min_assets: int = MIN_ASSETS,
    lag: int = 1,
) -> Tuple[pd.Series, dict]:
    """Return the high-minus-low portfolio and the tercile portfolios it is built from.

    ``sign`` orients the signal before sorting. It is a property of the characteristic, set
    from the direction its source study predicts, and the same value applies to all three
    constructions of that characteristic. Flipping it exchanges the high and low terciles,
    so the tercile portfolios themselves are unaffected as a set.
    """
    ranks = tercile_ranks(signal * sign, n_terciles, min_assets)
    legs = tercile_returns(returns, ranks, lag)
    hml = legs[f"P{n_terciles}"] - legs["P1"]
    return hml, legs


def linear_weights(
    signal: pd.DataFrame,
    sectors: Dict[str, str],
    sign: float = 1.0,
    min_assets: int = MIN_ASSETS,
) -> Dict[str, pd.DataFrame]:
    """Weights of the unadjusted, sector-wide and sector-adjusted linear-weight portfolios.

    See "Linear weights" in the module docstring. Months with fewer than ``min_assets``
    commodities carrying the signal get no weights. Returns a dict keyed by construction,
    each frame months by commodities, with ``unadjusted == sector_wide + sector_adjusted``.
    """
    from lib.decomposition import decompose, rank_standardize

    signed = signal * sign
    counts = signed.notna().sum(axis=1)
    signed = signed.where(counts.ge(min_assets), axis=0)
    ranked, sector_wide, sector_adjusted = decompose(
        rank_standardize(signed), sectors, restandardize=False)
    scale = ranked.abs().sum(axis=1) / 2
    scale = scale.where(scale > 0)
    return {
        "unadjusted": ranked.div(scale, axis=0),
        "sector_wide": sector_wide.div(scale, axis=0),
        "sector_adjusted": sector_adjusted.div(scale, axis=0),
    }


def linear_returns(returns: pd.DataFrame, weights: pd.DataFrame, lag: int = 1) -> pd.Series:
    """Return of a weighted portfolio, holding the weights formed ``lag`` months earlier.

    A commodity without a return in the holding month contributes nothing, and the same
    commodities drop out of every construction formed from the same signal, so the additive
    identity between the three portfolios holds month by month. Months in which no weighted
    commodity has a return are missing.
    """
    held = weights.shift(lag).reindex(index=returns.index, columns=returns.columns)
    product = held * returns
    return product.sum(axis=1, min_count=1)
