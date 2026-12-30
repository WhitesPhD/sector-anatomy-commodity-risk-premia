"""Decomposition of a characteristic into sector-wide and sector-adjusted components.

Adapts the decomposition of Langlois (2023). For characteristic ``j`` in month ``t`` the
characteristic is regressed cross-sectionally on sector indicators without an intercept,

    z_it = sum_s S_st * 1{i in s} + v_it,

whose fitted value for commodity ``i`` is the average signal of its own sector and whose
residual is the commodity's deviation from that average:

    sector-wide      S_it = mean of z over sector s(i)
    sector-adjusted  v_it = z_it - S_it

Order of operations:

1. The decomposition is applied to the characteristic on its own scale, so ``S`` is the
   mean of the raw characteristic over the sector and ``v`` the raw deviation from it.
2. Each of the three resulting signals is rank-standardized across commodities each month,
   which puts them on a common scale before sorting.

The two components are orthogonal by construction, so the cross-sectional variance of the
characteristic splits exactly into a between-sector and a within-sector part.

Ordering
--------
``rank_first=True`` instead rank-standardizes the characteristic before the projection, so
that sector means are taken over ranks rather than raw values. The two orderings are not
equivalent and neither is a monotone transform of the other: the sector mean of a raw
characteristic can be set by a single extreme commodity, whereas a mean of ranks is bounded
by construction.

The tercile portfolios use the default: the characteristic is decomposed on its own scale
and standardized afterwards. ``rank_first=True`` is used only for the between-sector variance
shares of ``Table_variance_decomposition`` (``10_descriptive_tables.py``), where shares must be
comparable across characteristics measured in different units.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import yaml

__all__ = [
    "load_sectors",
    "rank_standardize",
    "decompose",
    "variance_shares",
]


def load_sectors() -> Dict[str, str]:
    """Commodity to sector, from ``config/const.yaml``."""
    path = Path(__file__).resolve().parents[1] / "config" / "const.yaml"
    with open(path) as handle:
        cfg = yaml.full_load(handle)
    return {
        name: sector.strip()
        for name, sector in zip(cfg["names_lst"], cfg["sector_lst"])
    }


def rank_standardize(signal: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional rank transform to ``[-0.5, 0.5]``, one month at a time.

    Following Kelly, Pruitt and Su (2019): rank the available commodities, divide by one
    more than their number, and demean, giving ``rank/(N+1) - 0.5``. Months are handled
    independently and missing values stay missing.

    Ties take the average rank, so the transform is monotone and equal signals stay equal.
    This matters for the sector-wide component, where every commodity in a sector carries
    the same value: a tie-breaking rank would replace those ties with an ordering taken
    from the column layout of the panel, and would decide tercile membership by position
    rather than by signal.
    """
    ranks = signal.rank(axis=1, method="average")
    counts = signal.notna().sum(axis=1)
    return ranks.div(counts + 1, axis=0) - 0.5


def decompose(
    signal: pd.DataFrame,
    sectors: Dict[str, str] | None = None,
    restandardize: bool = True,
    rank_first: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a characteristic into its unadjusted, sector-wide and sector-adjusted signals.

    Parameters
    ----------
    signal
        The raw characteristic, months by commodities.
    sectors
        Commodity to sector. Defaults to the mapping in ``config/const.yaml``.
    restandardize
        Apply step 2, the rank transform of the three signals. Set False to obtain them on
        the scale of the input, where the variance decomposition is exact.
    rank_first
        Rank-standardize the characteristic before the projection rather than after. This is
        not the construction of the tercile portfolios; see the module docstring.

    Returns
    -------
    ``(unadjusted, sector_wide, sector_adjusted)``, each months by commodities.

    Notes
    -----
    A sector represented by a single commodity in a given month contributes a
    sector-adjusted value of exactly zero for that commodity, since its deviation from an
    average taken over itself is zero by construction.
    """
    sectors = load_sectors() if sectors is None else sectors
    unknown = [c for c in signal.columns if c not in sectors]
    if unknown:
        raise KeyError(f"no sector recorded for {unknown}")

    base = rank_standardize(signal) if rank_first else signal
    labels = pd.Index([sectors[c] for c in base.columns], name="sector")

    grouped = base.T.groupby(labels).transform("mean").T
    sector_wide = pd.DataFrame(grouped.to_numpy(), index=base.index, columns=base.columns)
    sector_wide = sector_wide.where(base.notna())
    sector_adjusted = base - sector_wide

    if restandardize:
        return (
            rank_standardize(base),
            rank_standardize(sector_wide),
            rank_standardize(sector_adjusted),
        )
    return base, sector_wide, sector_adjusted


def variance_shares(
    signal: pd.DataFrame,
    sectors: Dict[str, str] | None = None,
    rank_first: bool = False,
) -> pd.DataFrame:
    """Between-sector and within-sector shares of the signal's cross-sectional variance.

    Computed on the components before the rank transform, where the decomposition is exact:
    ``Var_i(z) = Var_i(S) + Var_i(v)``. With ``rank_first=False`` the shares are those of the
    characteristic on its own scale, so they are not comparable across characteristics
    measured in different units; the shares of the ranked signal are obtained with
    ``rank_first=True``.
    """
    base, wide, adjusted = decompose(signal, sectors, restandardize=False,
                                     rank_first=rank_first)
    total = base.var(axis=1, ddof=0)
    between = wide.var(axis=1, ddof=0)
    within = adjusted.var(axis=1, ddof=0)
    return pd.DataFrame(
        {
            "n_commodities": base.notna().sum(axis=1),
            "var_total": total,
            "share_sector_wide": between / total,
            "share_sector_adjusted": within / total,
        }
    )
