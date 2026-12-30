"""RP-PCA on the two alternative samples: ``Table_sdf_recent_sample.tex`` and ``Table_sdf_extended_sample.tex``.

The two samples are defined in ``02_build_characteristics.py`` and recorded in the panel
(``/meta/sample`` and ``/meta/membership``), each with the characteristics that meet the
inclusion rule over its window:

* **recent**, from January 1996 (``Table_sdf_recent_sample.tex``);
* **extended**, from August 1969 (``Table_sdf_extended_sample.tex``).

For each, the three test-asset constructions are priced as in the main sample, at the
baseline penalty ``omega = 30``, and each table has two panels: the SDF diagnostics of
``Table_sdf_performance.tex`` (``lib.rppca.in_sample``) and the signal-strength diagnostics of
``Table_signal_strength.tex`` (``lib.rppca.signal_strength``).

The estimator, the normalizations and the definitions of every statistic are those of the
main-sample tables, imported from ``lib/rppca.py``, and the Newey-West lag follows the same
rule, ``floor(4 (T/100)^(2/9))``. The docstring of ``09_latent_factors.py`` documents the
estimator and the diagnostics.

Run from anywhere::

    python code_package/15_alternative_samples.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import tables as tb  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402
from lib.rppca import (  # noqa: E402
    COLUMNS, CONSTRUCTIONS, GROUPS, HEADER, LABELS, MONTHS, SIGNAL_HEADER, block,
    in_sample, load_test_assets, resized, signal_block, signal_strength,
)

OMEGA = 30

#: Output file, label and bold caption title for each alternative sample. The captions cite
#: the main-text table by number, since a label in the main text does not resolve in the
#: separately compiled Internet Appendix.
TABLES = {
    "recent": ("Table_sdf_recent_sample.tex", "tab:SDF shorter", "Shorter sample."),
    "extended": ("Table_sdf_extended_sample.tex", "tab:SDF longer", "Longer sample."),
}


def caption(n_assets: int, n_chars: int, index: pd.DatetimeIndex, lags: int) -> str:
    return (
        f"Panel A reports the SDF diagnostics of Table~4 of the main text for RP-PCA at "
        f"$\\omega = {OMEGA}$, and Panel B the eigenvalues and factor statistics of "
        "Table~\\ref{tab:signal strength} at the same penalty, with Newey--West standard "
        f"errors at {lags} lags. Test assets are the {n_assets} tercile portfolios formed "
        f"from the {n_chars} characteristics that meet the inclusion rule over the sample. "
        f"Sample: {len(index)} months, {index[0]:%B %Y} to {index[-1]:%B %Y}."
    )


def write(sample: str, sdf: Dict[str, pd.DataFrame], strength: Dict[str, pd.DataFrame],
          n_assets: int, n_chars: int, index: pd.DatetimeIndex, lags: int) -> Path:
    filename, label, title = TABLES[sample]
    table = tb.Table(COLUMNS, caption=caption(n_assets, n_chars, index, lags), label=label,
                     title=title, placement="t!")
    table.panel("Panel A: SDF pricing performance")
    table.group(GROUPS)
    table.header(HEADER)
    table.rule()
    block(table, rf"$\omega = {OMEGA}$", sdf)
    table.rule()
    table.panel("Panel B: Latent factors diagnostics")
    table.group(GROUPS)
    table.header(SIGNAL_HEADER)
    table.rule()
    signal_block(table, rf"$\omega = {OMEGA}$", strength)
    path = tb.tables_dir() / filename
    path.write_text(resized(table.render(script="15_alternative_samples.py")))
    return path


def main() -> int:
    for sample in TABLES:
        assets, names, index = load_test_assets(sample)
        n_assets = assets[CONSTRUCTIONS[0]].shape[1]
        lags = int(np.floor(4 * (len(index) / 100) ** (2 / 9)))
        print(f"\n{sample}: {len(names)} characteristics, {n_assets} test assets per "
              f"construction, {len(index)} complete months, {index[0]:%Y-%m} to "
              f"{index[-1]:%Y-%m}, Newey-West lags {lags}")

        X = {c: assets[c].to_numpy() * MONTHS for c in CONSTRUCTIONS}
        sdf = {c: in_sample(X[c], OMEGA) for c in CONSTRUCTIONS}
        strength = {c: signal_strength(X[c], OMEGA, lags=lags) for c in CONSTRUCTIONS}
        path = write(sample, sdf, strength, n_assets, len(names), index, lags)
        print(f"  wrote {path.relative_to(project_root())}")

        print("  cross-sectional R-squared (%) and SR at K = 1, 2 and 7:")
        for c in CONSTRUCTIONS:
            r = sdf[c]
            print(f"    {LABELS[c]:16s}" + "".join(
                f"   K={k}: {r.loc[k, 'r2']:6.2f} / {r.loc[k, 'sr']:.2f}" for k in (1, 2, 7)))
        print("  factor means significant at 5%, of 8: " + ", ".join(
            f"{LABELS[c]} {int((strength[c]['p'].iloc[:8] < 0.05).sum())}"
            for c in CONSTRUCTIONS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
