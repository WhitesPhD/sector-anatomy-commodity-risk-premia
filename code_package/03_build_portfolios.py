"""Build the three sets of tercile test assets and their high-minus-low portfolios.

For every characteristic, the signal is decomposed into its unadjusted, sector-wide and
sector-adjusted forms, each is sorted into terciles on the lagged signal, and commodities
are held with equal weight. Results are written to ``Data/commodity_panel.h5``.

The same characteristics also give the linear-weight portfolios
(``lib.portfolios.linear_weights``), in which every commodity is held in proportion to its
rank-standardized signal and the unadjusted return is the exact sum of the sector-wide and
sector-adjusted returns. They are written to ``/hml_linear/<construction>``.

Run from anywhere::

    python code_package/03_build_portfolios.py

Signs
-----
Each characteristic carries a sign that orients its signal before sorting, set from the
direction its source study predicts and shared across all three constructions. They are read
from ``config/characteristic_signs.yaml`` and recorded in ``/meta/signs``. Flipping a sign
exchanges the high and low terciles and negates the high-minus-low return; it leaves the set
of tercile portfolios unchanged, and with it every result that depends only on the span of
the test assets or on the absolute size of an intercept.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import decomposition as dec, portfolios as pf  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402

PANEL = "commodity_panel.h5"
CONSTRUCTIONS = ("unadjusted", "sector_wide", "sector_adjusted")


def main() -> int:
    started = time.time()
    path = project_root() / "Data" / PANEL

    with pd.HDFStore(path, "r") as store:
        returns = store.select("/returns/monthly")
        names = sorted(k.split("/")[-1] for k in store.keys() if k.startswith("/characteristics/"))
        signals = {n: store.select(f"/characteristics/{n}") for n in names}

    sectors = dec.load_sectors()
    signs = pf.load_signs()
    missing = [n for n in names if n not in signs]
    if missing:
        raise KeyError(f"no sign recorded for {missing}")
    print(f"{len(names)} characteristics, {returns.shape[1]} commodities, "
          f"{sum(1 for n in names if signs[n] < 0)} sorted in reverse\n")

    legs = {(c, f"P{k}"): {} for c in CONSTRUCTIONS for k in (1, 2, 3)}
    hml = {c: {} for c in CONSTRUCTIONS}
    linear = {c: {} for c in CONSTRUCTIONS}

    for i, name in enumerate(names, 1):
        raw = signals[name]
        parts = dict(zip(CONSTRUCTIONS, dec.decompose(raw, sectors)))
        for construction, signal in parts.items():
            series, tercile = pf.high_minus_low(returns, signal, sign=signs[name])
            hml[construction][name] = series
            for k, v in tercile.items():
                legs[(construction, k)][name] = v
        weights = pf.linear_weights(raw, sectors, sign=signs[name])
        for construction, w in weights.items():
            linear[construction][name] = pf.linear_returns(returns, w)
        if i % 15 == 0 or i == len(names):
            print(f"  {i:3d}/{len(names)} characteristics sorted")

    with pd.HDFStore(path, "a") as store:
        # The sector column of /meta/commodities is written by 01_build_panel.py from the
        # same config, but the map can change after the panel is built. Refreshing it
        # here keeps the stored labels identical to the map these sorts were formed on.
        meta = store.select("/meta/commodities")
        meta["sector"] = meta["commodity"].map(sectors)
        store.remove("/meta/commodities")
        store.put("/meta/commodities", meta, format="table")

        for key in [k for k in store.keys()
                    if k.startswith(("/test_assets/", "/hml/", "/hml_linear/"))]:
            store.remove(key)
        for (construction, leg), cols in legs.items():
            store.put(f"/test_assets/{construction}_{leg}", pd.DataFrame(cols), format="table")
        for construction, cols in hml.items():
            store.put(f"/hml/{construction}", pd.DataFrame(cols), format="table")
        for construction, cols in linear.items():
            store.put(f"/hml_linear/{construction}", pd.DataFrame(cols), format="table")
        store.put(
            "/meta/signs",
            pd.DataFrame({"characteristic": names,
                          "sign": [signs[n] for n in names],
                          "source": "config/characteristic_signs.yaml"}),
            format="table",
        )

    gap = max((pd.DataFrame(linear["unadjusted"]) - pd.DataFrame(linear["sector_wide"])
               - pd.DataFrame(linear["sector_adjusted"])).abs().max())
    print(f"\nlinear weights: largest |unadjusted - sector-wide - sector-adjusted| {gap:.1e}")
    print(f"\ntest assets written: {len(legs)} frames, {len(names)} characteristics each")
    print(f"elapsed {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
