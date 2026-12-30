"""Spanning tests: do the two components jointly span the unadjusted returns?

For each characteristic in the main sample, the unadjusted high-minus-low return is
regressed on its own sector-wide component, on its own sector-adjusted component, and on
both. Two sets of statistics are printed:

* **Comovement.** Which component explains more of the unadjusted return's variance,
  compared through the univariate R-squared.
* **Pricing.** Whether either component alone leaves an intercept, and whether the two
  together drive it to zero.

Intercepts are annualized and tested with Newey-West standard errors. R-squared and the
absolute intercept do not depend on the orientation of a characteristic: a sign flip negates
all three of its constructions together and leaves the fit unchanged. The tercile assignment
is mirror-symmetric under a sign flip, so that holds exactly.

Run from anywhere::

    python code_package/04_spanning.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.raw_inputs import project_root  # noqa: E402

PANEL = "commodity_panel.h5"
SAMPLE = ("1987-03-31", "2024-06-30")
MONTHS = 12


def newey_west_lags(n_obs: int) -> int:
    """Rule-of-thumb Newey-West bandwidth, ``floor(4 (T/100)^(2/9))``."""
    return int(np.floor(4 * (n_obs / 100) ** (2 / 9)))


def _fit(y: pd.Series, X: pd.DataFrame):
    frame = pd.concat([y.rename("y"), X], axis=1).dropna()
    if len(frame) < 60:
        return None
    exog = sm.add_constant(frame[X.columns])
    res = sm.OLS(frame["y"], exog).fit(
        cov_type="HAC", cov_kwds={"maxlags": newey_west_lags(len(frame))})
    return {
        "alpha": res.params["const"] * MONTHS * 100,
        "t": res.tvalues["const"],
        "r2": res.rsquared,
        "n": len(frame),
    }


def main() -> int:
    path = project_root() / "Data" / PANEL
    with pd.HDFStore(path, "r") as store:
        members = store.select("/meta/membership").astype(bool)
        hml = {c: store.select(f"/hml/{c}").loc[SAMPLE[0]:SAMPLE[1]] for c in
               ("unadjusted", "sector_wide", "sector_adjusted")}

    names = [n for n in members.index[members["main"]] if n in hml["unadjusted"].columns]
    print(f"main sample: {len(names)} characteristics, {SAMPLE[0][:7]} to {SAMPLE[1][:7]}\n")

    rows = []
    for n in names:
        y = hml["unadjusted"][n]
        sw = hml["sector_wide"][n].rename("SW")
        sa = hml["sector_adjusted"][n].rename("SA")
        a = _fit(y, sw.to_frame())
        b = _fit(y, sa.to_frame())
        c = _fit(y, pd.concat([sw, sa], axis=1))
        if not (a and b and c):
            continue
        rows.append({
            "characteristic": n,
            "r2_sw": a["r2"], "r2_sa": b["r2"],
            "alpha_sw": abs(a["alpha"]), "t_sw": abs(a["t"]),
            "alpha_sa": abs(b["alpha"]), "t_sa": abs(b["t"]),
            "alpha_both": abs(c["alpha"]), "t_both": abs(c["t"]),
        })
    d = pd.DataFrame(rows)

    print("COMOVEMENT — univariate R-squared of the unadjusted HML on each component")
    print(f"  {'median R2 on sector-wide':22s} {d.r2_sw.median():9.1%}")
    print(f"  {'median R2 on sector-adj':22s} {d.r2_sa.median():9.1%}")
    share = (d.r2_sw > d.r2_sa).mean()
    print(f"  {'share SW > SA':22s} {share:9.0%}")

    print("\nPRICING — intercept of the unadjusted HML, annualized %")
    print(f"  {'regressor':24s} {'median |a|':>11s} {'sig 5%':>8s}")
    for label, a, t in [
        ("sector-wide alone", "alpha_sw", "t_sw"),
        ("sector-adjusted alone", "alpha_sa", "t_sa"),
        ("both", "alpha_both", "t_both"),
    ]:
        sig = int((d[t] > 1.96).sum())
        print(f"  {label:24s} {d[a].median():11.2f} {f'{sig} of {len(d)}':>8s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
