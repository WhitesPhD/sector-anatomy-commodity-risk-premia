"""Lead-lag between the sector-adjusted and sector-wide channels of momentum.

Regressions of sector-level returns at ``t + h`` on the within-sector momentum return at
``t``, in two specifications following Hou (2007) and Moskowitz and Grinblatt (1999).

Portfolio level
    For each characteristic ``j`` of the momentum family and horizon ``h = 1, ..., H``,

        r^SW_{j,t+h} = a_h + b_h r^SA_{j,t} + c_h r^SW_{j,t} + e_{j,t+h},

    with the tercile high-minus-low returns and, as a second construction, the linear-weight
    returns. Newey-West standard errors with ``max(h, L)`` lags, ``L`` the bandwidth of
    ``lib.inference.newey_west_lags``.

Sector panel
    With ``w^SA`` the sector-adjusted linear weights of the characteristic (formed at ``t - 1``),

        x_{s,t} = sum_{i in s} w^SA_{i,t-1} r_{i,t}

    is sector ``s``'s contribution to the sector-adjusted linear-weight return in month ``t``.
    The weights sum to zero within each sector, so ``x_{s,t}`` is the within-sector momentum
    spread earned in sector ``s``; across sectors it sums to the sector-adjusted return. With
    ``R_{s,t}`` the equal-weighted return of the commodities of sector ``s``,

        R_{s,t+h} = a_h + b_h x_{s,t} + c_h R_{s,t} + mu_s + e_{s,t+h},

    pooled over the sectors with sector fixed effects, with Driscoll-Kraay standard errors
    (``lib.inference.driscoll_kraay``) and ``max(h, L)`` lags.

The estimation is in ``lib/lead_lag.py``. Writes ``Table_lead_lag`` to ``Latex/TablesNew/``.
Nothing here is stochastic.

Run from anywhere::

    python code_package/25_lead_lag.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import portfolios as pf, tables as tb  # noqa: E402
from lib.labels import CHARACTERISTIC_LABELS  # noqa: E402
from lib.lead_lag import (  # noqa: E402
    HEADLINE, HORIZONS, LEVEL, MOMENTUM_FAMILY, SHOWN, load, portfolio_predictive,
    sector_predictive, sector_series,
)
from lib.raw_inputs import project_root  # noqa: E402

def write_table(portfolio: Dict[str, Dict[int, dict]], family_counts: Dict[str, Dict[int, int]],
                sector: Dict[int, dict], n_family: int) -> Path:
    caption = (
        "Panel~A reports $b_h$ from $r^{SW}_{t+h} = a_h + b_h r^{SA}_t + c_h r^{SW}_t + "
        "e_{t+h}$ for twelve-month momentum, where $r^{SW}$ and $r^{SA}$ are its sector-wide "
        "and sector-adjusted HML returns under the tercile construction and under linear "
        "weights, with Newey--West $t$-statistics ($\\max(h, 5)$ lags) in parentheses; the "
        "last rows count the members of the momentum family "
        f"({n_family} momentum and residual-momentum horizons) with $b_h$ positive and "
        "significant at the 5\\% level. Panel~B reports $b_h$ from the sector panel "
        "$R_{s,t+h} = a_h + b_h x_{s,t} + c_h R_{s,t} + \\mu_s + e_{s,t+h}$, where "
        "$x_{s,t} = \\sum_{i \\in s} w^{SA}_{i,t-1} r_{i,t}$ is sector $s$'s contribution to "
        "the sector-adjusted linear-weight twelve-month momentum return and $R_{s,t}$ the "
        "equal-weighted return of sector $s$, with sector fixed effects and Driscoll--Kraay "
        "$t$-statistics ($\\max(h, 5)$ lags) in parentheses. Sample: March 1987 to June 2024."
    )
    table = tb.Table("l" + "c" * len(SHOWN), caption=caption, label="tab:lead_lag",
                     title="Lead-lag between the sector-adjusted and sector-wide channels.")
    table.header(["Horizon $h$ (months)", *(str(h) for h in SHOWN)])
    table.rule()
    table.panel("Panel A: Portfolio level, twelve-month momentum")
    for construction, tag in (("tercile", "Terciles"), ("linear", "Linear weights")):
        table.row(f"{tag}, $b_h$", [portfolio[construction][h]["b"] for h in SHOWN], dp=3)
        table.row("", [f"({portfolio[construction][h]['t']:.2f})" for h in SHOWN])
    for construction, tag in (("tercile", "terciles"), ("linear", "linear weights")):
        table.row(f"Family, $b_h > 0$ significant, {tag}",
                  [tb.count(family_counts[construction][h], n_family) for h in SHOWN])
    table.rule()
    table.panel("Panel B: Sector panel, twelve-month momentum")
    table.row("$b_h$", [sector[h]["b"] for h in SHOWN], dp=3)
    table.row("", [f"({sector[h]['t']:.2f})" for h in SHOWN])
    path = tb.tables_dir() / "Table_lead_lag.tex"
    path.write_text(table.render(script=Path(__file__).name))
    return path


def main() -> int:
    data = load()
    window = data["window"]
    print(f"momentum family: {len(MOMENTUM_FAMILY)} characteristics; "
          f"{window.start:%Y-%m} to {window.stop:%Y-%m}; horizons 1 to {max(HORIZONS)}")

    portfolio: Dict[str, Dict[int, dict]] = {}
    family_counts: Dict[str, Dict[int, int]] = {}
    for construction in ("tercile", "linear"):
        frames = data[construction]
        results = {n: {h: portfolio_predictive(frames["sector_wide"][n],
                                                frames["sector_adjusted"][n], h)
                       for h in HORIZONS} for n in MOMENTUM_FAMILY}
        portfolio[construction] = results[HEADLINE]
        family_counts[construction] = {
            h: sum(1 for n in MOMENTUM_FAMILY
                   if results[n][h]["b"] > 0 and results[n][h]["p"] < LEVEL)
            for h in HORIZONS}
        print(f"\nPORTFOLIO LEVEL, {construction}: b_h (t) of r_SW(t+h) on r_SA(t), "
              "controlling for r_SW(t)")
        print(f"  {'':16s}" + "".join(f"{h:>13d}" for h in HORIZONS[:6]))
        for n in MOMENTUM_FAMILY:
            print(f"  {CHARACTERISTIC_LABELS.get(n, n):16s}" + "".join(
                f"{results[n][h]['b']:7.3f}({results[n][h]['t']:5.2f})" for h in HORIZONS[:6]))
        print(f"  positive and significant at 5%, of {len(MOMENTUM_FAMILY)}: " + ", ".join(
            f"h={h}: {family_counts[construction][h]}" for h in HORIZONS))

    x, R = sector_series(data, HEADLINE)
    print(f"\nSECTOR PANEL, {HEADLINE}: x_s,t is sector s's contribution to the sector-adjusted "
          f"linear-weight return; {x.shape[1]} sectors, {x.dropna(how='all').shape[0]} months")
    check = (x.sum(axis=1, min_count=1)
             - pf.linear_returns(data["returns"], pf.linear_weights(
                 data["signals"][HEADLINE], data["sectors"],
                 sign=data["signs"][HEADLINE])["sector_adjusted"]).loc[window]).abs().max()
    print(f"  check: sum over sectors of x_s,t equals the sector-adjusted return, "
          f"max gap {check:.1e}")
    sector = {h: sector_predictive(x, R, h) for h in HORIZONS}
    for h in HORIZONS:
        r = sector[h]
        print(f"  h = {h:2d}: b = {r['b']:8.4f}  t = {r['t']:6.2f}  p = {r['p']:.3f}  "
              f"n = {r['n']}")

    path = write_table(portfolio, family_counts, sector, len(MOMENTUM_FAMILY))
    print(f"\nwrote {path.relative_to(project_root())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
