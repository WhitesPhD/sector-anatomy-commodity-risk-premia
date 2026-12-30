"""Sector-adjusted momentum, informational frictions and hedging imbalances.

Two tests on the commodity-month panel of ``lib.momentum_panel``, both for twelve-month
momentum (``mom_12``).

Informational frictions
    The interaction regression of ``26_slow_moving_capital.py``,

        r_{i,t+1} = beta m_{i,t} + gamma m_{i,t} x_{i,t} + delta x_{i,t} + mu_{s(i)} + tau_t + e,

    with its four cost-of-arbitrage proxies and two proxies for slow processing of
    information: price delay (Hou and Moskowitz 2005) and information continuity, minus the
    information discreteness of Da, Gurun and Warachka (2014). Each proxy is standardized
    across commodities each month, higher meaning more friction. The six sector-adjusted
    interactions are corrected for multiple testing (Benjamini-Hochberg, q = 0.10).

Hedging imbalances
    On the commodity-months carrying both signals,

        r_{i,t+1} = beta v_{i,t} + phi h_{i,t} + mu_{s(i)} + tau_t + e,

    where ``v`` is the sector-adjusted momentum signal and ``h`` the sector-adjusted component
    of hedging pressure (hedgers' net short position over their gross positions, averaged
    over twelve weeks), both rank-standardized, is compared with the same regression without
    ``h``.

Standard errors are clustered by commodity and by month. Writes ``Table_momentum_frictions``
to ``Latex/TablesNew/``. Nothing here is stochastic.

Run from anywhere::

    python code_package/28_momentum_frictions.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import decomposition as dec, momentum_panel as mp, tables as tb  # noqa: E402
from lib.inference import benjamini_hochberg  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402

MOMENTUM = "mom_12"
HEDGING = "hedging_press"
FDR = 0.10

#: Proxies, keyed as in ``lib.momentum_panel.PROXY_SOURCES``: the four of
#: ``26_slow_moving_capital.py`` first.
PROXIES = (
    ("illiq", "Amihud illiquidity"),
    ("zero_days", "Zero trading days"),
    ("inverse_oi", "Inverse open interest"),
    ("basis", "Basis (storage cost)"),
    ("delay", "Price delay"),
    ("info_continuity", "Information continuity"),
)


def hedging_test(data: dict) -> Dict[str, float]:
    """Sector-adjusted momentum with and without sector-adjusted hedging pressure."""
    _, _, adjusted = dec.decompose(data["characteristics"][HEDGING], data["sectors"])
    panel = mp.build_panel(data, {"h": adjusted})
    base, _ = mp.fit_fe(panel, ["sa"])
    full, _ = mp.fit_fe(panel, ["sa", "h"])
    b0, b1 = float(base.params["sa"]), float(full.params["sa"])
    return {
        "n": len(panel),
        "b_base": b0, "t_base": float(base.tvalues["sa"]),
        "b_full": b1, "t_full": float(full.tvalues["sa"]),
        "phi": float(full.params["h"]), "t_phi": float(full.tvalues["h"]),
        "p_phi": float(full.pvalues["h"]),
        "fall": 1 - b1 / b0,
    }


def write_table(results: Dict[str, dict], adjusted: Dict[str, bool],
                hedge: Dict[str, float]) -> Path:
    caption = (
        "Panel~A reports the interaction coefficient $\\gamma$ from panel regressions of "
        "next-month commodity returns, $r_{i,t+1} = \\beta\\, m_{i,t} + \\gamma\\, m_{i,t} "
        "x_{i,t} + \\delta\\, x_{i,t} + \\mu_{s(i)} + \\tau_t + e_{i,t+1}$, where $m$ is the "
        "sector-adjusted ($\\gamma^{SA}$) or sector-wide ($\\gamma^{SW}$) twelve-month "
        "momentum signal, rank-standardized, and $x$ a proxy standardized across commodities "
        "each month, higher values meaning more friction. The first four proxies are those "
        "of Table~9 of the main text; price delay is that of \\citet{hou2005market}, and "
        "information continuity is minus the information discreteness of "
        "\\citet{da2014frog}. $\\gamma^{SA} - \\gamma^{SW}$ is from the regression with both "
        "signals and both interactions. A dagger marks a $\\gamma^{SA}$ significant after the "
        f"\\citet{{benjamini1995controlling}} correction across the six proxies at a false "
        f"discovery rate of {FDR * 100:.0f}\\%. Panel~B reports $\\beta$ from "
        "$r_{i,t+1} = \\beta\\, v_{i,t} + \\phi\\, h_{i,t} + \\mu_{s(i)} + \\tau_t + e_{i,t+1}$, "
        "where $v$ is the sector-adjusted momentum signal and $h$ the sector-adjusted "
        "component of hedging pressure, both rank-standardized, estimated without and with "
        "$h$ on the same commodity-months. Coefficients are in percent per month; all "
        "regressions include sector and month fixed effects, with $t$-statistics clustered "
        "by commodity and by month in parentheses. Returns: March 1987 to June 2024."
    )
    table = tb.Table("lcccc", caption=caption, label="tab:momentum_frictions",
                     title="Sector-adjusted momentum, informational frictions and hedging "
                           "imbalances.")
    table.panel("Panel A: Interactions with friction proxies")
    table.header(["Proxy", "$\\gamma^{SA}$", "$\\gamma^{SW}$",
                  "$\\gamma^{SA} - \\gamma^{SW}$", "Observations"])
    table.rule()
    for key, label in PROXIES:
        r = results[key]
        dagger = "$^\\dagger$" if adjusted[key] else ""
        table.row(label, [f"{r['g_sa'] * 100:.3f}{dagger}", f"{r['g_sw'] * 100:.3f}",
                          f"{r['diff'] * 100:.3f}", f"{r['n']:,}"])
        table.row("", [f"({r['t_sa']:.2f})", f"({r['t_sw']:.2f})", f"({r['t_diff']:.2f})",
                       f"{r['first']:%Y}--{r['last']:%Y}"])
    table.rule()
    table.panel("Panel B: Sector-adjusted momentum and hedging imbalances")
    table.header(["", "Without $h$", "With $h$", "", ""])
    table.rule()
    table.row("$\\beta$", [f"{hedge['b_base'] * 100:.3f}", f"{hedge['b_full'] * 100:.3f}",
                           "", ""])
    table.row("", [f"({hedge['t_base']:.2f})", f"({hedge['t_full']:.2f})", "", ""])
    table.row("$\\phi$", ["", f"{hedge['phi'] * 100:.3f}", "", ""])
    table.row("", ["", f"({hedge['t_phi']:.2f})", "", ""])
    table.row("Observations", [f"{hedge['n']:,}", f"{hedge['n']:,}", "", ""])
    path = tb.tables_dir() / "Table_momentum_frictions.tex"
    path.write_text(tb.resized(table.render(script=Path(__file__).name)))
    return path


def main() -> int:
    data = mp.load_inputs(MOMENTUM, [key for key, _ in PROXIES], characteristics=(HEDGING,))
    print(f"momentum signal: {MOMENTUM} (sign {data['sign']:+.0f}), next-month returns; "
          "coefficients in percent per month")

    results = {}
    for key, label in PROXIES:
        r = mp.interaction_test(data, key)
        results[key] = r
    rejected = benjamini_hochberg(np.array([results[k]["p_sa"] for k, _ in PROXIES]), FDR)
    adjusted = {k: bool(v) for (k, _), v in zip(PROXIES, rejected)}
    print("\nBenjamini-Hochberg across the six gamma_SA, q = 0.10: " + ", ".join(
        f"{k} {'rejected' if v else 'not rejected'}" for k, v in adjusted.items()))

    hedge = hedging_test(data)
    print(f"  beta without h {hedge['b_base'] * 100:7.3f} (t {hedge['t_base']:5.2f})")
    print(f"  beta with h    {hedge['b_full'] * 100:7.3f} (t {hedge['t_full']:5.2f}); "
          f"phi {hedge['phi'] * 100:7.3f} (t {hedge['t_phi']:5.2f}, p {hedge['p_phi']:.3f})")
    print(f"  fall in beta {hedge['fall'] * 100:.1f}%")

    path = write_table(results, adjusted, hedge)
    print(f"\nwrote {path.relative_to(project_root())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
