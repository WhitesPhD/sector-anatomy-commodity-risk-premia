"""Momentum and the cost of arbitrage: slow-moving capital.

Panel regressions on commodity-months (``lib.momentum_panel``),

    r_{i,t+1} = beta v_{i,t} + gamma v_{i,t} x_{i,t} + delta x_{i,t} + mu_{s(i)} + tau_t + e,

where ``v`` is the sector-adjusted component of twelve-month momentum (``mom_12``;
``lib.decomposition``, rank-standardized) and ``x`` a cost-of-arbitrage proxy standardized
across commodities each month, higher meaning costlier. ``gamma`` is ``gamma_SA``; the same
regression with the sector-wide signal ``S`` in place of ``v`` gives ``gamma_SW``, and a joint
regression with both signals and both interactions gives the contrast ``gamma_SA - gamma_SW``.

Proxies: Amihud illiquidity, the share of zero trading days, inverse open interest (``-log`` of
month-end open interest) and the basis ``ln(F2/F1)`` as a proxy for storage costs. Sector and
month fixed effects; standard errors clustered two ways, by commodity and by month (Cameron,
Gelbach and Miller 2011). The four sector-adjusted interactions are also corrected for multiple
testing (Benjamini-Hochberg, q = 0.10).

Writes ``Table_slow_moving_capital`` and ``Table_momentum_mechanisms`` to ``Latex/TablesNew/``.
The second combines these estimates with the lead-lag test of ``lib/lead_lag.py``, the module
behind ``25_lead_lag.py``. Nothing here is stochastic.

Run from anywhere::

    python code_package/26_slow_moving_capital.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import momentum_panel as mp, tables as tb  # noqa: E402
from lib.inference import benjamini_hochberg  # noqa: E402
from lib import lead_lag  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402

MOMENTUM = "mom_12"
FDR = 0.10

#: Cost-of-arbitrage proxies, keyed as in ``lib.momentum_panel.PROXY_SOURCES``, and their labels.
PROXIES = (
    ("illiq", "Amihud illiquidity"),
    ("zero_days", "Zero trading days"),
    ("inverse_oi", "Inverse open interest"),
    ("basis", "Basis (storage cost)"),
)


def load() -> dict:
    return mp.load_inputs(MOMENTUM, [key for key, _ in PROXIES])


estimate = mp.interaction_test


def write_table(results: Dict[str, dict], adjusted: Dict[str, bool]) -> Path:
    caption = (
        "The table reports the interaction coefficient $\\gamma$ from panel regressions of "
        "next-month commodity returns, $r_{i,t+1} = \\beta\\, m_{i,t} + \\gamma\\, m_{i,t} "
        "x_{i,t} + \\delta\\, x_{i,t} + \\mu_{s(i)} + \\tau_t + e_{i,t+1}$, where $m$ is the "
        "sector-adjusted ($\\gamma^{SA}$) or sector-wide ($\\gamma^{SW}$) twelve-month "
        "momentum signal, rank-standardized, and $x$ a cost-of-arbitrage proxy standardized "
        "across commodities each month, higher values meaning costlier: Amihud "
        "illiquidity, the share of zero trading days, the negative logarithm of month-end "
        "open interest, and the basis $\\ln(F_2/F_1)$ as a proxy for storage costs. "
        "$\\gamma^{SA} - \\gamma^{SW}$ is from the regression with both signals and both "
        "interactions. Coefficients are in percent per month. All regressions include "
        "sector and month fixed effects; "
        "$t$-statistics in parentheses are clustered by commodity and by month. A dagger "
        "marks a $\\gamma^{SA}$ significant after the \\citet{benjamini1995controlling} "
        f"correction across the four proxies at a false discovery rate of {FDR * 100:.0f}\\%. "
        "Illiquidity and zero trading days are available from the mid-1990s; the other "
        "proxies from March 1987. Returns: March 1987 to June 2024."
    )
    table = tb.Table("lcccc", caption=caption, label="tab:slow_moving_capital",
                     title="Momentum and the cost of arbitrage.")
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
    path = tb.tables_dir() / "Table_slow_moving_capital.tex"
    path.write_text(table.render(script=Path(__file__).name))
    return path



def write_combined(lags: Dict[str, Dict[int, dict]], results: Dict[str, dict]) -> Path:
    """``Table_momentum_mechanisms``: the lead-lag test and the cost-of-arbitrage test."""
    shown = lead_lag.SHOWN
    caption = (
        "Panel~A reports $b_h$ for twelve-month momentum from two tests of gradual diffusion. "
        "At the portfolio level, $r^{SW}_{t+h} = a_h + b_h r^{SA}_t + c_h r^{SW}_t + e_{t+h}$, "
        "with the tercile HML returns and Newey--West $t$-statistics ($\\max(h, 5)$ lags). In "
        "the sector panel, $R_{s,t+h} = a_h + b_h x_{s,t} + c_h R_{s,t} + \\mu_s + e_{s,t+h}$, "
        "where $x_{s,t}$ is sector $s$'s contribution to the sector-adjusted linear-weight "
        "momentum return and $R_{s,t}$ the equal-weighted return of sector $s$, with "
        "Driscoll--Kraay $t$-statistics ($\\max(h, 5)$ lags). Panel~B reports the interaction "
        "coefficient from $r_{i,t+1} = \\beta\\, m_{i,t} + \\gamma\\, m_{i,t} x_{i,t} + "
        "\\delta\\, x_{i,t} + \\mu_{s(i)} + \\tau_t + e_{i,t+1}$, where $m$ is the "
        "sector-adjusted ($\\gamma^{SA}$) or sector-wide ($\\gamma^{SW}$) twelve-month momentum "
        "signal and $x$ a cost-of-arbitrage proxy standardized across commodities each month, "
        "higher values meaning costlier; $\\gamma^{SA} - \\gamma^{SW}$ is from the regression "
        "with both signals. Coefficients in percent per month; sector and month fixed "
        "effects; $t$-statistics clustered by commodity and by month. $t$-statistics in "
        "parentheses. Sample: March 1987 to June 2024; illiquidity and zero trading days from "
        "the mid-1990s."
    )
    table = tb.Table("l" + "c" * len(shown), caption=caption, label="tab:momentum_mechanisms",
                     title="Momentum across the two channels: diffusion and the cost of arbitrage.")
    table.panel("Panel A: Lead-lag, twelve-month momentum")
    table.header(["Horizon $h$ (months)", *(str(h) for h in shown)])
    table.rule()
    for key, tag in (("portfolio", "Portfolio level, $b_h$"), ("sector", "Sector panel, $b_h$")):
        table.row(tag, [lags[key][h]["b"] for h in shown], dp=3)
        table.row("", [f"({lags[key][h]['t']:.2f})" for h in shown])
    table.rule()
    table.panel("Panel B: Cost of arbitrage, twelve-month momentum")
    pad = [""] * (len(shown) - 4)
    table.header(["Proxy", "$\\gamma^{SA}$", "$\\gamma^{SW}$", "$\\gamma^{SA} - \\gamma^{SW}$",
                  "Observations", *pad])
    table.rule()
    for key, label in PROXIES:
        r = results[key]
        table.row(label, [f"{r['g_sa'] * 100:.3f}", f"{r['g_sw'] * 100:.3f}",
                          f"{r['diff'] * 100:.3f}", f"{r['n']:,}", *pad])
        table.row("", [f"({r['t_sa']:.2f})", f"({r['t_sw']:.2f})", f"({r['t_diff']:.2f})",
                       f"{r['first']:%Y}--{r['last']:%Y}", *pad])
    path = tb.tables_dir() / "Table_momentum_mechanisms.tex"
    path.write_text(table.render(script=Path(__file__).name))
    return path


def main() -> int:
    data = load()
    results = {}
    for key, label in PROXIES:
        r = estimate(data, key)
        results[key] = r
    rejected = benjamini_hochberg(np.array([results[k]["p_sa"] for k, _ in PROXIES]), FDR)
    adjusted = {k: bool(v) for (k, _), v in zip(PROXIES, rejected)}
    print("\nBenjamini-Hochberg across the four gamma_SA, q = 0.10: " + ", ".join(
        f"{k} {'rejected' if v else 'not rejected'}" for k, v in adjusted.items()))
    path = write_table(results, adjusted)
    print(f"\nwrote {path.relative_to(project_root())}")

    ll = lead_lag.load()
    head = lead_lag.HEADLINE
    x, R = lead_lag.sector_series(ll, head)
    lags = {"portfolio": {h: lead_lag.portfolio_predictive(ll["tercile"]["sector_wide"][head],
                                                           ll["tercile"]["sector_adjusted"][head], h)
                          for h in lead_lag.SHOWN},
            "sector": {h: lead_lag.sector_predictive(x, R, h) for h in lead_lag.SHOWN}}
    path = write_combined(lags, results)
    print(f"wrote {path.relative_to(project_root())} (lead-lag panel from lib/lead_lag.py)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
