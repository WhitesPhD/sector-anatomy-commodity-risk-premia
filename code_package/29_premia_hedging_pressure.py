"""Premia and hedgers' positions from 1987.

The returns regression of ``27_model_assumptions.py`` with hedging pressure, hedgers' net short
position over their gross positions, averaged over twelve weeks (``hedging_press``), in place of
net positions over open interest. In the pooled panel

    r_{i,t+1} = a + c_W HP^W_{s(i),t} + c_A HP^A_{i,t} + e_{i,t+1},

hedging pressure is split into its sector mean and the deviation from it on its own scale
(``lib.decomposition``), and returns are in percent per month. Driscoll-Kraay standard errors
(``lib.inference.driscoll_kraay``, 5 lags), with 95% intervals; ``c_W - c_A`` is tested with
the same covariance matrix. The regression is run on every signal month of the main sample and
repeated on the signal months from June 2006 (``DCOT_START``).

Writes ``Table_premia_hedging_pressure`` to ``Latex/TablesNew/``. Nothing here is stochastic.

Run from anywhere::

    python code_package/29_premia_hedging_pressure.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import decomposition as dec, tables as tb  # noqa: E402
from lib.inference import driscoll_kraay  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402

PANEL = "commodity_panel.h5"
HEDGING = "hedging_press"
LAGS = 5
#: First signal month of the positions regression of ``27_model_assumptions.py``.
DCOT_START = pd.Timestamp("2006-06-30")
Z95 = stats.norm.ppf(0.975)


def load() -> pd.DataFrame:
    """Long panel of next-month returns (percent) and the two hedging-pressure components."""
    with pd.HDFStore(project_root() / "Data" / PANEL, "r") as store:
        sample = store.select("/meta/sample").set_index("sample").loc["main"]
        start, end = pd.Timestamp(sample["start"]), pd.Timestamp(sample["end"])
        window = slice(start - pd.offsets.MonthEnd(1), end - pd.offsets.MonthEnd(1))
        returns = store.select("/returns/monthly")
        pressure = store.select(f"/characteristics/{HEDGING}").loc[window]
    _, wide, adjusted = dec.decompose(pressure, dec.load_sectors(), restandardize=False)
    nxt = returns.shift(-1).reindex(index=pressure.index, columns=pressure.columns) * 100
    panel = pd.DataFrame({"r": nxt.stack(future_stack=True),
                          "HP_W": wide.stack(future_stack=True),
                          "HP_A": adjusted.stack(future_stack=True)}).dropna()
    panel.index.names = ["date", "commodity"]
    return panel.reset_index()


def estimate(panel: pd.DataFrame) -> Dict[str, float]:
    """Pooled OLS with an intercept and Driscoll-Kraay covariance; ``c_W - c_A`` tested."""
    X = np.column_stack([np.ones(len(panel)), panel["HP_W"], panel["HP_A"]])
    y = panel["r"].to_numpy()
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    cov = driscoll_kraay(X, y - X @ coef, panel["date"].to_numpy(), LAGS)
    out = {"n": len(panel), "months": panel["date"].nunique(),
           "commodities": panel["commodity"].nunique(),
           "first": panel["date"].min(), "last": panel["date"].max()}
    for key, vector in (("W", [0.0, 1.0, 0.0]), ("A", [0.0, 0.0, 1.0]),
                        ("diff", [0.0, 1.0, -1.0])):
        v = np.array(vector)
        b, se = float(v @ coef), float(np.sqrt(v @ cov @ v))
        out.update({f"c_{key}": b, f"se_{key}": se, f"t_{key}": b / se,
                    f"p_{key}": float(2 * stats.norm.sf(abs(b / se))),
                    f"lo_{key}": b - Z95 * se, f"hi_{key}": b + Z95 * se})
    return out


def write_table(full: Dict[str, float], recent: Dict[str, float]) -> Path:
    caption = (
        "The table reports $c_W$ and $c_A$ from $r_{i,t+1} = a + c_W HP^{W}_{s(i),t} + c_A "
        "HP^{A}_{i,t} + e_{i,t+1}$, where $HP^W$ and $HP^A$ are the sector mean of hedging "
        "pressure and the deviation from it. Hedging pressure is hedgers' net short "
        "position over their gross positions, averaged over twelve weeks (Section~IA.B), "
        "and returns are in percent per month. The first column uses every month of the "
        "main sample; the second the signal months of the test of Table~8 of the main text. "
        "Driscoll--Kraay $t$-statistics (5 lags) in parentheses and 95\\% intervals in "
        "brackets. Returns: March 1987 to June 2024."
    )
    table = tb.Table("lcc", caption=caption, label="tab:premia_hedging_pressure",
                     title="Premia and hedgers' positions from 1987.")
    table.header(["", f"{full['first']:%Y}--{full['last']:%Y}",
                  f"{recent['first']:%Y}--{recent['last']:%Y}"])
    table.rule()
    for key, label in (("W", "$c_W$"), ("A", "$c_A$"), ("diff", "$c_W - c_A$")):
        table.row(label, [full[f"c_{key}"], recent[f"c_{key}"]], dp=3)
        table.row("", [f"({full[f't_{key}']:.2f})", f"({recent[f't_{key}']:.2f})"])
        table.row("", [f"[{full[f'lo_{key}']:.2f}, {full[f'hi_{key}']:.2f}]",
                       f"[{recent[f'lo_{key}']:.2f}, {recent[f'hi_{key}']:.2f}]"])
    table.rule()
    table.row("Commodity-months", [f"{full['n']:,}", f"{recent['n']:,}"])
    table.row("Commodities", [f"{full['commodities']}", f"{recent['commodities']}"])
    path = tb.tables_dir() / "Table_premia_hedging_pressure.tex"
    path.write_text(table.render(script=Path(__file__).name))
    return path


def main() -> int:
    panel = load()
    full = estimate(panel)
    recent = estimate(panel[panel["date"] >= DCOT_START])
    print("PREMIA ON HEDGING PRESSURE (hedgers' net short over gross; returns in percent a month)")
    for tag, r in (("full sample", full), ("from June 2006", recent)):
        print(f"\n{tag}: {r['n']:,} commodity-months, {r['commodities']} commodities, "
              f"{r['months']} months, {r['first']:%Y-%m} to {r['last']:%Y-%m}")
        for key, name in (("W", "c_W"), ("A", "c_A"), ("diff", "c_W - c_A")):
            print(f"  {name:10s} {r[f'c_{key}']:8.3f}  (t {r[f't_{key}']:5.2f}, "
                  f"p {r[f'p_{key}']:.3f})  95% [{r[f'lo_{key}']:.3f}, {r[f'hi_{key}']:.3f}]")
    path = write_table(full, recent)
    print(f"\nwrote {path.relative_to(project_root())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
