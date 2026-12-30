"""The characteristics by category, written to ``Table_characteristics.tex``.

Lists every characteristic the build stage constructs, with its category, a short
description, the short name under which tables and figures show it, and the reference for its
construction, all read from ``config/characteristics.yaml``. The list is checked against the
characteristics stored in the panel by ``02_build_characteristics.py``, so the count in the
caption is the number built; the number in each sample is read from ``/meta/sample`` and
printed.

The table is set sideways in two blocks: the first two categories on the left, the other two
on the right.

Run from anywhere::

    python code_package/22_table_characteristics.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import tables as tb  # noqa: E402
from lib.labels import load_characteristics  # noqa: E402
from lib.raw_inputs import project_root  # noqa: E402

PANEL = "commodity_panel.h5"

#: Categories in the order of the table, and the block each is set in.
LEFT = ("Fundamental", "Trading frictions")
RIGHT = ("Past performance", "Downside risk and volatility")

#: Characteristics per category shown in the caption's description of each category.
CATEGORY_NOTES = {
    "Fundamental": "market exposures, basis measures, positioning data",
    "Trading frictions": "volume, turnover, liquidity measures",
    "Past performance": "momentum at various horizons, residual momentum, reversal, seasonality",
    "Downside risk and volatility": "higher moments, tail risk, beta variants",
}


def escape(text: str) -> str:
    return text.replace("_", r"\_")


def block(characteristics: dict, categories, first: int) -> List[list]:
    """Rows of one side of the table: a heading per category, then its characteristics."""
    rows, number = [], first
    for category in categories:
        rows.append(["heading", category])
        for key, entry in characteristics.items():
            if entry["category"] != category:
                continue
            rows.append([f"({number})", entry["description"], escape(entry["short"]),
                         f"\\cite{{{entry['source']}}}" if entry["source"] else ""])
            number += 1
    return rows


def main() -> int:
    characteristics = load_characteristics()
    with pd.HDFStore(project_root() / "Data" / PANEL, "r") as store:
        built = {k.split("/")[-1] for k in store.keys() if k.startswith("/characteristics/")}
        samples = store.select("/meta/sample").set_index("sample")
    missing = sorted(built - set(characteristics))
    extra = sorted(set(characteristics) - built)
    if missing or extra:
        raise KeyError(f"config/characteristics.yaml does not match the panel: "
                       f"missing {missing}, not built {extra}")
    unknown = {e["category"] for e in characteristics.values()} - set(LEFT + RIGHT)
    if unknown:
        raise KeyError(f"categories not placed in the table: {sorted(unknown)}")

    n_left = sum(e["category"] in LEFT for e in characteristics.values())
    left = block(characteristics, LEFT, 1)
    right = block(characteristics, RIGHT, n_left + 1)
    height = max(len(left), len(right))
    left += [None] * (height - len(left))
    right += [None] * (height - len(right))

    counts = samples["characteristics"].astype(int)
    caption = (
        f"This table lists the {len(characteristics)} characteristics used to construct test "
        "assets and risk factors. Characteristics are organized into four categories: "
        + "; ".join(f"{c} ({CATEGORY_NOTES[c]})" for c in LEFT + RIGHT)
        + ". For each characteristic, we report a brief definition, the abbreviation used "
        "throughout the paper, and the primary reference for its construction. Section IA.B "
        "of the Internet Appendix details the construction procedures."
    )
    table = tb.Table("clllcclll", caption=caption, label="tab:characteristics",
                     title="Commodity characteristics by category.", arraystretch=1.1)
    table.header([r"\#", "Definition", "Abbreviation", "Source", "",
                  r"\#", "Definition", "Abbreviation", "Source"])
    table.rule()
    for row_left, row_right in zip(left, right):
        cells, rules = [], []
        for side, row, columns in (("left", row_left, "2-4"), ("right", row_right, "7-9")):
            if side == "right":
                cells.append("")
            if row is None:
                cells += ["", "", "", ""]
            elif row[0] == "heading":
                cells += ["", rf"\multicolumn{{3}}{{l}}{{\textbf{{{row[1]}}}}}"]
                rules.append(rf"\cmidrule(lr){{{columns}}}")
            else:
                cells += row
        table.raw_row(cells)
        if rules:
            table.raw(" ".join(rules))

    rendered = table.render(script="22_table_characteristics.py")
    rendered = rendered.replace(r"\begin{table}[t!]", r"\begin{sidewaystable}[hp!]", 1)
    rendered = rendered.replace(r"\end{table}", r"\end{sidewaystable}", 1)
    path = tb.tables_dir() / "Table_characteristics.tex"
    path.write_text(tb.resized(rendered))
    print(f"{len(characteristics)} characteristics, {n_left} in the left block; sample "
          f"counts main {counts['main']}, extended {counts['extended']}, recent {counts['recent']}")
    print(f"wrote {path.relative_to(project_root())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
