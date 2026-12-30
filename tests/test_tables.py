"""Verify the LaTeX table emitter against the manuscript's house style.

Run: ``python tests/test_tables.py``
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code_package"))
from lib import tables as tb  # noqa: E402

results = []


def report(name, ok, detail=""):
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:46s} {detail}")


# -- number formatting -----------------------------------------------------------------
report("num rounds to the requested places", tb.num(2.3456, 2) == "2.35")
report("pct scales a proportion", tb.pct(0.1234, 1) == "12.3")
report("pct leaves an already-percent value", tb.pct(12.34, 1, already_percent=True) == "12.3")
report("count renders k of n", tb.count(3, 10) == "3 of 10" and tb.count(3) == "3")

missing_ok = all(f == tb.MISSING for f in (
    tb.num(np.nan), tb.num(None), tb.pct(np.nan), tb.count(None)))
report("missing values render as the placeholder, never 'nan'", missing_ok,
       f"'{tb.MISSING}'")
report("a string cell passes through untouched",
       tb.Table("lc", "c", "l").row("x", ["1.00 ($p = 0.500$)"])._lines[-1]
       == r"x & 1.00 ($p = 0.500$) \\")

report("stars mark the tightest threshold first",
       (tb.stars(0.001), tb.stars(0.03), tb.stars(0.08), tb.stars(0.5), tb.stars(np.nan))
       == ("***", "**", "*", "", ""))

# -- structure -------------------------------------------------------------------------
t = tb.Table("lcccccc", caption="A caption.", label="tab:example", title="A title.")
t.group([("", 1), ("3-factor benchmark", 3), ("5-factor benchmark", 3)])
t.header(["", "Unadj.", "Sector-wide", "Sector-adj.", "Unadj.", "Sector-wide", "Sector-adj."])
t.rule()
t.row(r"Median $|\alpha|$ (\%)", [1.00, 2.00, 3.00, 4.00, 5.00, 6.00], dp=2)
t.space()
t.row(r"\# sign at 5\%", [1, 2, 3, 4, 5, 6], formatter=tb.count)
out = t.render(script="08_example.py")

report("opens and closes the tabular with midrule, not toprule",
       r"\toprule" not in out and r"\bottomrule" not in out
       and out.count(r"\midrule") == 3)
report("grouped headings get cmidrule, stub column does not",
       r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}" in out
       and r"\cmidrule(lr){1-1}" not in out)
report("caption carries the bold title then the text",
       r"\caption{\footnotesize \textbf{A title.} A caption.}" in out)
report("label and placement are emitted",
       r"\label{tab:example}" in out and r"\begin{table}[t!]" in out)
report("file announces that it is generated",
       out.startswith("% Generated file.") and "08_example.py" in out)
report("every body row ends in a LaTeX row break",
       all(line.rstrip().endswith(r"\\")
           for line in out.split("\n")
           if line and not line.startswith(("%", "\\begin", "\\end", "\\centering",
                                            "\\renewcommand", "\\midrule", "\\cmidrule",
                                            "\\addlinespace", "\\caption", "\\label"))))

# -- width checking ----------------------------------------------------------------------
def raises(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


report("a row of the wrong width is refused",
       raises(lambda: tb.Table("lccc", "c", "l").row("x", [1, 2])))
report("spans that do not cover the tabular are refused",
       raises(lambda: tb.Table("lcccccc", "c", "l").group([("", 1), ("A", 3)])))

# A multicolumn cell occupies several columns; counting it as one is what produces
# "Extra alignment tab has been changed to \cr" at compile time.
span_row = ["GRS, SW + SA",
            r"\multicolumn{3}{c}{1.00 ($p = 0.500$)}",
            r"\multicolumn{3}{c}{2.00 ($p = 0.250$)}"]
report("a multicolumn cell counts as the columns it spans",
       tb.Table("lcccccc", "c", "l").raw_row(span_row)._lines[-1].endswith(r"\\"))
report("a multicolumn row of the wrong span is still refused",
       raises(lambda: tb.Table("lcccccc", "c", "l").raw_row(
           ["a", r"\multicolumn{3}{c}{x}"])))

# -- writing -------------------------------------------------------------------------
tmp = Path(__file__).resolve().parent / "_tmp_table.tex"
try:
    t.write(tmp, script="08_example.py")
    written = tmp.read_text()
    report("write produces the same text as render", written == out)
finally:
    tmp.unlink(missing_ok=True)

report("tables_dir points at the directory the manuscript inputs",
       tb.tables_dir().name == "TablesNew")

print()
print("Table emitter matches the house style." if all(results) else "MISMATCH")
raise SystemExit(0 if all(results) else 1)
