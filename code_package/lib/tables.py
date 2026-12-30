"""Emit LaTeX tables in the manuscript's house style.

Every ``Table_*.tex`` in the paper is produced by code and none is edited by hand, so this
module is the single place where LaTeX is written. Analysis scripts assemble a table row by
row and call :meth:`Table.write`; the file that lands carries a header saying it was
generated and by which script.

House style: ``\\midrule`` opens and
closes the tabular, with no ``\\toprule`` or ``\\bottomrule``; grouped column headings are
underlined with ``\\cmidrule(lr)``; blocks of rows are separated by ``\\addlinespace``; the
caption is ``\\footnotesize`` and opens with a bold sentence naming the table.

Numbers are formatted here rather than by the caller, so that a value and the dash used for a
missing one line up in the same column. ``NaN`` and ``None`` always render as the placeholder
rather than as "nan".

Example::

    t = Table("lcccccc", caption="...", label="tab:example")
    t.group([("", 1), ("3-factor benchmark", 3), ("5-factor benchmark", 3)])
    t.header(["", "Unadj.", "Sector-wide", "Sector-adj."] * 2)
    t.rule()
    t.row("Median $|\\\\alpha|$ (\\\\%)", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dp=2)
    t.write(tables_dir() / "Table_example.tex", script="08_example.py")
"""

from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import pandas as pd

__all__ = ["tables_dir", "num", "pct", "count", "stars", "resized", "Table"]

#: Rendered in place of a missing value.
MISSING = "--"

#: Detects the column span of a ``\multicolumn`` cell.
_MULTICOLUMN = re.compile(r"\\multicolumn\s*\{\s*(\d+)\s*\}")


def tables_dir() -> Path:
    """Directory of the generated tables, ``Latex/TablesNew/``; created if missing."""
    from .raw_inputs import project_root

    path = project_root() / "Latex" / "TablesNew"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _missing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def num(value, dp: int = 2) -> str:
    """A number to ``dp`` decimal places, or the placeholder if it is missing."""
    if _missing(value):
        return MISSING
    return f"{float(value):.{dp}f}"


def pct(value, dp: int = 1, already_percent: bool = False) -> str:
    """A proportion as a percentage figure, without the percent sign.

    The sign belongs in the column heading, so that the column stays narrow. Pass
    ``already_percent`` for a value that is 12.3 rather than 0.123.
    """
    if _missing(value):
        return MISSING
    value = float(value)
    return f"{value if already_percent else value * 100:.{dp}f}"


def count(k, n=None) -> str:
    """``7`` or ``7 of 46``."""
    if _missing(k):
        return MISSING
    return f"{int(k)}" if n is None else f"{int(k)} of {int(n)}"


def stars(p, thresholds: Sequence[float] = (0.01, 0.05, 0.10)) -> str:
    """Significance markers, most stringent threshold first."""
    if _missing(p):
        return ""
    p = float(p)
    for i, cut in enumerate(sorted(thresholds)):
        if p < cut:
            return "*" * (len(thresholds) - i)
    return ""


def resized(rendered: str, width: str = r"\textwidth") -> str:
    """Wrap the tabular of a rendered table in ``\\resizebox`` so that it fits ``width``.

    For tables too wide for the text block at their natural size.
    """
    opening, closing = r"\begin{tabular}", r"\end{tabular}"
    head, _, rest = rendered.partition(opening)
    body, _, tail = rest.rpartition(closing)
    return head + f"\\resizebox{{{width}}}{{!}}{{" + opening + body + closing + "}" + tail


class Table:
    """A LaTeX table assembled row by row.

    Parameters
    ----------
    columns
        The tabular column specification, e.g. ``"lcccccc"``.
    caption
        Caption text. ``title`` is prepended in bold when given.
    label
        The ``\\label`` key, conventionally ``tab:something``.
    title
        Optional bold opening sentence of the caption.
    size
        Optional font-size command for the tabular, e.g. ``"scriptsize"`` for a table with
        one row per characteristic. Omitted, the document's size applies.
    """

    def __init__(
        self,
        columns: str,
        caption: str,
        label: str,
        title: str | None = None,
        placement: str = "t!",
        arraystretch: float = 1.05,
        size: str | None = None,
    ) -> None:
        self.columns = columns
        self.caption = caption
        self.label = label
        self.title = title
        self.placement = placement
        self.arraystretch = arraystretch
        self.size = size
        self._lines: List[str] = []
        self._width = len(columns.replace("|", "").replace("@{}", ""))

    # -- structure ---------------------------------------------------------------------
    def group(self, spans: Iterable[Tuple[str, int]], rule_skip_first: bool = True) -> "Table":
        """A row of grouped headings, each underlined with ``\\cmidrule(lr)``.

        ``spans`` is a sequence of ``(heading, n_columns)``. An empty heading spans its
        columns without a rule, which is how the stub column is left blank.
        """
        cells, rules, position = [], [], 1
        for heading, width in spans:
            if width < 1:
                raise ValueError(f"span for {heading!r} must cover at least one column")
            if heading:
                cells.append(f"\\multicolumn{{{width}}}{{c}}{{{heading}}}"
                             if width > 1 else heading)
                if not (rule_skip_first and position == 1):
                    rules.append(f"\\cmidrule(lr){{{position}-{position + width - 1}}}")
            else:
                cells.append("" if width == 1 else f"\\multicolumn{{{width}}}{{c}}{{}}")
            position += width
        if position - 1 != self._width:
            raise ValueError(
                f"spans cover {position - 1} columns, tabular has {self._width}")
        self._lines.append(" & ".join(cells) + r" \\")
        if rules:
            self._lines.append(" ".join(rules))
        return self

    def header(self, cells: Sequence[str]) -> "Table":
        """A plain header row."""
        return self.raw_row(cells)

    def row(self, label: str, values: Sequence, dp: int = 2, formatter=None) -> "Table":
        """A labelled row of numbers.

        ``formatter`` overrides the default, and receives one value at a time. Strings pass
        through untouched, so a pre-formatted cell can sit beside numeric ones.
        """
        fmt = formatter or (lambda v: num(v, dp))
        cells = [v if isinstance(v, str) else fmt(v) for v in values]
        return self.raw_row([label, *cells])

    @staticmethod
    def _spanned(cells: Sequence[str]) -> int:
        """Columns a row occupies, counting a ``\\multicolumn{n}`` cell as ``n``."""
        total = 0
        for cell in cells:
            match = _MULTICOLUMN.search(str(cell))
            total += int(match.group(1)) if match else 1
        return total

    def raw_row(self, cells: Sequence[str]) -> "Table":
        """A row given as finished cells.

        A cell may be a ``\\multicolumn{n}{...}{...}``, which counts as ``n`` columns toward
        the row width. Getting that wrong is the usual cause of "Extra alignment tab has been
        changed to \\cr", so it is checked here rather than at compile time.
        """
        spanned = self._spanned(cells)
        if spanned != self._width:
            raise ValueError(
                f"row spans {spanned} columns, tabular has {self._width}: {list(cells)}")
        self._lines.append(" & ".join(str(c) for c in cells) + r" \\")
        return self

    def raw(self, line: str) -> "Table":
        """A literal line, for anything this class does not cover."""
        self._lines.append(line)
        return self

    def rule(self) -> "Table":
        self._lines.append(r"\midrule")
        return self

    def space(self) -> "Table":
        self._lines.append(r"\addlinespace")
        return self

    def panel(self, name: str) -> "Table":
        """A left-aligned panel heading spanning the full width."""
        self._lines.append(
            f"\\multicolumn{{{self._width}}}{{l}}{{\\textit{{{name}}}}} \\\\")
        return self

    # -- output ------------------------------------------------------------------------
    def render(self, script: str | None = None) -> str:
        caption = self.caption if self.title is None else f"\\textbf{{{self.title}}} {self.caption}"
        provenance = [
            "% Generated file. Do not edit by hand; edit the script that writes it and rerun.",
        ]
        if script:
            provenance.append(f"% Produced by code_package/{script} on "
                              f"{_dt.date.today().isoformat()}.")
        body = "\n".join(self._lines)
        return "\n".join(provenance + [
            f"\\begin{{table}}[{self.placement}]",
            r"\centering",
            *([f"\\{self.size}"] if self.size else []),
            f"\\renewcommand{{\\arraystretch}}{{{self.arraystretch}}}",
            f"\\begin{{tabular}}{{{self.columns}}}",
            r"\midrule",
            body,
            r"\midrule",
            r"\end{tabular}",
            f"\\caption{{\\footnotesize {caption}}}",
            f"\\label{{{self.label}}}",
            r"\end{table}",
            "",
        ])

    def write(self, path: Path, script: str | None = None) -> Path:
        """Write the table, creating the directory if needed."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.render(script))
        return path
