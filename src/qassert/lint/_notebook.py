"""Jupyter notebooks for the linter: code cells as one module, with positions mapped back to cells.

A notebook is one program: an import in the first cell is in force in the last. So the code cells
are concatenated (in document order) and analysed as a single module; every position is then mapped
back to (cell, line in cell). Nothing is executed, outputs are never read.

IPython-only syntax is handled per cell: a cell that parses as Python is taken as is; otherwise
line magics (``%matplotlib inline``) and shell escapes (``!pip install``) are replaced by ``pass``
on the same line, and a cell magic that still runs the cell as Python (``%%time``) loses its first
line. Cells of another language (``%%bash``, ``%%writefile`` ...) are left out. A cell that still does
not parse is reported (QL900) and left out.
"""

from __future__ import annotations

import ast
import bisect
import json
import warnings
from dataclasses import dataclass, field
from typing import Any

#: Cell magics whose body is still Python executed in the notebook's namespace.
_PYTHON_CELL_MAGICS = frozenset({"time", "timeit", "capture", "prun", "debug", "python", "python3", "py"})

PARSE_FLAGS = ast.PyCF_ONLY_AST | ast.PyCF_ALLOW_TOP_LEVEL_AWAIT


class NotebookError(ValueError):
    pass


class NotPython(NotebookError):
    """The notebook's kernel language is not Python."""

    def __init__(self, language: str) -> None:
        super().__init__(f"the notebook's language is {language!r}, not Python")
        self.language = language


def notebook_language(nb: dict[str, Any]) -> str | None:
    meta = nb.get("metadata") if isinstance(nb.get("metadata"), dict) else {}
    for section, key in (("language_info", "name"), ("kernelspec", "language")):
        value = meta.get(section, {}).get(key) if isinstance(meta.get(section), dict) else None
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    return None


@dataclass
class Cell:
    index: int                 # position in the notebook's `cells` array (0-based)
    number: int                # 1-based position among all cells, as a reader counts them
    source: str                # the cell text as stored
    code: str                  # what is analysed (magics neutralised); same number of lines
    cell_id: str | None = None
    as_list: bool = True       # `source` was stored as a list of lines
    skipped: str | None = None  # reason the cell is not analysed
    error: tuple[int, int, str] | None = None  # (line, column, message) of a syntax error
    start_line: int = 0        # first line of the cell in the concatenated module (1-based)
    num_lines: int = 0
    physical_lines: list[int] = field(default_factory=list)  # line in the .ipynb file of each source line


def parse_python(source: str, filename: str = "<source>", *, top_level_await: bool = False) -> ast.Module:
    flags = PARSE_FLAGS if top_level_await else ast.PyCF_ONLY_AST
    with warnings.catch_warnings():  # e.g. SyntaxWarning for "\e" in the linted text: not ours to report
        warnings.simplefilter("ignore")
        try:
            return compile(source, filename, "exec", flags=flags, dont_inherit=True)  # type: ignore[return-value]
        except (MemoryError, RecursionError):
            # CPython's parser gives up on very deep nesting with one of these ("Parser stack overflowed")
            raise SyntaxError("too deeply nested to parse") from None


def _neutralise(source: str) -> tuple[str, str | None]:
    """Replace IPython-only lines; returns (code, reason the whole cell is skipped or None)."""
    lines = source.split("\n")
    out = list(lines)
    first = next((i for i, text in enumerate(lines) if text.strip()), None)
    if first is not None and lines[first].lstrip().startswith("%%"):
        magic = lines[first].lstrip()[2:].split(None, 1)[0] if lines[first].lstrip()[2:].strip() else ""
        if magic not in _PYTHON_CELL_MAGICS:
            return "\n".join("" for _ in lines), f"cell magic %%{magic}"
        out[first] = ""
    for i, text in enumerate(out):
        stripped = text.lstrip()
        if stripped.startswith(("%", "!")):
            out[i] = text[:len(text) - len(stripped)] + "pass"
    return "\n".join(out), None


def _cell_code(cell: Cell) -> None:
    try:
        parse_python(cell.source, top_level_await=True)
        cell.code = cell.source
        return
    except SyntaxError:
        pass
    code, skipped = _neutralise(cell.source)
    if skipped:
        cell.skipped, cell.code = skipped, ""
        return
    try:
        parse_python(code, top_level_await=True)
        cell.code = code
    except SyntaxError as exc:
        cell.error = (exc.lineno or 1, exc.offset or 1, exc.msg)
        cell.code = ""
    except ValueError as exc:  # e.g. null bytes
        cell.error = (1, 1, str(exc))
        cell.code = ""


def load(text: str) -> tuple[dict[str, Any], list[Cell]]:
    """Parse notebook JSON; returns the document and its code cells (in order)."""
    try:
        nb = json.loads(text)
    except ValueError as exc:
        raise NotebookError(f"not valid notebook JSON: {exc}") from None
    except RecursionError:
        raise NotebookError("not valid notebook JSON: nested too deeply") from None
    if not isinstance(nb, dict) or not isinstance(nb.get("cells"), list):
        raise NotebookError("not a Jupyter notebook in nbformat 4 (no top-level `cells` list)")
    language = notebook_language(nb)
    if language is not None and language not in ("python", "ipython", "python3"):
        raise NotPython(language)
    positions = source_line_positions(text)
    cells: list[Cell] = []
    for index, raw in enumerate(nb["cells"]):
        if not isinstance(raw, dict) or raw.get("cell_type") != "code":
            continue
        src = raw.get("source", "")
        as_list = isinstance(src, list)
        if as_list:
            if not all(isinstance(s, str) for s in src):
                raise NotebookError(f"cell {index + 1}: `source` is not a list of strings")
            source = "".join(src)
        elif isinstance(src, str):
            source = src
        else:
            raise NotebookError(f"cell {index + 1}: `source` is neither a string nor a list of strings")
        cell_id = raw.get("id") if isinstance(raw.get("id"), str) else None
        cell = Cell(index, index + 1, source, "", cell_id=cell_id, as_list=as_list)
        cell.num_lines = source.count("\n") + 1
        cell.physical_lines = _physical(positions.get(index), src, cell.num_lines)
        _cell_code(cell)
        cells.append(cell)
    return nb, cells


def _physical(found: list[int] | None, src: Any, num_lines: int) -> list[int]:
    """Line in the file of each source line of a cell ([] when the file could not be scanned)."""
    if not found:
        return []
    if isinstance(src, list):
        out: list[int] = []
        for element, line in zip(src, found):
            out.extend([line] * max(1, element.count("\n") if element.endswith("\n") else element.count("\n") + 1))
        while len(out) < num_lines:
            out.append(out[-1])
        return out[:num_lines]
    return [found[0]] * num_lines


def module_source(cells: list[Cell]) -> str:
    """Concatenate the analysable cells into one module and record where each starts."""
    parts: list[str] = []
    line = 1
    for cell in cells:
        cell.start_line = line
        if cell.skipped or cell.error or not cell.code.strip():
            continue
        code = cell.code if cell.code.endswith("\n") else cell.code + "\n"
        parts.append(code)
        line += code.count("\n")
    return "".join(parts)


def locate(cells: list[Cell], line: int) -> tuple[Cell, int] | None:
    """Map a line of the concatenated module to (cell, line in cell)."""
    best: Cell | None = None
    for cell in cells:
        if cell.skipped or cell.error or not cell.code.strip():
            continue
        if cell.start_line <= line:
            best = cell
        else:
            break
    if best is None:
        return None
    return best, line - best.start_line + 1


def dump(nb: dict[str, Any], cells: list[Cell]) -> str:
    """The notebook as JSON with the cells' current ``source`` (nbformat's own layout: indent 1)."""
    for cell in cells:
        raw = nb["cells"][cell.index]
        raw["source"] = cell.source.splitlines(keepends=True) if cell.as_list else cell.source
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


# --------------------------------------------------------------------------------------------
# Where is each source line in the .ipynb file? (for SARIF, which points into the file itself)
# --------------------------------------------------------------------------------------------

class _Scanner:
    """Minimal JSON walker that records the file line of every string in ``cells[i].source``."""

    def __init__(self, text: str) -> None:
        self.t = text
        self.i = 0
        self.newlines = [i for i, ch in enumerate(text) if ch == "\n"]
        self.found: dict[int, list[int]] = {}

    def line(self, offset: int) -> int:
        return bisect.bisect_left(self.newlines, offset) + 1

    def ws(self) -> None:
        t, n = self.t, len(self.t)
        while self.i < n and t[self.i] in " \t\r\n":
            self.i += 1

    def string(self) -> None:
        t = self.t
        assert t[self.i] == '"'
        self.i += 1
        while t[self.i] != '"':
            self.i += 2 if t[self.i] == "\\" else 1
        self.i += 1

    def key(self) -> str:
        start = self.i
        self.string()
        return json.loads(self.t[start:self.i])

    def value(self, path: tuple) -> None:
        self.ws()
        ch = self.t[self.i]
        if ch == "{":
            self.i += 1
            self.ws()
            if self.t[self.i] == "}":
                self.i += 1
                return
            while True:
                self.ws()
                k = self.key()
                self.ws()
                assert self.t[self.i] == ":"
                self.i += 1
                self.value(path + (k,))
                self.ws()
                if self.t[self.i] == ",":
                    self.i += 1
                    continue
                assert self.t[self.i] == "}"
                self.i += 1
                return
        if ch == "[":
            self.i += 1
            self.ws()
            if self.t[self.i] == "]":
                self.i += 1
                return
            n = 0
            while True:
                self.value(path + (n,))
                n += 1
                self.ws()
                if self.t[self.i] == ",":
                    self.i += 1
                    continue
                assert self.t[self.i] == "]"
                self.i += 1
                return
        if ch == '"':
            if len(path) >= 3 and path[0] == "cells" and path[2] == "source" and len(path) in (3, 4):
                self.found.setdefault(path[1], []).append(self.line(self.i))
            self.string()
            return
        while self.i < len(self.t) and self.t[self.i] not in ",]} \t\r\n":
            self.i += 1


def source_line_positions(text: str) -> dict[int, list[int]]:
    """{cell index: [file line of each element of its ``source``]}; {} if the scan fails."""
    scanner = _Scanner(text)
    try:
        scanner.value(())
    except (AssertionError, IndexError, ValueError, RecursionError):
        return {}
    return scanner.found
