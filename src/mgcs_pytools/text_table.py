"""Text catalogs: how the columns are separated, and where their names and the data are.

Used by :mod:`mgcs_pytools.io`. The beginning of the file is examined to find the layout,
every row is checked against it, and the values are then read with pandas. A row that does
not fit is an error: reading it anyway would put values in the wrong columns.
"""

from __future__ import annotations

import bz2
import csv
import gzip
import lzma
import re
import warnings
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO, NamedTuple, cast

import pandas as pd

SEPARATORS: dict[str, str] = {
    "space": " ",
    "tab": "\t",
    "comma": ",",
    "semicolon": ";",
    "pipe": "|",
}
"""Separators of :class:`TextLayout`; ``"space"`` is any run of spaces and tabs."""

_SAMPLE_LINES = 3000
_TAIL = 30
_COMMENTS = ("#", "!", "%")
_MISSING = ("INDEF", "--", "---", "...", "null", "NULL", "nan", "NaN", "NAN", "None", "N/A", "NA")
_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?")
_DECIMAL_COMMA = re.compile(r"[+-]?\d*,\d+([eE][+-]?\d+)?")
_RULE = re.compile(r"[-=+]+")
_NOT_A_NAME = re.compile(  # units in brackets, "h:m:s", types and Fortran formats
    r"[\[(].*[\])]|\W*|\"?[a-z]+:[a-z]+:[a-z]+\"?|[aifed]\d+(\.\d+)?"
    r"|mags?|degrees?|pix(els?)?|counts?|double|float\d*|real|int(eger)?\d*|long|char|str(ing)?",
    re.IGNORECASE,
)
_SEXTRACTOR = re.compile(r"#\s*(\d+)\s+([A-Za-z_]\S*)")
_ALLSTAR_NAMES = ["ID", "X", "Y", "MAG", "MERR", "MSKY", "NITER", "CHI", "SHARPNESS"]


@dataclass(frozen=True)
class TextLayout:
    """Layout of a text catalog; what is None is found automatically.

    Attributes
    ----------
    separator : str or None
        One of :data:`SEPARATORS`: ``"space"``, ``"tab"``, ``"comma"``, ``"semicolon"`` or
        ``"pipe"``.
    header_line : int or None
        Line with the column names (the first line of the file is 1); 0 if the file has no
        names: the columns are then called ``col1``, ``col2``...
    data_line : int or None
        First line with data.
    """

    separator: str | None = None
    header_line: int | None = None
    data_line: int | None = None

    def __post_init__(self) -> None:
        """Validate the values."""
        if self.separator is not None and self.separator not in SEPARATORS:
            raise ValueError(f"Unknown separator {self.separator!r}; use one of {[*SEPARATORS]}.")
        if self.header_line is not None and self.header_line < 0:
            raise ValueError("The line of the column names must be 1 or more (0: no names).")
        if self.data_line is not None and self.data_line <= (self.header_line or 0):
            raise ValueError("The data must start after the line of the column names.")

    @property
    def is_automatic(self) -> bool:
        """True if everything has to be found."""
        return self == TextLayout()


class _Line(NamedTuple):
    """A line of the file split into fields."""

    number: int
    fields: list[str]


@dataclass(frozen=True)
class _Table:
    """Complete description of a text table."""

    layout: TextLayout
    names: list[str]
    decimal: str
    numeric: list[bool]
    """Whether each column looks like numbers in the first rows."""
    standard: bool = False
    """True if the header follows the standard of a program."""


# ---------------------------------------------------------------------------- lines
def open_catalog(path: Path) -> IO[bytes]:
    """Open a file for reading, decompressed if it is gzip, bzip2 or xz (by content)."""
    with path.open("rb") as fh:
        head = fh.read(6)
    openers: dict[bytes, Callable[[Path], object]] = {
        b"\x1f\x8b": gzip.open,
        b"BZh": bz2.open,
        b"\xfd7zXZ\x00": lzma.open,
    }
    for signature, opener in openers.items():
        if head.startswith(signature):
            return cast("IO[bytes]", opener(path))
    return path.open("rb")


def first_lines(path: Path, n: int = _SAMPLE_LINES) -> list[str]:
    """First ``n`` lines of a text file.

    Raises
    ------
    ValueError
        If the file is binary.
    """
    with open_catalog(path) as fh:
        raw = [line for line, _ in zip(fh, range(n), strict=False)]
    if any(b"\0" in line for line in raw):
        raise ValueError(f"{path.name} is not a text catalog, nor a supported binary format.")
    lines = [line.decode("utf-8", errors="replace").rstrip("\r\n") for line in raw]
    if lines:
        lines[0] = lines[0].removeprefix("\ufeff")
    return lines


def is_comment(line: str) -> bool:
    """True for the lines that start with a comment character."""
    return line.lstrip().startswith(_COMMENTS)


def _uncomment(line: str) -> str:
    return line.lstrip().lstrip("".join(_COMMENTS)) if is_comment(line) else line


def _split(line: str, separator: str) -> list[str]:
    """Fields of a line."""
    if separator == "space":
        line = " ".join(line.split())
        if '"' not in line:
            return line.split()
    char = SEPARATORS[separator]
    if '"' not in line:
        return [value.strip() for value in line.split(char)]
    reader = csv.reader([line], delimiter=char, skipinitialspace=True)
    return [value.strip() for value in next(reader)]


# ---------------------------------------------------------------------------- standards
def standard_format(lines: list[str]) -> str | None:
    """Astropy format of the tables whose header follows a standard (None for the others)."""
    first = next((line for line in lines if line.strip()), "")
    if first.startswith("# %ECSV"):
        return "ascii.ecsv"
    if first.startswith(("#K ", "#N ")):
        return "ascii.daophot"  # IRAF
    if any(line.startswith("Byte-by-byte Description") for line in lines):
        return "ascii.cds"  # also the machine-readable tables of the AAS journals
    table = [line for line in lines if line.strip() and not line.startswith("\\")]
    if table and table[0].startswith("|"):
        row = next((line for line in table if not line.startswith("|")), None)
        if row is not None and "|" not in row:
            return "ascii.ipac"
    return None


def _special_table(path: Path, lines: list[str]) -> _Table | None:
    """Tables written by SExtractor and by the DAOPHOT programs of Stetson."""
    rows = [i for i, line in enumerate(lines, 1) if line.strip() and not is_comment(line)]
    if not rows:
        return None
    indexed = [m for m in map(_SEXTRACTOR.match, lines[: rows[0] - 1]) if m]
    if indexed and int(indexed[0].group(1)) == 1:
        layout = TextLayout("space", 0, rows[0])
        width = len(_split(lines[rows[0] - 1], "space"))
        names = _sextractor_names([(int(m.group(1)), m.group(2)) for m in indexed], width)
    elif lines[rows[0] - 1].split()[:3] == ["NL", "NX", "NY"] and len(rows) > 2:
        layout = TextLayout("space", 0, rows[2])
        width = len(_split(lines[rows[2] - 1], "space"))
        allstar = path.name.lower().removesuffix(".gz").endswith((".als", ".alf", ".nst"))
        names = _ALLSTAR_NAMES if allstar and width == 9 else _numbered(width)
    else:
        return None
    sample = [_Line(i, _split(lines[i - 1], "space")) for i in rows if i >= (layout.data_line or 1)]
    numeric = _numeric_columns(sample[:_TAIL], width, ".")
    return _Table(layout, names, ".", numeric, standard=True)


def _sextractor_names(indexed: list[tuple[int, str]], width: int) -> list[str]:
    """Names of the columns; a vector takes the columns up to the next name."""
    names: list[str] = []
    ends = [number for number, _ in indexed[1:]] + [max(width, indexed[-1][0]) + 1]
    for (start, name), end in zip(indexed, ends, strict=True):
        names += [name] + [f"{name}_{i}" for i in range(1, end - start)]
    return names


# ---------------------------------------------------------------------------- detection
def _numbered(width: int) -> list[str]:
    return [f"col{i}" for i in range(1, width + 1)]


def _is_number(value: str, decimal: str) -> bool:
    if decimal == "," and _DECIMAL_COMMA.fullmatch(value):
        return True
    return _NUMBER.fullmatch(value) is not None


def _is_rule(fields: list[str]) -> bool:
    """True for a line of dashes under the names."""
    return any(fields) and all(_RULE.fullmatch(value) or not value for value in fields)


def _is_units(fields: list[str]) -> bool:
    """True if the fields are all units, types or formats instead of names."""
    from astropy.units import Unit

    def is_unit(value: str) -> bool:
        if _NOT_A_NAME.fullmatch(value):
            return True
        try:
            Unit(value)
        except (ValueError, TypeError):
            return False
        return True

    return all(is_unit(value) for value in fields)


def _width(rows: list[str], separator: str) -> tuple[int, float]:
    """Most common number of fields, and the fraction of the rows that have it."""
    counts = Counter(len(_split(row, separator)) for row in rows)
    width, n = max(counts.items(), key=lambda item: (item[1], item[0]))
    return width, n / len(rows)


def _find_separator(rows: list[str], fmt: str) -> str:
    """Separator that gives the same number of fields in the rows and in the first line."""
    tail = rows[-_TAIL:]
    widths = {}
    for separator in ("semicolon", "pipe", "comma", "tab", "space"):
        width, fraction = _width(tail, separator)
        if width > 1 and fraction >= 0.5:
            widths[separator] = width
    matching = {s: w for s, w in widths.items() if len(_split(rows[0], s)) == w}
    expected = {"csv": "comma", "tsv": "tab"}.get(fmt, "space")
    for found in (matching, widths):
        if "tab" in found and fmt != "tsv" and found.get("space", 0) > found["tab"]:
            del found["tab"]  # columns separated by both spaces and tabs
        if found:
            return expected if fmt == "tsv" and expected in found else next(iter(found))
    return expected


def _find_decimal(rows: list[_Line], separator: str) -> str:
    """Decimal mark: a comma only if no value has a point."""
    if separator not in ("semicolon", "tab"):
        return "."
    values = [value for row in rows for value in row.fields]
    points = any("." in value and _NUMBER.fullmatch(value) for value in values)
    commas = any(_DECIMAL_COMMA.fullmatch(value) for value in values)
    return "," if commas and not points else "."


def _numeric_columns(rows: list[_Line], width: int, decimal: str) -> list[bool]:
    """Columns with a number in at least half of the rows."""
    rows = [row for row in rows if len(row.fields) == width]
    counts = [sum(_is_number(row.fields[i], decimal) for row in rows) for i in range(width)]
    return [count > 0 and 2 * count >= len(rows) for count in counts]


def _find_data(rows: list[_Line], width: int, decimal: str) -> int | None:
    """Index of the first row with data (None if no row has numbers)."""
    counts = [sum(_is_number(value, decimal) for value in row.fields) for row in rows]
    typical = sorted(c for c in counts[-_TAIL:] if c)
    if not typical:
        return None
    expected = typical[len(typical) // 2]
    for i, (row, n_numbers) in enumerate(zip(rows, counts, strict=True)):
        if _is_rule(row.fields):
            continue
        n_missing = sum(value in _MISSING for value in row.fields)
        fits = len(row.fields) == width or 2 * n_numbers > len(row.fields)
        if n_numbers and fits and 2 * (n_numbers + n_missing) > expected:
            # a row with few numbers after the names is data too: never skip it
            after = next((j for j in range(1, i) if counts[j] and _named(rows[:j], width)), i)
            return min(i, after)
    return None


def _named(rows: list[_Line], width: int) -> bool:
    """True if one of the rows can be the column names."""
    return any(len(row.fields) == width and not _is_rule(row.fields) for row in rows)


def _pick_names(lines: list[_Line], width: int, blank: int, decimal: str) -> _Line | None:
    """Line with the column names among those before the data (the nearest block first)."""
    widths = (width, width - blank)
    candidates = [
        line
        for line in lines
        if len(line.fields) in widths
        and any(line.fields)
        and not _is_rule(line.fields)
        and not any(_is_number(value, decimal) for value in line.fields)
    ]
    if not candidates:
        return None
    block = [candidates[-1]]
    ruled = any(_is_rule(ln.fields) and len(ln.fields) in widths for ln in lines)
    for line in reversed(candidates[:-1]):
        if line.number != block[0].number - 1:
            break
        block.insert(0, line)
    if ruled:  # names, units and a line of dashes, as in the VizieR tables
        return block[0]
    names = [line for line in block if not _is_units(line.fields)]
    return names[-1] if names else block[0]


def _trailing_comments(lines: list[str], stop: int, separator: str) -> list[_Line]:
    """Comment lines before line ``stop``, split into fields."""
    return [
        _Line(i, _split(_uncomment(line), separator))
        for i, line in enumerate(lines[: stop - 1], 1)
        if is_comment(line) and _uncomment(line).strip()
    ]


def find_table(path: Path, fmt: str, layout: TextLayout) -> _Table:
    """Find what ``layout`` leaves unspecified.

    Raises
    ------
    ValueError
        If the file has no rows, or its column names do not match the rows.
    """
    lines = first_lines(path)
    if layout.is_automatic:
        special = _special_table(path, lines)
        if special is not None:
            return special
    if (layout.header_line or 0) > len(lines):
        raise ValueError(f"{path.name} has no line {layout.header_line} for the column names.")
    start = layout.data_line or (layout.header_line or 0) + 1
    content = [
        (i, line) for i, line in enumerate(lines, 1) if line.strip() and not is_comment(line)
    ]
    body = [(i, line) for i, line in content if i >= start]
    if not body and not content:
        raise ValueError(f"{path.name} has no rows.")
    texts = [line for _, line in body or content]
    separator = layout.separator or _find_separator(texts, fmt)
    rows = [_Line(i, _split(line, separator)) for i, line in body]
    width = _width(texts[-_TAIL:], separator)[0]
    decimal = _find_decimal(rows[-_TAIL:], separator)
    if layout.data_line is None:
        first = _find_data(rows, width, decimal)
        if first is None:  # only text: the names are in the first line, unless given
            first = 0 if layout.header_line is not None else 1
        data_line = rows[first].number if first < len(rows) else len(lines) + 1
    else:
        data_line = layout.data_line
    data = [row for row in rows if row.number >= data_line]
    layout = replace(layout, separator=separator, data_line=data_line)
    layout, names = _column_names(path, lines, layout, data[-_TAIL:], width, decimal)
    return _Table(layout, names, decimal, _numeric_columns(data[-_TAIL:], width, decimal))


def _column_names(
    path: Path, lines: list[str], layout: TextLayout, data: list[_Line], width: int, decimal: str
) -> tuple[TextLayout, list[str]]:
    """Layout with the line of the names, and the names of the ``width`` columns."""
    separator, stop = layout.separator or "space", layout.data_line or 1
    if layout.header_line == 0:
        return layout, _numbered(width)
    blank = 0  # empty columns at the end, from separators that close the rows
    full = [row.fields for row in data if len(row.fields) == width]
    while full and blank < width and not any(fields[width - blank - 1] for fields in full):
        blank += 1
    if layout.header_line is not None:
        text = _uncomment(lines[layout.header_line - 1])
        chosen: _Line | None = _Line(layout.header_line, _split(text, separator))
    else:
        before = [
            _Line(i, _split(line, separator))
            for i, line in enumerate(lines[: stop - 1], 1)
            if line.strip() and not is_comment(line)
        ]
        chosen = _pick_names(before, width, blank, decimal)
        if chosen is None or _is_units(chosen.fields):
            comments = _trailing_comments(lines, stop, separator)
            chosen = _pick_names(_last_block(comments, width), width, blank, decimal) or chosen
        if chosen is None:
            before = [line for line in before if not _is_rule(line.fields)]
            chosen = before[-1] if before else None  # a wrong number of names: an error
    if chosen is None:
        return replace(layout, header_line=0), _numbered(width)
    if len(chosen.fields) not in (width, width - blank):
        raise ValueError(
            f"{path.name}: line {chosen.number} has {len(chosen.fields)} column names, but the "
            f"rows have {width} values. Check the separator and the line of the column names."
        )
    names = chosen.fields + [""] * (width - len(chosen.fields))
    return replace(layout, header_line=chosen.number), names


def _last_block(comments: list[_Line], width: int) -> list[_Line]:
    """Comments nearest to the data, from the last one that can hold the names."""
    while comments and (_is_rule(comments[-1].fields) and len(comments[-1].fields) != width):
        comments = comments[:-1]
    block: list[_Line] = []
    for line in reversed(comments):
        if len(line.fields) != width:
            break
        block.insert(0, line)
    return block


# ---------------------------------------------------------------------------- reading
def _check_rows(path: Path, table: _Table) -> list[int]:
    """Check the number of values of every row; return the comment lines among them.

    With a separator, the missing values at the end of a row are left empty; with spaces
    they cannot be told from a blank value inside the row, which would shift the others.
    """
    separator, width = table.layout.separator or "space", len(table.names)
    char = SEPARATORS[separator].encode()
    comments, quoted = [], False
    marks = tuple(c.encode() for c in _COMMENTS)
    with open_catalog(path) as fh:
        for number, line in enumerate(fh, 1):
            if number < (table.layout.data_line or 1):
                continue
            if not quoted and line.lstrip().startswith(marks):
                comments.append(number)
                continue
            if separator != "space" and line.count(b'"') % 2:  # a value over several lines
                quoted = not quoted
                continue
            if quoted or not line.strip():
                continue
            if b'"' in line:
                n = len(_split(line.decode("utf-8", errors="replace").rstrip("\r\n"), separator))
            else:
                n = len(line.split()) if separator == "space" else line.count(char) + 1
            if n > width or (n < width and separator == "space"):
                raise ValueError(
                    f"{path.name}: line {number} has {n} values, but there are {width} columns."
                )
    return comments


def read_text_table(
    path: Path, table: _Table, clean_names: Callable[[list[str]], list[str]]
) -> pd.DataFrame:
    """Read the rows of a text catalog.

    Parameters
    ----------
    path : pathlib.Path
        Catalog.
    table : _Table
        Result of :func:`find_table`.
    clean_names : callable
        Function that makes the column names unique.
    """
    comments = _check_rows(path, table)
    separator = table.layout.separator or "space"
    names = clean_names([name or f"col{i}" for i, name in enumerate(table.names, 1)])
    with open_catalog(path) as fh:
        df = pd.read_csv(
            fh,
            sep=r"\s+" if separator == "space" else SEPARATORS[separator],
            header=None,
            names=names,
            index_col=False,
            skiprows=[*range((table.layout.data_line or 1) - 1), *(i - 1 for i in comments)],
            skipinitialspace=True,
            na_values=list(_MISSING),
            decimal=table.decimal,
            encoding="utf-8-sig",
            encoding_errors="replace",
            low_memory=False,
        )
    unnamed = [n for n, name in zip(names, table.names, strict=True) if not name]
    df = df.drop(columns=[name for name in unnamed if df[name].isna().all()])
    numeric = dict(zip(names, table.numeric, strict=True))
    for name in df.columns:
        if not pd.api.types.is_numeric_dtype(df[name]) and len(df):
            df[name] = _clean_text(df[name], numeric[name])
    return df


def _clean_text(column: pd.Series, expect_numbers: bool) -> pd.Series:
    """Strip the values; convert them if the column should have numbers, or warn."""
    text = column.str.strip()
    text = text.mask(text.isin(["", *_MISSING]))
    if not expect_numbers:
        return text
    numbers = pd.to_numeric(text.str.replace("[dD]", "E", regex=True), errors="coerce")
    wrong = text[text.notna() & numbers.isna()]
    if wrong.empty:
        return numbers.astype(float)
    warnings.warn(
        f"Column {column.name!r} is read as text, because it contains {str(wrong.iloc[0])!r}.",
        stacklevel=2,
    )
    return text
