"""Reading, inspecting and writing star catalogs.

Supported formats:

- ``"csv"``, ``"tsv"`` and ``"ascii"``: text. The separator (spaces, tabs, commas,
  semicolons or vertical bars), the line of the column names and the first row are found
  automatically, or given with :class:`TextLayout`. Comments and lines of units are skipped,
  and the ``(N)`` suffixes of the names (``ra(1) dec(2) ...``) are removed. The tables of
  VizieR, SExtractor and DAOPHOT, and the CDS, AAS machine-readable, IPAC and ECSV formats
  are recognized;
- ``"votable"``: VOTable;
- ``"fits"``: FITS binary or ASCII table extensions (also gzipped);
- ``"hdf5"``: tables written by astropy (read with h5py) or by pandas (``HDFStore``,
  requires the optional ``tables`` package).

The format is taken from the content of the file and from its extension. Text files can be
compressed (gzip, bzip2 or xz).

Example
-------
>>> info = inspect_catalog("cluster.cat")             # doctest: +SKIP
>>> cat = read_catalog("cluster.cat")                 # doctest: +SKIP
>>> target = select_rows(cat, "mag1 > 0 and flag == 1")     # doctest: +SKIP
"""

from __future__ import annotations

import logging
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from .text_table import (
    TextLayout,
    find_table,
    first_lines,
    is_comment,
    open_catalog,
    read_text_table,
    standard_format,
)

if TYPE_CHECKING:
    from astropy.table import Table

logger = logging.getLogger(__name__)

CatalogFormat = Literal["csv", "tsv", "ascii", "votable", "fits", "hdf5"]
FORMATS: tuple[str, ...] = ("csv", "tsv", "ascii", "votable", "fits", "hdf5")
TEXT_FORMATS: tuple[str, ...] = ("csv", "tsv", "ascii")
"""Formats read with a :class:`TextLayout`."""

_EXTENSIONS: dict[str, str] = {
    ".csv": "csv",
    ".tsv": "tsv",
    ".tab": "tsv",
    ".txt": "ascii",
    ".dat": "ascii",
    ".cat": "ascii",
    ".vot": "votable",
    ".votable": "votable",
    ".fits": "fits",
    ".fit": "fits",
    ".fts": "fits",
    ".h5": "hdf5",
    ".hdf5": "hdf5",
    ".hdf": "hdf5",
}
_HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"
_INDEX_SUFFIX = re.compile(r"\(\d+\)$")


@dataclass
class CatalogInfo:
    """Summary of a catalog file, used to let the user pick a table and the columns.

    Attributes
    ----------
    path : pathlib.Path
        File path.
    format : str
        Detected format.
    tables : list of str
        Tables available in the file (FITS extensions or HDF5 datasets); empty for text
        formats.
    table : str or None
        Table described by ``columns`` and ``n_rows``.
    columns : list of str
        Column names (cleaned as by :func:`read_catalog`).
    n_rows : int
        Number of rows.
    """

    path: Path
    format: str
    tables: list[str] = field(default_factory=list)
    table: str | None = None
    columns: list[str] = field(default_factory=list)
    n_rows: int = 0


# ---------------------------------------------------------------------------- format
def detect_format(path: str | Path) -> str:
    """Detect the catalog format from the extension, or from the content.

    Parameters
    ----------
    path : str or pathlib.Path
        File path.

    Returns
    -------
    str
        One of :data:`FORMATS`.
    """
    path = Path(path)
    if path.is_file():
        by_content = _binary_format(path)
        if by_content is not None:  # e.g. the FITS tables that SExtractor calls .cat
            return by_content
    suffixes = [s.lower() for s in path.suffixes]
    if suffixes and suffixes[-1] in (".gz", ".bz2", ".xz"):
        suffixes = suffixes[:-1]
    if suffixes and suffixes[-1] in _EXTENSIONS:
        return _EXTENSIONS[suffixes[-1]]
    return _sniff_text_format(path)


def _binary_format(path: Path) -> str | None:
    """Format of the files that start with a signature (None for the others)."""
    with open_catalog(path) as fh:
        head = fh.read(1024)
    if head.startswith(_HDF5_SIGNATURE):
        return "hdf5"
    if head.startswith(b"SIMPLE  ="):
        return "fits"
    return "votable" if b"<VOTABLE" in head.upper() else None


def _sniff_text_format(path: Path) -> str:
    """Guess the kind of text table from its first line that is not a comment."""
    lines = first_lines(path)
    first = next((line for line in lines if line.strip() and not is_comment(line)), "")
    if standard_format(lines) is not None:
        return "ascii"
    if "\t" in first.strip() and " " not in first.strip():
        return "tsv"
    return "csv" if "," in first else "ascii"


# ---------------------------------------------------------------------------- columns
def clean_column_names(names: list[str]) -> list[str]:
    """Strip ``(N)`` index suffixes and make the names unique.

    Duplicated names get ``.1``, ``.2``... suffixes (as pandas does) and a warning.

    Parameters
    ----------
    names : list of str
        Original column names.

    Returns
    -------
    list of str
        Cleaned names.
    """
    cleaned = [_INDEX_SUFFIX.sub("", str(n).strip()) or str(n).strip() for n in names]
    seen: dict[str, int] = {}
    unique = []
    for name in cleaned:
        if name in seen:
            seen[name] += 1
            new = f"{name}.{seen[name]}"
            warnings.warn(f"Duplicated column {name!r} renamed to {new!r}.", stacklevel=3)
            unique.append(new)
        else:
            seen[name] = 0
            unique.append(name)
    return unique


# ---------------------------------------------------------------------------- reading
def read_catalog(
    path: str | Path,
    format: str | None = None,
    table: str | None = None,
    columns: list[str] | None = None,
    layout: TextLayout | None = None,
) -> pd.DataFrame:
    """Read a catalog into a DataFrame.

    Parameters
    ----------
    path : str or pathlib.Path
        File path.
    format : str or None, optional
        One of :data:`FORMATS`; detected when None. Default is None.
    table : str or None, optional
        FITS extension (name or index) or HDF5 dataset path; the first table when None.
    columns : list of str or None, optional
        Columns to keep (after name cleaning). Default is None (all).
    layout : TextLayout or None, optional
        Separator, line of the column names and first row of a text catalog, for the files
        that are not read correctly without it. Default is None (found automatically).

    Returns
    -------
    pandas.DataFrame
        The catalog, with cleaned and unique column names and a default RangeIndex.

    Raises
    ------
    ValueError
        If the format is unknown, a requested column is missing, or the rows of a text
        catalog do not have as many values as the column names.
    FileNotFoundError
        If the file does not exist.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Catalog not found: {path}")
    fmt = format or detect_format(path)
    if fmt in TEXT_FORMATS:
        df = _read_text(path, fmt, layout or TextLayout())
    elif fmt == "votable":
        df = _read_votable(path)
    elif fmt == "fits":
        df = _read_fits(path, table)
    elif fmt == "hdf5":
        df = _read_hdf5(path, table)
    else:
        raise ValueError(f"Unknown catalog format {fmt!r}; use one of {FORMATS}.")
    df.columns = clean_column_names(list(df.columns))
    if columns is not None:
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise ValueError(f"Columns not found in {path.name}: {missing}")
        df = df[columns]
    return df.reset_index(drop=True)


def _read_text(path: Path, fmt: str, layout: TextLayout) -> pd.DataFrame:
    """Text table: a standard format read by astropy, or any other with its layout."""
    standard = standard_format(first_lines(path)) if layout.is_automatic else None
    if standard is None:
        table = find_table(path, fmt, layout)
        if table.layout.header_line == 0 and layout.header_line is None and not table.standard:
            message = f"{path.name}: no column names found; the columns are called col1, col2..."
            warnings.warn(message, stacklevel=3)
        return read_text_table(path, table, clean_column_names)
    from astropy.table import Table

    return _to_dataframe(Table.read(path, format=standard, guess=False))


def find_layout(
    path: str | Path, format: str | None = None, layout: TextLayout | None = None
) -> TextLayout | None:
    """Layout used to read a text catalog.

    Parameters
    ----------
    path : str or pathlib.Path
        File path.
    format : str or None, optional
        One of :data:`FORMATS`; detected when None. Default is None.
    layout : TextLayout or None, optional
        Known part of the layout. Default is None.

    Returns
    -------
    TextLayout or None
        The complete layout (``header_line`` is 0 if there are no column names); None for
        the formats that do not need it.
    """
    path = Path(path)
    fmt = format or detect_format(path)
    layout = layout or TextLayout()
    if fmt not in TEXT_FORMATS:
        return None
    if layout.is_automatic and standard_format(first_lines(path)) is not None:
        return None
    table = find_table(path, fmt, layout)
    return None if table.standard else table.layout


def _read_votable(path: Path) -> pd.DataFrame:
    """First table of a VOTable file."""
    from astropy.io.votable import parse_single_table

    with open_catalog(path) as fh:
        return _to_dataframe(parse_single_table(fh).to_table(use_names_over_ids=True))


def _to_dataframe(table: Table) -> pd.DataFrame:
    """DataFrame of an astropy table, dropping multidimensional columns."""
    multidim = [name for name in table.colnames if table[name].ndim > 1]
    if multidim:
        warnings.warn(f"Multidimensional columns skipped: {multidim}", stacklevel=3)
        table.remove_columns(multidim)
    return _native_byteorder(table.to_pandas())


def _read_fits(path: Path, table: str | None) -> pd.DataFrame:
    """FITS table extension."""
    from astropy.table import Table

    hdu = _fits_hdu_key(table if table is not None else _fits_tables(path)[0])
    return _to_dataframe(Table.read(path, hdu=hdu, format="fits"))


def _fits_hdu_key(table: str) -> int | str:
    """FITS extension given as name or index."""
    return int(table) if str(table).isdigit() else table


def _fits_tables(path: Path) -> list[str]:
    """Names (or indices) of the table extensions of a FITS file."""
    from astropy.io import fits

    with fits.open(path) as hdul:
        tables = [
            hdu.name if hdu.name and hdul.index_of(hdu.name) == i else str(i)
            for i, hdu in enumerate(hdul)
            if isinstance(hdu, (fits.BinTableHDU, fits.TableHDU))
        ]
    if not tables:
        raise ValueError(f"No table extension found in {path.name}")
    return tables


def _read_hdf5(path: Path, table: str | None) -> pd.DataFrame:
    """HDF5 table written by astropy or by pandas."""
    tables = _hdf5_tables(path)
    if not tables:
        raise ValueError(f"No table found in {path.name}")
    key = table or tables[0]
    if _is_pandas_hdf5(path, key):
        try:
            return pd.read_hdf(path, key=key)
        except ImportError as exc:
            raise ImportError(
                f"{path.name} was written by pandas (HDFStore): install the optional "
                "'tables' package to read it (pip install tables)."
            ) from exc
    from astropy.table import Table

    return _to_dataframe(Table.read(path, path=key, format="hdf5"))


def _hdf5_tables(path: Path) -> list[str]:
    """Tables of an HDF5 file: astropy compound datasets and pandas HDFStore groups."""
    import h5py

    tables: list[str] = []

    def visit(name: str, obj: object) -> None:
        if isinstance(obj, h5py.Group) and "pandas_type" in obj.attrs:
            tables.append("/" + name)
        elif isinstance(obj, h5py.Dataset) and obj.dtype.names and not _inside_pandas(obj):
            tables.append(name)

    with h5py.File(path, "r") as h5:
        h5.visititems(visit)
    return tables


def _inside_pandas(obj: object) -> bool:
    """True for datasets that belong to a pandas HDFStore group."""
    parent = getattr(obj, "parent", None)
    return parent is not None and "pandas_type" in parent.attrs


def _is_pandas_hdf5(path: Path, key: str) -> bool:
    """True if ``key`` is a pandas HDFStore group."""
    import h5py

    with h5py.File(path, "r") as h5:
        obj = h5.get(key)
        return obj is not None and "pandas_type" in obj.attrs


def _native_byteorder(df: pd.DataFrame) -> pd.DataFrame:
    """Convert big-endian numeric columns (FITS) to the native byte order."""
    for col in df.columns:
        values = df[col].to_numpy()
        if isinstance(values, np.ndarray) and values.dtype.byteorder not in ("=", "|"):
            df[col] = values.astype(values.dtype.newbyteorder("="))
    return df


# ---------------------------------------------------------------------------- inspection
def list_tables(path: str | Path, format: str | None = None) -> list[str]:
    """Tables of a FITS or HDF5 file (empty list for text formats).

    Parameters
    ----------
    path : str or pathlib.Path
        File path.
    format : str or None, optional
        Catalog format; detected when None.

    Returns
    -------
    list of str
        FITS extension names (or indices) or HDF5 dataset paths.
    """
    path = Path(path)
    fmt = format or detect_format(path)
    if fmt == "fits":
        return _fits_tables(path)
    if fmt == "hdf5":
        return _hdf5_tables(path)
    return []


def inspect_catalog(
    path: str | Path, format: str | None = None, table: str | None = None
) -> CatalogInfo:
    """Describe a catalog: format, tables, columns and number of rows.

    Parameters
    ----------
    path : str or pathlib.Path
        File path.
    format : str or None, optional
        Catalog format; detected when None.
    table : str or None, optional
        Table to describe (FITS/HDF5); the first one when None.

    Returns
    -------
    CatalogInfo
        The description.
    """
    path = Path(path)
    fmt = format or detect_format(path)
    tables = list_tables(path, fmt)
    chosen = table or (tables[0] if tables else None)
    df = read_catalog(path, fmt, chosen)
    return CatalogInfo(
        path=path,
        format=fmt,
        tables=tables,
        table=chosen,
        columns=list(df.columns),
        n_rows=len(df),
    )


# ---------------------------------------------------------------------------- writing
def write_catalog(
    df: pd.DataFrame, path: str | Path, format: str | None = None, overwrite: bool = False
) -> Path:
    """Write a catalog.

    Parameters
    ----------
    df : pandas.DataFrame
        Catalog to write.
    path : str or pathlib.Path
        Output path.
    format : str or None, optional
        One of :data:`FORMATS`; taken from the extension when None (default ``"csv"``).
    overwrite : bool, optional
        Replace an existing file. Default is False.

    Returns
    -------
    pathlib.Path
        The written path.

    Raises
    ------
    FileExistsError
        If the file exists and ``overwrite`` is False.
    ValueError
        If the format is unknown.
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass overwrite=True to replace it.")
    fmt = format or _EXTENSIONS.get(path.suffix.lower(), "csv")
    if fmt in ("csv", "tsv", "ascii"):
        sep = {"csv": ",", "tsv": "\t", "ascii": " "}[fmt]
        df.to_csv(path, sep=sep, index=False)
    elif fmt in ("fits", "hdf5", "votable"):
        from astropy.table import Table

        tab = Table.from_pandas(df.reset_index(drop=True))
        kwargs = {"path": "catalog", "serialize_meta": True} if fmt == "hdf5" else {}
        tab.write(path, format=fmt, overwrite=overwrite, **kwargs)
    else:
        raise ValueError(f"Unknown catalog format {fmt!r}; use one of {FORMATS}.")
    return path


# ---------------------------------------------------------------------------- selection
def select_rows(df: pd.DataFrame, query: str | None) -> pd.DataFrame:
    """Select rows with a pandas query expression (e.g. ``"mag1 > 0 and flag == 1"``).

    Column names that are not valid Python identifiers can be quoted with backticks.

    Parameters
    ----------
    df : pandas.DataFrame
        Catalog.
    query : str or None
        Expression; None or an empty string keeps all the rows.

    Returns
    -------
    pandas.DataFrame
        Selected rows (the original index is kept, so the rows can be traced back).

    Raises
    ------
    ValueError
        If the expression is invalid, with the reason in the message.
    """
    if query is None or not query.strip():
        return df
    try:
        return df.query(query, engine="python")
    except Exception as exc:  # pandas raises many exception types for bad expressions
        raise ValueError(f"Invalid row selection {query!r}: {exc}") from exc


def replace_sentinels(df: pd.DataFrame, sentinels: dict[str, float]) -> pd.DataFrame:
    """Replace "missing value" codes (e.g. errors = 10 or magnitudes = 0) with NaN.

    Parameters
    ----------
    df : pandas.DataFrame
        Catalog (not modified).
    sentinels : dict of str to float
        Column name -> value that means "missing".

    Returns
    -------
    pandas.DataFrame
        Copy of the catalog with NaN in place of the sentinel values.
    """
    out = df.copy()
    for col, value in sentinels.items():
        mask = out[col] == value
        if mask.any():
            logger.info(f"{int(mask.sum())} '{col}' values equal to {value} set to NaN")
        out.loc[mask, col] = np.nan
    return out


# ---------------------------------------------------------------------------- guessing
_COLUMN_PATTERNS: dict[str, tuple[str, ...]] = {
    "ra": (r"^ra$", r"^raj2000$", r"^ra_?deg$", r"^alpha_j2000$", r"^ra_icrs$", r"^ra_?j2000$"),
    "dec": (
        r"^dec$",
        r"^dej2000$",
        r"^decj2000$",
        r"^dec_?deg$",
        r"^delta_j2000$",
        r"^de_icrs$",
        r"^dec_icrs$",
        r"^dec_?j2000$",
    ),  # fmt: skip
    "x": (r"^x$", r"^x_?(pix|image|c)$", r"^xc"),
    "y": (r"^y$", r"^y_?(pix|image|c)$", r"^yc"),
}


def guess_columns(columns: list[str]) -> dict[str, str]:
    """Guess the spatial coordinate columns from common naming conventions.

    Parameters
    ----------
    columns : list of str
        Column names.

    Returns
    -------
    dict of str to str
        Mapping from ``"ra"``, ``"dec"``, ``"x"``, ``"y"`` to the first matching column
        (keys without a match are omitted). Magnitude columns are not guessed: their
        names are too survey specific.
    """
    guesses: dict[str, str] = {}
    for role, patterns in _COLUMN_PATTERNS.items():
        for pattern in patterns:
            match = next((c for c in columns if re.search(pattern, c, re.IGNORECASE)), None)
            if match is not None and match not in guesses.values():
                guesses[role] = match
                break
    return guesses
