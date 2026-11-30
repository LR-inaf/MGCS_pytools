"""Reading, inspecting and writing star catalogs.

Supported formats:

- ``"csv"``: comma-separated values;
- ``"tsv"``: tab-separated values;
- ``"ascii"``: whitespace-separated columns with a one-line header, as written by many
  HST reduction pipelines (e.g. ``ra(1) dec(2) m6061c(6) ...``: the ``(N)`` suffixes are
  removed); the header may start with ``#``;
- ``"fits"``: FITS binary or ASCII table extensions (also gzipped);
- ``"hdf5"``: tables written by astropy (read with h5py) or by pandas (``HDFStore``,
  requires the optional ``tables`` package).

The format is taken from the file extension or, failing that, from the file content.

Example
-------
>>> info = inspect_catalog("NGC6749.CAT.v1")          # doctest: +SKIP
>>> cat = read_catalog("NGC6749.CAT.v1")              # doctest: +SKIP
>>> target = select_rows(cat, "m6061c > 0 and oktot == 1")  # doctest: +SKIP
"""

from __future__ import annotations

import csv
import logging
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CatalogFormat = Literal["csv", "tsv", "ascii", "fits", "hdf5"]
FORMATS: tuple[str, ...] = ("csv", "tsv", "ascii", "fits", "hdf5")

_EXTENSIONS: dict[str, str] = {
    ".csv": "csv",
    ".tsv": "tsv",
    ".tab": "tsv",
    ".txt": "ascii",
    ".dat": "ascii",
    ".cat": "ascii",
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
    suffixes = [s.lower() for s in path.suffixes]
    if suffixes and suffixes[-1] == ".gz":
        suffixes = suffixes[:-1]
    if suffixes and suffixes[-1] in _EXTENSIONS:
        return _EXTENSIONS[suffixes[-1]]
    return _sniff_format(path)


def _sniff_format(path: Path) -> str:
    """Guess the format from the first bytes of the file."""
    with path.open("rb") as fh:
        head = fh.read(4096)
    if head.startswith(_HDF5_SIGNATURE):
        return "hdf5"
    if head.startswith(b"SIMPLE  ="):
        return "fits"
    first_line = head.decode("utf-8", errors="replace").splitlines()[0] if head else ""
    if "\t" in first_line.strip() and " " not in first_line.strip():
        return "tsv"
    if "," in first_line:
        return "csv"
    return "ascii"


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

    Returns
    -------
    pandas.DataFrame
        The catalog, with cleaned and unique column names and a default RangeIndex.

    Raises
    ------
    ValueError
        If the format is unknown or a requested column is missing.
    FileNotFoundError
        If the file does not exist.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Catalog not found: {path}")
    fmt = format or detect_format(path)
    readers = {"csv": _read_delimited, "tsv": _read_delimited, "ascii": _read_ascii}
    if fmt in readers:
        df = readers[fmt](path, fmt)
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


def _read_delimited(path: Path, fmt: str) -> pd.DataFrame:
    """CSV or TSV with a header line (names cleaned before pandas mangles duplicates)."""
    sep = "," if fmt == "csv" else "\t"
    with path.open(newline="", encoding="utf-8", errors="replace") as fh:
        raw = next(csv.reader(fh, delimiter=sep), [])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.DtypeWarning)
        return pd.read_csv(path, sep=sep, header=0, names=clean_column_names(raw), low_memory=False)


def _read_ascii(path: Path, fmt: str) -> pd.DataFrame:
    """Whitespace-separated text with a one-line header (optionally starting with '#')."""
    with path.open() as fh:
        header = fh.readline()
    names = header.lstrip("#").split()
    return pd.read_csv(path, sep=r"\s+", skiprows=1, names=names, comment=None)


def _read_fits(path: Path, table: str | None) -> pd.DataFrame:
    """FITS table extension, dropping multidimensional columns."""
    from astropy.table import Table

    hdu = _fits_hdu_key(table if table is not None else _fits_tables(path)[0])
    tab = Table.read(path, hdu=hdu, format="fits")
    multidim = [name for name in tab.colnames if tab[name].ndim > 1]
    if multidim:
        warnings.warn(f"Multidimensional FITS columns skipped: {multidim}", stacklevel=3)
        tab.remove_columns(multidim)
    df = tab.to_pandas()
    return _native_byteorder(df)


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

    return _native_byteorder(Table.read(path, path=key, format="hdf5").to_pandas())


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
    elif fmt in ("fits", "hdf5"):
        from astropy.table import Table

        tab = Table.from_pandas(df.reset_index(drop=True))
        kwargs = {"path": "catalog", "serialize_meta": True} if fmt == "hdf5" else {}
        tab.write(path, format=fmt, overwrite=overwrite, **kwargs)
    else:
        raise ValueError(f"Unknown catalog format {fmt!r}; use one of {FORMATS}.")
    return path


# ---------------------------------------------------------------------------- selection
def select_rows(df: pd.DataFrame, query: str | None) -> pd.DataFrame:
    """Select rows with a pandas query expression (e.g. ``"m6061c > 0 and oktot == 1"``).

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
