"""Text catalogs with the headers written by common astronomical programs and archives."""

import bz2
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.table import Table

from mgcs_pytools.io import TextLayout, detect_format, find_layout, read_catalog, write_catalog

NAMES = ["RA", "DEC", "mag1", "mag2"]
VALUES = np.array(
    [
        [286.10001, 1.20001, 20.123, 19.001],
        [286.20002, -1.30002, 21.234, 19.902],
        [286.30003, 1.40003, 22.345, 20.803],
    ]
)
SPACES = "\n".join("  ".join(f"{v:.5f}" for v in row) for row in VALUES) + "\n"
COMMAS = SPACES.replace("  ", ",")
SEXTRACTOR = (
    "#   1 RA      Right ascension                 [deg]\n"
    "#   2 DEC     Declination of barycenter       [deg]\n"
    "#   3 mag1    Magnitude\n"
    "#   4 mag2    Magnitude\n"
)
VIZIER = (
    "#RESOURCE=yCat_1\n#Name: J/A+A/1/1\n#Column\tRA\t(F10.6)\tRight ascension\n\n"
    "RA\tDEC\tmag1\tmag2\ndeg\tdeg\tmag\t \n----------\t----------\t-----\t-----\n"
)

LAYOUTS = {
    "one_line": "RA DEC mag1 mag2\n" + SPACES,
    "hash": "# RA DEC mag1 mag2\n" + SPACES,
    "hash_attached": "#RA DEC mag1 mag2\n" + SPACES,
    "blank_line_first": "\n\nRA DEC mag1 mag2\n" + SPACES,
    "comments_then_names": "# Catalog of NGC 1\n# reduced in 2024\nRA DEC mag1 mag2\n" + SPACES,
    "names_in_last_comment": "# Catalog of NGC1\n# made in 2024\n# RA DEC mag1 mag2\n" + SPACES,
    "commented_names_and_units": "# RA DEC mag1 mag2\n# deg deg mag mag\n" + SPACES,
    "commented_types": "# RA DEC mag1 mag2\n# [deg] [deg] [-] [-]\n#--- --- --- ---\n" + SPACES,
    "units_line": "RA DEC mag1 mag2\ndeg deg mag mag\n" + SPACES,
    "title_without_hash": "Photometry of the cluster\n\nRA DEC mag1 mag2\n" + SPACES,
    "sextractor": SEXTRACTOR + SPACES,
    "vizier": VIZIER + SPACES.replace("  ", "\t") + "\n#END#\n",
    "commas": "RA,DEC,mag1,mag2\n" + COMMAS,
    "commas_and_spaces": "RA, DEC, mag1, mag2\n" + SPACES.replace("  ", ", "),
    "comments_and_commas": "# made by X, version 2\n#\nRA,DEC,mag1,mag2\n" + COMMAS,
    "trailing_commas": "RA,DEC,mag1,mag2\n" + COMMAS.replace("\n", ",\n"),
    "semicolons": "RA;DEC;mag1;mag2\n" + COMMAS.replace(",", ";"),
    "decimal_commas": "RA;DEC;mag1;mag2\n" + COMMAS.replace(",", ";").replace(".", ","),
    "pipes": "| RA | DEC | mag1 | mag2 |\n"
    + "".join(f"| {row.replace('  ', ' | ')} |\n" for row in SPACES.splitlines()),
    "comment_in_the_data": "RA DEC mag1 mag2\n" + SPACES.replace("\n", "\n# block 2\n", 1),
    "indexed_names": " RA(1) DEC(2)\tmag1(3) mag2(4)\n"
    + "".join(
        f"  {a}  {b}\t {c}  {d}\n" for a, b, c, d in (r.split() for r in SPACES.splitlines())
    ),
    "byte_order_mark": "\ufeffRA,DEC,mag1,mag2\n" + COMMAS,
    "windows_lines": "RA DEC mag1 mag2\r\n" + SPACES.replace("\n", "\r\n"),
}


def _write(path: Path, text: str) -> Path:
    path.write_bytes(text.encode("utf-8"))
    return path


def _check(df: pd.DataFrame, names: list[str] = NAMES) -> None:
    assert list(df.columns) == names
    np.testing.assert_allclose(df.to_numpy(dtype=float), VALUES, atol=1e-4)


@pytest.mark.parametrize("suffix", [".txt", ".cat", ".csv", ".v1"])
@pytest.mark.parametrize("name", LAYOUTS)
def test_header_layouts(tmp_path: Path, name: str, suffix: str) -> None:
    """The same table, whatever the header, the separator and the extension."""
    _check(read_catalog(_write(tmp_path / f"cat{suffix}", LAYOUTS[name])))


@pytest.mark.parametrize("compress", [gzip.compress, bz2.compress])
@pytest.mark.parametrize("name", ["cat.txt.gz", "cat.csv.gz", "cat"])
def test_compressed_text(tmp_path: Path, name: str, compress) -> None:
    path = tmp_path / name
    path.write_bytes(compress(LAYOUTS["comments_and_commas"].encode()))
    _check(read_catalog(path))


@pytest.mark.parametrize("fmt", ["ascii.mrt", "ascii.ipac", "ascii.ecsv", "votable"])
@pytest.mark.parametrize("suffix", [".txt", ".dat", ""])
def test_self_describing_tables(tmp_path: Path, fmt: str, suffix: str) -> None:
    path = tmp_path / f"table{suffix}"
    table = Table(VALUES, names=NAMES, units=["deg", "deg", "mag", "mag"])
    table.write(path, format=fmt)
    _check(read_catalog(path))
    assert detect_format(path) == ("votable" if fmt == "votable" else "ascii")


def test_iraf_daophot(tmp_path: Path) -> None:
    text = (
        "#K IRAF       = NOAO/IRAFV2.10EXPORT  version    %-23s\n"
        "#K MERGERAD   = INDEF                 scaleunit  %-23.7g\n#\n"
        "#N ID    XCENTER   YCENTER   MAG         MERR          MSKY           NITER    \\\n"
        "#U ##    pixels    pixels    magnitudes  magnitudes    counts         ##       \\\n"
        "#F %-9d  %-10.3f   %-10.3f   %-12.3f     %-14.3f       %-15.7g        %-6d\n#\n"
        "#N         SHARPNESS   CHI         PIER  PERROR                                \\\n"
        "#U         ##          ##          ##    perrors                               \\\n"
        "#F         %-23.3f     %-12.3f     %-6d  %-13s\n#\n"
        "14       138.538   256.405   15.461      0.003         34.85955       4        \\\n"
        "           -0.032      0.802       0     No_error\n"
        "18       18.114    280.170   22.329      0.206         30.12784       4        \\\n"
        "           -2.544      1.104       0     No_error\n"
    )
    df = read_catalog(_write(tmp_path / "phot.dat", text))
    assert list(df["MAG"]) == [15.461, 22.329] and list(df["CHI"]) == [0.802, 1.104]


DAOPHOT = (
    " NL    NX    NY  LOWBAD HIGHBAD  THRESH     AP1  PH/ADU  RNOISE    FRAD\n"
    "  1  2048  2048   100.0 60000.0   10.00    3.00    1.00    5.00    4.00\n\n"
    "     1  100.100  200.200   15.123   0.0123   123.4       3.    1.010    0.020\n"
    "     2  101.100  201.200   16.123   0.0223   123.4       4.    1.020    0.030\n"
)


def test_stetson_daophot(tmp_path: Path) -> None:
    df = read_catalog(_write(tmp_path / "ngc1.als", DAOPHOT))
    assert list(df.columns)[:5] == ["ID", "X", "Y", "MAG", "MERR"]
    assert list(df["MAG"]) == [15.123, 16.123]
    # other programs write the same header before other columns: they are not named
    df = read_catalog(_write(tmp_path / "ngc1.raw", DAOPHOT))
    assert list(df.columns) == [f"col{i}" for i in range(1, 10)] and len(df) == 2


def test_sextractor_vector_columns(tmp_path: Path) -> None:
    text = "# 1 NUMBER Running number\n# 2 FLUX_APER Flux vector [count]\n# 4 X_IMAGE x [pixel]\n"
    df = read_catalog(_write(tmp_path / "s.cat", text + "1 10.0 11.0 5.5\n2 12.0 13.0 6.5\n"))
    assert list(df.columns) == ["NUMBER", "FLUX_APER", "FLUX_APER_1", "X_IMAGE"]


# ------------------------------------------------------------------ never misread
@pytest.mark.parametrize("suffix", [".txt", ".csv"])
@pytest.mark.parametrize("text", [SPACES, COMMAS, "# just a comment\n" + SPACES])
def test_no_star_is_lost_without_names(tmp_path: Path, text: str, suffix: str) -> None:
    path = _write(tmp_path / f"cat{suffix}", text)
    with pytest.warns(UserWarning, match="no column names"):
        df = read_catalog(path)
    _check(df, ["col1", "col2", "col3", "col4"])


@pytest.mark.parametrize("sep", ["  ", ","])
def test_more_values_than_names_is_an_error(tmp_path: Path, sep: str) -> None:
    text = f"RA DEC mag1 mag2\n{SPACES}".replace("\n2", f"{sep}7\n2").replace("  ", sep)
    text = text.replace("RA DEC mag1 mag2" + f"{sep}7", sep.join(NAMES))
    path = _write(tmp_path / "cat.txt", text.rstrip() + f"{sep}7\n")
    with pytest.raises(ValueError, match=r"line 1 has 4 column names.*5 values"):
        read_catalog(path)


@pytest.mark.parametrize("bad", ["286.5  1.5  20.0", "286.5  1.5  20.0  19.0  1.0"])
def test_row_with_missing_or_extra_values_is_an_error(tmp_path: Path, bad: str) -> None:
    """In a table separated by spaces, a blank value would shift the next ones."""
    path = _write(tmp_path / "cat.txt", "RA DEC mag1 mag2\n" + SPACES * 40 + bad + "\n" + SPACES)
    with pytest.raises(ValueError, match="line 122"):
        read_catalog(path)


def test_short_rows_are_completed_with_a_separator(tmp_path: Path) -> None:
    df = read_catalog(_write(tmp_path / "cat.csv", "a,b,c\n1,2,3\n4,5\n6,,8\n"))
    assert df["c"].isna().tolist() == [False, True, False] and np.isnan(df.loc[2, "b"])


def test_missing_values(tmp_path: Path) -> None:
    rows = "".join(f"286.1 1.2 {code} 19.0\n" for code in ("INDEF", "--", "null", "nan", "NaN"))
    df = read_catalog(_write(tmp_path / "cat.txt", "RA DEC mag1 mag2\n" + rows + SPACES))
    assert df["mag1"].isna().sum() == 5 and pd.api.types.is_float_dtype(df["mag1"])


def test_first_row_with_missing_values_is_data(tmp_path: Path) -> None:
    path = _write(tmp_path / "cat.txt", "RA DEC mag1 mag2\n286.1 INDEF INDEF INDEF\n" + SPACES)
    assert len(read_catalog(path)) == 4


def test_unknown_missing_code_is_reported(tmp_path: Path) -> None:
    text = "RA DEC mag1 mag2\n" + SPACES + "286.1 1.2 n.d. 19.0\n"
    with pytest.warns(UserWarning, match=r"mag1.*'n\.d\.'"):
        df = read_catalog(_write(tmp_path / "cat.txt", text))
    assert not pd.api.types.is_numeric_dtype(df["mag1"])


def test_text_values(tmp_path: Path) -> None:
    """A # inside a value is not a comment, and quoted values can contain the separator."""
    path = _write(tmp_path / "a.csv", '# x\nid,ra,note\nA #1,1.5,"a, b"\nA #2,2.5,c\n')
    df = read_catalog(path)
    assert df["id"].tolist() == ["A #1", "A #2"] and df["note"].tolist() == ["a, b", "c"]
    path = _write(tmp_path / "a.txt", 'id ra\n"NGC 104" 1.5\n"NGC 6749" 2.5\n')
    assert read_catalog(path)["id"].tolist() == ["NGC 104", "NGC 6749"]


def test_tsv_with_spaces_in_values(tmp_path: Path) -> None:
    text = "RAJ2000\tDEJ2000\tmag\n00 24 05.6\t-72 04 52\t1.5\n00 25 05.6\t-72 05 52\t\n"
    df = read_catalog(_write(tmp_path / "a.txt", text))
    assert df["RAJ2000"].tolist() == ["00 24 05.6", "00 25 05.6"]
    assert np.isnan(df.loc[1, "mag"])


def test_content_wins_over_the_extension(tmp_path: Path) -> None:
    """SExtractor also writes FITS tables with the .cat extension."""
    table = pd.DataFrame(VALUES, columns=NAMES)
    path = write_catalog(table, tmp_path / "a.fits").rename(tmp_path / "a.cat")
    assert detect_format(path) == "fits"
    _check(read_catalog(path))


def test_unreadable_files(tmp_path: Path) -> None:
    (tmp_path / "a.dat").write_bytes(b"PAR1\x00\x01\x00\xff" * 50)
    with pytest.raises(ValueError, match="not a text"):
        read_catalog(tmp_path / "a.dat")
    for text in ("", "\n\n", "# only\n# comments\n"):
        with pytest.raises(ValueError, match="no rows"):
            read_catalog(_write(tmp_path / "b.txt", text))


def test_table_without_rows(tmp_path: Path) -> None:
    df = read_catalog(_write(tmp_path / "a.csv", "ra,dec\n"))
    assert list(df.columns) == ["ra", "dec"] and len(df) == 0


# ------------------------------------------------------------------ manual layout
def test_layout_found(tmp_path: Path) -> None:
    path = _write(tmp_path / "a.txt", LAYOUTS["vizier"])
    assert find_layout(path) == TextLayout(separator="tab", header_line=5, data_line=8)
    path = _write(tmp_path / "b.txt", SPACES)
    assert find_layout(path) == TextLayout(separator="space", header_line=0, data_line=1)
    path = _write(tmp_path / "c.cat", LAYOUTS["sextractor"])
    assert find_layout(path) is None  # the header itself says how to read it
    assert find_layout(write_catalog(pd.DataFrame({"a": [1.0]}), tmp_path / "d.fits")) is None


def test_manual_layout(tmp_path: Path) -> None:
    text = "1 2 3 4\nRA:DEC:mag1:mag2\nfirst second third fourth\n" + SPACES
    path = _write(tmp_path / "a.txt", text.replace(":", " "))
    df = read_catalog(path, layout=TextLayout(header_line=2, data_line=4))
    _check(df)
    df = read_catalog(path, layout=TextLayout(header_line=0, data_line=5))
    assert list(df.columns) == ["col1", "col2", "col3", "col4"] and len(df) == 2
    path = _write(tmp_path / "b.txt", LAYOUTS["commas"])
    _check(read_catalog(path, layout=TextLayout(separator="comma")))
    with pytest.raises(ValueError, match="column names"):
        read_catalog(path, layout=TextLayout(separator="comma", header_line=99))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"separator": "colon"},
        {"header_line": -1},
        {"data_line": 0},
        {"header_line": 3, "data_line": 3},
    ],  # fmt: skip
)
def test_invalid_layout(kwargs) -> None:
    with pytest.raises(ValueError):
        TextLayout(**kwargs)
