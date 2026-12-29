import shutil

import h5py
import numpy as np
import pandas as pd
import pytest
from astropy.io import fits
from astropy.table import Table

from mgcs_pytools.io import (
    clean_column_names,
    detect_format,
    guess_columns,
    inspect_catalog,
    read_catalog,
    replace_sentinels,
    select_rows,
    write_catalog,
)


@pytest.fixture
def catalog() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "ra": 286.3 + rng.uniform(0, 0.01, 20),
            "dec": 1.9 + rng.uniform(0, 0.01, 20),
            "m606": rng.uniform(16, 24, 20),
            "e606": np.where(np.arange(20) % 5 == 0, 10.0, 0.02),
            "flag": np.arange(20) % 2,
        }
    )


@pytest.mark.parametrize("suffix", [".csv", ".tsv", ".txt", ".fits", ".h5", ".vot"])
def test_write_read_roundtrip(tmp_path, catalog, suffix) -> None:
    path = write_catalog(catalog, tmp_path / f"cat{suffix}")
    out = read_catalog(path)
    assert list(out.columns) == list(catalog.columns)
    np.testing.assert_allclose(out.to_numpy(dtype=float), catalog.to_numpy(dtype=float))
    info = inspect_catalog(path)
    assert info.n_rows == 20 and info.columns == list(catalog.columns)


def test_write_refuses_to_overwrite(tmp_path, catalog) -> None:
    path = write_catalog(catalog, tmp_path / "cat.csv")
    with pytest.raises(FileExistsError):
        write_catalog(catalog, path)
    write_catalog(catalog, path, overwrite=True)


def test_hst_style_ascii_header(tmp_path) -> None:
    path = tmp_path / "NGC0000.CAT.v1"
    path.write_text(
        " ra(1) dec(2) m6061c(6)\tok(7)\n  286.31  1.87   23.66\t 1\n  286.32  1.88    0.00\t 0\n"
    )
    assert detect_format(path) == "ascii"
    df = read_catalog(path)
    assert list(df.columns) == ["ra", "dec", "m6061c", "ok"]
    assert len(select_rows(df, "m6061c > 0 and ok == 1")) == 1


def test_csv_duplicated_and_indexed_names(tmp_path) -> None:
    path = tmp_path / "cross.csv"
    path.write_text("SOURCE_ID,ra,SOURCE_ID,ra(1)\n1,10.0,1,10.1\n")
    with pytest.warns(UserWarning, match="Duplicated column"):
        df = read_catalog(path)
    assert list(df.columns) == ["SOURCE_ID", "ra", "SOURCE_ID.1", "ra.1"]
    assert df.loc[0, "ra.1"] == 10.1


def test_format_detected_from_content(tmp_path, catalog) -> None:
    for fmt, suffix in (("fits", ".fits"), ("hdf5", ".h5"), ("tsv", ".tsv"), ("csv", ".csv")):
        written = write_catalog(catalog, tmp_path / f"c{suffix}")
        anonymous = tmp_path / f"no_extension_{fmt}"
        shutil.copy(written, anonymous)
        assert detect_format(anonymous) == fmt


def test_fits_tables_multidim_and_byteorder(tmp_path) -> None:
    big_endian = np.arange(5, dtype=">f8")
    t = Table({"x": big_endian, "vec": np.zeros((5, 3))})
    hdul = fits.HDUList(
        [fits.PrimaryHDU(), fits.BinTableHDU(t, name="CLUSTER"), fits.BinTableHDU(t, name="FIELD")]
    )
    path = tmp_path / "two_tables.fits.gz"
    hdul.writeto(path)
    with pytest.warns(UserWarning, match="Multidimensional"):
        info = inspect_catalog(path)
    assert info.format == "fits" and info.tables == ["CLUSTER", "FIELD"]
    with pytest.warns(UserWarning, match="Multidimensional"):
        df = read_catalog(path, table="FIELD")
    assert list(df.columns) == ["x"]
    assert df["x"].dtype.byteorder in ("=", "|")
    np.testing.assert_array_equal(df["x"], np.arange(5))


def test_pandas_hdf5_without_tables_gives_a_clear_error(tmp_path, monkeypatch) -> None:
    path = tmp_path / "store.h5"
    with h5py.File(path, "w") as h5:
        grp = h5.create_group("catalog")
        grp.attrs["pandas_type"] = "frame_table"

    def missing_tables(*args, **kwargs):
        raise ImportError("Missing optional dependency 'tables'")

    monkeypatch.setattr(pd, "read_hdf", missing_tables)
    with pytest.raises(ImportError, match="pip install tables"):
        read_catalog(path)


def test_read_errors(tmp_path, catalog) -> None:
    with pytest.raises(FileNotFoundError):
        read_catalog(tmp_path / "missing.csv")
    path = write_catalog(catalog, tmp_path / "cat.csv")
    with pytest.raises(ValueError, match="Columns not found"):
        read_catalog(path, columns=["ra", "nope"])
    with pytest.raises(ValueError, match="Unknown catalog format"):
        read_catalog(path, format="parquet")
    assert list(read_catalog(path, columns=["dec", "ra"]).columns) == ["dec", "ra"]


def test_select_rows_and_sentinels(catalog) -> None:
    selected = select_rows(catalog, "flag == 1")
    assert len(selected) == 10 and selected.index[0] == 1  # original index kept
    assert select_rows(catalog, "  ") is catalog
    with pytest.raises(ValueError, match="Invalid row selection"):
        select_rows(catalog, "flag ==")
    cleaned = replace_sentinels(catalog, {"e606": 10.0})
    assert cleaned["e606"].isna().sum() == 4
    assert catalog["e606"].isna().sum() == 0  # input untouched


def test_clean_names_and_guess_columns() -> None:
    assert clean_column_names(["ra(1)", "dec(2)", "(3)"]) == ["ra", "dec", "(3)"]
    assert guess_columns(["RAJ2000", "DEJ2000", "Gmag"]) == {"ra": "RAJ2000", "dec": "DEJ2000"}
    assert guess_columns(["ALPHA_J2000", "DELTA_J2000", "X_IMAGE", "Y_IMAGE"]) == {
        "ra": "ALPHA_J2000",
        "dec": "DELTA_J2000",
        "x": "X_IMAGE",
        "y": "Y_IMAGE",
    }
    # no false positives on similar names
    assert guess_columns(["radius", "delta_ebv", "ra_error"]) == {}
