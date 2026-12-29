"""GUI: foreground extinction in the parameters, plots, exports and script."""

import runpy
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from golden_scenarios import (
    DEC0,
    PARALLEL_SIDE_DEG,
    RA0,
    RBAND1,
    ROI,
    TO_COLOR,
    TO_MAG,
    make_catalogs,
)
from PySide6.QtWidgets import QLineEdit

from mgcs_pytools.gui.pages import parameters_page
from mgcs_pytools.gui.pages.parameters_page import ParametersPage
from mgcs_pytools.gui.pages.results_page import ResultsPage
from mgcs_pytools.gui.script import python_script
from mgcs_pytools.gui.session import CatalogSource, Session
from mgcs_pytools.statistical_membership import (
    ColumnMapping,
    ForegroundExtinction,
    PhotometricConfig,
    ReddeningParams,
)

TIMEOUT = 10_000
COLUMNS = ColumnMapping(
    ra="ra", dec="dec", target_band1="mag1", target_band2="mag2",
    target_err1="mag1_err", target_err2="mag2_err", field_band1="mag1", field_band2="mag2",
)  # fmt: skip


def _config(ebv: float | None = None, **overrides: object) -> PhotometricConfig:
    config = PhotometricConfig.recommended(
        columns=COLUMNS, parallel_fov=PARALLEL_SIDE_DEG**2, grid_realizations=1, max_iter=2,
        seed=1, **overrides,
    )  # fmt: skip
    config.reddening = ReddeningParams(
        to_mag=TO_MAG, to_color=TO_COLOR, nref=20, roi=[tuple(v) for v in ROI.tolist()],
        ebv_foreground=ebv,
    )  # fmt: skip
    return config


@pytest.fixture
def page(qtbot) -> ParametersPage:
    page = ParametersPage()
    qtbot.addWidget(page)
    target, parallel = make_catalogs(12345)
    page.set_context(parallel, _config(), target)
    return page


def _ebv_edit(page: ParametersPage) -> QLineEdit:
    editor = page.foreground_form.editors["ebv_foreground"]
    assert isinstance(editor, QLineEdit)
    return editor


# ---------------------------------------------------------------------- parameters page
def test_irsa_button_asks_for_the_catalog_center(qtbot, monkeypatch, page) -> None:
    asked = []

    def fake_irsa(ra: float, dec: float) -> ForegroundExtinction:
        asked.append((ra, dec))
        return ForegroundExtinction(1.519, 286.3, 1.9, "IRSA test", ebv_std=0.032)

    monkeypatch.setattr(parameters_page, "query_irsa", fake_irsa)
    with qtbot.waitSignal(page.changed, timeout=TIMEOUT):
        page.irsa_button.click()
    assert asked == [pytest.approx((RA0, DEC0), abs=1e-3)]
    reddening = page.config().reddening
    assert (reddening.ebv_foreground, reddening.ebv_source) == (1.519, "IRSA test")
    assert "1.519" in page.foreground_status.text() and "0.032" in page.foreground_status.text()
    assert "Galactic plane" in page.foreground_status.text()  # b = -2 deg
    assert page.irsa_button.isEnabled()

    page.restore_defaults()  # a measurement, not a setting
    assert page.config().reddening.ebv_foreground == 1.519

    _ebv_edit(page).setText("1.4")
    _ebv_edit(page).textEdited.emit("1.4")
    assert page.config().reddening.ebv_source == ""  # no longer the value of IRSA


def test_the_given_center_is_used_for_the_position(monkeypatch, qtbot, page) -> None:
    asked = []

    def fake_irsa(ra: float, dec: float) -> ForegroundExtinction:
        asked.append((ra, dec))
        return ForegroundExtinction(0.1, ra, dec, "IRSA test")

    monkeypatch.setattr(parameters_page, "query_irsa", fake_irsa)
    page.center_edits[0].setText("10.5")
    page.center_edits[1].setText("-30.25")
    with qtbot.waitSignal(page.changed, timeout=TIMEOUT):
        page.irsa_button.click()
    assert asked == [(10.5, -30.25)]


def test_an_answer_for_another_position_is_discarded(monkeypatch, qtbot, page) -> None:
    release = threading.Event()

    def slow_irsa(ra: float, dec: float) -> ForegroundExtinction:
        release.wait(TIMEOUT / 1000)
        return ForegroundExtinction(1.519, ra, dec, "IRSA test")

    monkeypatch.setattr(parameters_page, "query_irsa", slow_irsa)
    page.irsa_button.click()
    page.center_edits[0].setText("10.5")  # another cluster while IRSA answers
    page.center_edits[1].setText("-30.25")
    release.set()
    qtbot.waitUntil(page.irsa_button.isEnabled, timeout=TIMEOUT)
    assert page.config().reddening.ebv_foreground is None
    assert "position" in page.foreground_status.text()


def test_a_failed_query_keeps_the_value(monkeypatch, qtbot, page) -> None:
    def broken(ra: float, dec: float) -> ForegroundExtinction:
        raise OSError("no network")

    monkeypatch.setattr(parameters_page, "query_irsa", broken)
    _ebv_edit(page).setText("0.7")
    page.irsa_button.click()
    qtbot.waitUntil(lambda: "no network" in page.foreground_status.text(), timeout=TIMEOUT)
    assert page.config().reddening.ebv_foreground == 0.7
    assert page.irsa_button.isEnabled()


def test_extinction_map_from_a_file(qtbot, tmp_path: Path, page) -> None:
    path = tmp_path / "clusters.csv"
    pd.DataFrame({"ra": [RA0], "dec": [DEC0], "ebv": [0.42]}).to_csv(path, index=False)
    with qtbot.waitSignal(page.changed, timeout=TIMEOUT):
        page.load_extinction_map(path)
    reddening = page.config().reddening
    assert (reddening.ebv_foreground, reddening.ebv_source) == (0.42, "clusters.csv")


def test_maps_need_sky_coordinates(page) -> None:
    target, parallel = make_catalogs(12345)
    page.set_context(parallel, _config(coordinate_frame="detector"), target)
    assert not page.irsa_button.isEnabled() and not page.map_button.isEnabled()
    assert _ebv_edit(page).isEnabled()  # a value from the literature can be typed


# ---------------------------------------------------------------------- results and script
@pytest.fixture
def results(qtbot) -> ResultsPage:
    target, parallel = make_catalogs(12345)
    result = target.drop(columns="is_member").assign(membership=0.9, delta_ebv=0.1)
    for band, ratio in (("mag1", 0.928), ("mag2", 0.608)):
        result[f"{band}_drcorr"] = result[band] - 3.1 * ratio * 0.1
    page = ResultsPage()
    qtbot.addWidget(page)
    page.set_result(result, parallel, Session(config=_config()))
    return page


def test_results_show_and_export_dereddened_magnitudes(results: ResultsPage, tmp_path) -> None:
    assert not results.dereddened.isEnabled()  # E(B-V) is not known yet
    assert "mag1_0" not in pd.read_csv(results.export_catalog(tmp_path / "before.csv"))

    results.set_foreground(1.0, "literature")  # typed after the run: no need to run again
    figure = results.draw_tab("Overview")
    assert figure is not None
    before = np.asarray(figure.axes[0].collections[0].get_offsets())
    results.dereddened.setChecked(True)
    figure = results.draw_tab("Overview")
    assert figure is not None
    after = np.asarray(figure.axes[0].collections[0].get_offsets())
    color_excess, extinction = 3.1 * (0.928 - 0.608), 3.1 * 0.928
    shift = np.median(before, axis=0) - np.median(after, axis=0)
    np.testing.assert_allclose(shift, [color_excess, extinction], atol=1e-6)
    assert figure.axes[0].get_ylabel() == "mag1_0"

    out = pd.read_csv(results.export_catalog(tmp_path / "after.csv"))
    np.testing.assert_allclose(out["mag1_0"], out["mag1"] - extinction * 1.1)

    results.set_foreground(None, "")
    assert not results.dereddened.isEnabled() and not results.dereddened.isChecked()


def test_exported_script_adds_the_dereddened_magnitudes(tmp_path: Path) -> None:
    target, parallel = make_catalogs(12345)
    target.drop(columns="is_member").to_csv(tmp_path / "target.csv", index=False)
    parallel.to_csv(tmp_path / "parallel.csv", index=False)
    session = Session(
        target=CatalogSource(path=str(tmp_path / "target.csv")),
        parallel=CatalogSource(path=str(tmp_path / "parallel.csv")),
        config=_config(ebv=0.5),
    )
    script = tmp_path / "membership.py"
    script.write_text(python_script(session, str(tmp_path / "out.csv")), encoding="utf-8")
    runpy.run_path(str(script), run_name="__main__")
    out = pd.read_csv(tmp_path / "out.csv")
    np.testing.assert_allclose(out["mag1_0"], out["mag1_drcorr"] - 3.1 * RBAND1 * 0.5)
