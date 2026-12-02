"""Tests of the parameter, region-of-interest, run and results steps of the GUI."""

import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from golden_scenarios import PARALLEL_SIDE_DEG, ROI, TO_COLOR, TO_MAG, make_catalogs
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QLineEdit, QSpinBox

from mgcs_pytools.gui.main_window import RESULTS, RUN, MainWindow
from mgcs_pytools.gui.pages.data_page import DataPage
from mgcs_pytools.gui.pages.parameters_page import CUSTOM_PRESET, ParametersPage
from mgcs_pytools.gui.pages.roi_page import RoiPage
from mgcs_pytools.gui.script import python_script
from mgcs_pytools.gui.session import CatalogSource, Session
from mgcs_pytools.gui.widgets.config_form import ConfigForm
from mgcs_pytools.statistical_membership.config import (
    ColumnMapping,
    PhotometricConfig,
    ReddeningParams,
)

TIMEOUT = 10_000
COLUMNS = ColumnMapping(
    ra="ra", dec="dec", target_band1="mag1", target_band2="mag2",
    target_err1="mag1_err", target_err2="mag2_err", field_band1="mag1", field_band2="mag2",
)  # fmt: skip
FAST = {"grid_realizations": 1, "max_iter": 2, "minstars": 200, "seed": 1}


@pytest.fixture
def catalogs(tmp_path: Path) -> tuple[Path, Path]:
    """Synthetic target and parallel-field catalogs written as CSV."""
    target, parallel = make_catalogs(12345)
    paths = tmp_path / "target.csv", tmp_path / "parallel.csv"
    target.drop(columns="is_member").to_csv(paths[0], index=False)
    parallel.to_csv(paths[1], index=False)
    return paths


def _config(**overrides: object) -> PhotometricConfig:
    config = PhotometricConfig.recommended(
        columns=COLUMNS, parallel_fov=PARALLEL_SIDE_DEG**2, **{**FAST, **overrides}
    )
    config.reddening = ReddeningParams(
        to_mag=TO_MAG, to_color=TO_COLOR, nref=20, roi=[tuple(v) for v in ROI.tolist()]
    )
    return config


def _line(form: ConfigForm, name: str) -> QLineEdit:
    editor = form.editors[name]
    assert isinstance(editor, QLineEdit)
    return editor


# ---------------------------------------------------------------------- data page checks
def test_data_page_same_selection_and_zero_magnitudes(qtbot, tmp_path: Path) -> None:
    df = pd.DataFrame(
        {"ra": [1.0, 1.1, 1.2], "dec": [2.0, 2.1, 2.2], "m1": [20.0, 0.0, 21.0],
         "m2": [19.0, 0.0, 99.99], "e": 0.01}
    )  # fmt: skip
    path = tmp_path / "cat.csv"
    df.to_csv(path, index=False)
    page = DataPage()
    qtbot.addWidget(page)
    page.same_file.setChecked(True)
    page.target.open_file(str(path))
    qtbot.waitUntil(lambda: page.parallel.selected() is not None, timeout=TIMEOUT)
    page.set_column_mapping(
        ColumnMapping(ra="ra", dec="dec", target_band1="m1", target_band2="m2",
                      target_err1="e", target_err2="e", field_band1="m1", field_band2="m2")
    )  # fmt: skip
    messages = [i.message for i in page.issues_list()]
    assert any("same row selection" in m for m in messages)
    assert any("m2 = 0 or >= 90" in m for m in messages)
    assert not page.is_ready()

    page.target.query_edit.setText("m1 > 0")
    page.target.apply_selection()
    assert page.is_ready()  # zero magnitudes are only a warning


# ---------------------------------------------------------------------- parameters
def test_config_form_roundtrip_and_parse_errors(qtbot) -> None:
    form = ConfigForm(PhotometricConfig, ("parallel_fov", "minstars", "membership_method", "seed"))
    qtbot.addWidget(form)
    config = _config()
    form.set_values(config)
    assert _line(form, "parallel_fov").text() == f"{PARALLEL_SIDE_DEG**2:g}"
    minstars = form.editors["minstars"]
    assert isinstance(minstars, QSpinBox)
    minstars.setValue(321)
    _line(form, "seed").setText("")
    target = PhotometricConfig()
    assert form.apply_to(target) == []
    assert target.minstars == 321 and target.seed is None
    assert target.membership_method == "analytical"

    _line(form, "parallel_fov").setText("abc")
    issues = form.apply_to(target)
    assert [i.field for i in issues] == ["parallel_fov"]
    assert target.parallel_fov == pytest.approx(PARALLEL_SIDE_DEG**2)  # previous value kept


def test_parameters_page_presets_center_and_area(qtbot) -> None:
    page = ParametersPage()
    qtbot.addWidget(page)
    page.set_config(_config())
    combo = page.preset_combos["rband1"]
    assert "F606W" in combo.currentText()  # 0.928 is ACS/WFC F606W

    index = next(i for i in range(combo.count()) if "WFC3/UVIS F438W" in combo.itemText(i))
    combo.setCurrentIndex(index)
    combo.activated.emit(index)
    assert page.config().reddening.rband1 == pytest.approx(1.334)
    _line(page.extinction_form, "rband1").setText("1.5")
    _line(page.extinction_form, "rband1").textEdited.emit("1.5")
    assert combo.currentText() == CUSTOM_PRESET

    page.center_edits[0].setText("150")
    assert any("both coordinates" in i.message for i in page.issues_list())
    page.center_edits[1].setText("2")
    assert page.config().center == (150.0, 2.0)

    _, parallel = make_catalogs(12345)
    page.set_context(parallel, _config())
    page.estimate_parallel_fov()
    area = float(_line(page.regions_form, "parallel_fov").text())
    assert area == pytest.approx(PARALLEL_SIDE_DEG**2 * np.cos(np.deg2rad(2.0)), rel=0.05)

    page.restore_defaults()
    assert page.config().grid_realizations == PhotometricConfig.recommended().grid_realizations
    assert page.config().reddening.roi is not None  # kept: it belongs to step 3


# ---------------------------------------------------------------------- region of interest
def test_roi_page_turnoff_roi_and_files(qtbot, tmp_path: Path) -> None:
    target, _ = make_catalogs(12345)
    page = RoiPage()
    qtbot.addWidget(page)
    config = _config()
    config.reddening.to_mag = config.reddening.to_color = None
    config.reddening.roi = None
    page.set_data(target, config)
    assert any("Turn-off magnitude is required" in i.message for i in page.issues_list())

    page.set_turnoff(TO_MAG, TO_COLOR)
    page.set_roi([tuple(v) for v in ROI.tolist()])
    assert page.table.rowCount() == 4
    assert "stars in the region of interest" in page.info.text()
    assert not [i for i in page.issues_list() if i.severity == "error"]

    out = PhotometricConfig()
    assert page.update_config(out) == []
    assert out.reddening.to_mag == TO_MAG and len(out.reddening.roi or []) == 4

    data = page.to_dict()
    page.set_roi(None)
    assert page.roi() is None
    page.load_dict(json.loads(json.dumps(data)))
    assert page.roi() == [tuple(v) for v in ROI.tolist()]

    page.set_roi([(10.0, 10.0), (11.0, 10.0), (11.0, 11.0)])
    assert any("contains no stars" in i.message for i in page.issues_list())


# ---------------------------------------------------------------------- script
def test_exported_script_reproduces_the_pipeline(tmp_path: Path, catalogs) -> None:
    session = Session(
        target=CatalogSource(path=str(catalogs[0]), query="mag1 > 0"),
        parallel=CatalogSource(path=str(catalogs[1])),
        config=_config(),
    )
    script = tmp_path / "membership.py"
    output = tmp_path / "out.csv"
    source = python_script(session, str(output))
    assert "replace_sentinels" not in source  # no missing-value codes: no unused import
    script.write_text(source, encoding="utf-8")
    runpy.run_path(str(script), run_name="__main__")
    result = pd.read_csv(output)
    assert {"membership", "delta_ebv", "mag1_drcorr"} <= set(result.columns)
    assert len(result) == 2700


# ---------------------------------------------------------------------- whole workflow
def test_main_window_runs_the_whole_workflow(qtbot, tmp_path: Path, catalogs) -> None:
    window = MainWindow(settings=QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(window)
    session = Session(
        target=CatalogSource(path=str(catalogs[0])),
        parallel=CatalogSource(path=str(catalogs[1])),
        config=_config(),
    )
    path = session.save(tmp_path / "analysis")
    assert window.open_session(path)
    data = window.data_page
    qtbot.waitUntil(lambda: data.parallel.selected() is not None, timeout=TIMEOUT)
    assert data.is_ready(), data.issues.text()

    window.go_to_step(RUN)
    run = window.run_page
    assert run.start_button.isEnabled(), run.issues.text()
    with qtbot.waitSignal(run.result_ready, timeout=120_000):
        run.start()
    assert window.pages.currentIndex() == RESULTS

    results = window.results_page
    assert results.has_result()
    n_default = results.members().sum()
    results.spin.setValue(0.9)
    assert results.members().sum() < n_default
    results.tabs.setCurrentIndex(0)
    results.membership_cmap.setCurrentText("viridis")
    assert window.appearance.membership_cmap == "viridis"

    def overview_cmaps() -> set[str]:
        figure = results.canvases["Overview"].figure
        return {c.get_cmap().name for ax in figure.axes for c in ax.collections}

    qtbot.waitUntil(lambda: "viridis" in overview_cmaps(), timeout=TIMEOUT)
    results.canvases["Overview"].set_aspect("equal")
    files = results.export_figures(tmp_path, "png")
    assert len(files) == 5 and all(f.stat().st_size > 0 for f in files)

    # regions and grids of the last iteration
    diagnostics = window.run_page.diagnostics
    assert diagnostics.iteration == 2 and len(diagnostics.regions) > 1
    assert set(diagnostics.grids) == set(range(len(diagnostics.regions)))
    assert results.region_table.rowCount() == len(diagnostics.regions)
    cells = [results.region_table.item(r, 2) for r in range(results.region_table.rowCount())]
    total = sum(int(c.text().replace(",", "")) for c in cells if c is not None)
    assert total == 2700  # every target star is in one region
    results.tabs.setCurrentIndex(4)
    results.region_combo.setCurrentIndex(1)
    regions_figure = results.canvases["Regions and grids"].figure
    assert len(regions_figure.axes) >= 3
    assert any("in region 2" in ax.get_title() for ax in regions_figure.axes)
    # live plots of the run: maps, corrected CMD and convergence of the last iteration
    titles = [ax.get_title() for ax in window.run_page.canvas.figure.axes]
    assert "Added in iteration 2" in titles and "Convergence" in titles
    # what one more iteration would add, computed in the background after the run
    qtbot.waitUntil(lambda: window.run_page._residual is not None, timeout=60_000)
    titles = [ax.get_title() for ax in window.run_page.canvas.figure.axes]
    assert "Would be added in iteration 3" in titles
    results.only_members.setChecked(True)
    written = results.export_catalog(tmp_path / "members.fits")
    assert written.exists()

    # the session saved after the run keeps parameters, turn-off and ROI
    assert window._write_session(tmp_path / "after")
    reloaded = Session.load(tmp_path / "after.mgcs.json")
    assert reloaded.config.reddening.roi == session.config.reddening.roi
    assert reloaded.config.max_iter == 2
    window.close()


def test_run_can_be_stopped(qtbot, catalogs) -> None:
    from mgcs_pytools.gui.pages.run_page import RunPage

    page = RunPage()
    qtbot.addWidget(page)
    target = pd.read_csv(catalogs[0])
    parallel = pd.read_csv(catalogs[1])
    page.set_inputs(target, parallel, _config(max_iter=20))
    with qtbot.waitSignal(page.running_changed, timeout=TIMEOUT):
        page.start()
    page.stop()
    qtbot.waitUntil(lambda: not page.is_running(), timeout=120_000)
    assert page.status.text() == "Analysis stopped."


def test_data_page_warns_about_huge_errors() -> None:
    from mgcs_pytools.gui.pages.data_page import _error_warnings

    errors = [0.02] * 100 + [10.0] * 20 + [1.5, 3.0]
    df = pd.DataFrame({"e1": errors, "e2": 0.02})
    issues = _error_warnings(df, ["e1", "e2"])
    assert len(issues) == 1 and issues[0].severity == "warning"
    assert "22 target stars have e1 >= 1 mag (20 equal to 10" in issues[0].message
    assert "'e1 < 1'" in issues[0].message


def test_warning_text_is_not_cut_by_html(qtbot, tmp_path: Path) -> None:
    df = pd.DataFrame(
        {"ra": [1.0, 1.1, 1.2] * 5, "dec": [2.0, 2.1, 2.2] * 5, "m1": 20.0, "m2": 19.0,
         "e": [0.01, 0.01, 10.0] * 5}
    )  # fmt: skip
    path = tmp_path / "cat.csv"
    df.to_csv(path, index=False)
    page = DataPage()
    qtbot.addWidget(page)
    page.target.open_file(str(path))
    page.parallel.open_file(str(path))
    qtbot.waitUntil(lambda: page.parallel.selected() is not None, timeout=TIMEOUT)
    page.set_column_mapping(
        ColumnMapping(ra="ra", dec="dec", target_band1="m1", target_band2="m2",
                      target_err1="e", target_err2="e", field_band1="m1", field_band2="m2")
    )  # fmt: skip
    page._validate()
    assert "e &lt; 1" in page.issues.text()  # escaped, so the label shows the whole text
