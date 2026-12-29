"""GUI: field stars selected by position in the target catalog."""

import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from golden_scenarios import DEC0, RA0, ROI, TO_COLOR, TO_MAG, make_catalogs
from matplotlib.backend_bases import MouseButton, MouseEvent
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QLineEdit

from mgcs_pytools.gui.main_window import PARAMETERS, RUN, MainWindow
from mgcs_pytools.gui.main_window import ROI as ROI_STEP
from mgcs_pytools.gui.pages.data_page import DataPage
from mgcs_pytools.gui.pages.parameters_page import ParametersPage
from mgcs_pytools.gui.script import python_script
from mgcs_pytools.gui.session import CatalogSource, Session
from mgcs_pytools.gui.widgets.field_region import FieldRegionEditor
from mgcs_pytools.statistical_membership import (
    ColumnMapping,
    FieldSelection,
    PhotometricConfig,
    ReddeningParams,
)

TIMEOUT = 10_000
COLUMNS = ColumnMapping(
    ra="ra", dec="dec", target_band1="mag1", target_band2="mag2",
    target_err1="mag1_err", target_err2="mag2_err", field_band1="", field_band2="",
)  # fmt: skip
RING = FieldSelection("radius", target_radius=80, field_inner=85)
SQUARE = [(-40.0, -40.0), (40.0, -40.0), (40.0, 40.0), (-40.0, 40.0)]


@pytest.fixture
def catalog(tmp_path: Path) -> Path:
    """One catalog with a compact cluster (within 80 arcsec) and field stars everywhere."""
    stars, _ = make_catalogs(12345)
    for col, center in (("ra", RA0), ("dec", DEC0)):
        member = stars["is_member"]
        stars.loc[member, col] = center + 0.5 * (stars.loc[member, col] - center)
    path = tmp_path / "catalog.csv"
    stars.drop(columns="is_member").to_csv(path, index=False)
    return path


def _config(selection: FieldSelection) -> PhotometricConfig:
    config = PhotometricConfig.recommended(
        columns=COLUMNS, center=(RA0, DEC0), field_selection=selection,
        grid_realizations=1, max_iter=2, minstars=200, seed=1,
    )  # fmt: skip
    config.reddening = ReddeningParams(
        to_mag=TO_MAG, to_color=TO_COLOR, nref=20, roi=[tuple(v) for v in ROI.tolist()]
    )
    return config


def _in_target_and_field(path: Path) -> tuple[int, int]:
    """Stars within 80 arcsec and beyond 85 arcsec of the center (small-angle distance)."""
    df = pd.read_csv(path)
    dx = (df["ra"] - RA0) * np.cos(np.deg2rad(DEC0)) * 3600
    r = np.hypot(dx, (df["dec"] - DEC0) * 3600)
    return int((r <= 80).sum()), int((r >= 85).sum())


def _type(edit: object, text: str) -> None:
    assert isinstance(edit, QLineEdit)
    edit.setText(text)
    edit.textEdited.emit(text)


# ---------------------------------------------------------------------- region editor
def _editor(qtbot, selection: FieldSelection) -> FieldRegionEditor:
    side = np.arange(-100.0, 101.0, 5.0)
    x, y = (v.ravel() + 1000.0 for v in np.meshgrid(side, side))
    editor = FieldRegionEditor()
    qtbot.addWidget(editor)
    editor.resize(500, 600)
    editor.show()
    editor.set_selection(selection, None)
    editor.set_data(x, y, "detector", 2.0)
    editor.canvas.canvas.draw()
    return editor


def _drag(editor: FieldRegionEditor, start: tuple[float, float], end: tuple[float, float]) -> None:
    """Drag the mouse on the map between two positions [arcsec]."""
    canvas, ax = editor.canvas.canvas, editor.canvas.figure.axes[0]
    for name, point in (
        ("button_press_event", start),
        ("motion_notify_event", end),
        ("button_release_event", end),
    ):
        px, py = ax.transData.transform(point)
        canvas.callbacks.process(name, MouseEvent(name, canvas, px, py, button=MouseButton.LEFT))


def test_dragging_a_circle_changes_its_radius(qtbot) -> None:
    editor = _editor(qtbot, FieldSelection("radius", target_radius=60, field_inner=100))
    with qtbot.waitSignal(editor.changed, timeout=TIMEOUT):
        _drag(editor, (0.0, 100.0), (0.0, 140.0))
    selection = editor.selection()
    assert selection.field_inner == pytest.approx(140, abs=2)
    assert selection.target_radius == 60


def test_dragging_away_from_the_circles_changes_nothing(qtbot) -> None:
    editor = _editor(qtbot, FieldSelection("radius", target_radius=60, field_inner=140))
    before = editor.selection()
    _drag(editor, (0.0, 100.0), (0.0, 20.0))
    assert editor.selection() == before


def test_polygon_drawn_on_the_map_is_stored_in_catalog_units(qtbot) -> None:
    editor = _editor(qtbot, FieldSelection("polygon"))
    editor.draw_target.setChecked(True)
    editor.set_drawn_polygon(SQUARE)  # arcsec; 2 arcsec per pixel, center at (1000, 1000)
    editor.draw_field.setChecked(True)
    editor.set_drawn_polygon([(x + 100, y) for x, y in SQUARE])
    selection = editor.selection()
    assert selection.target_polygon == [
        pytest.approx(v) for v in [(980, 980), (1020, 980), (1020, 1020), (980, 1020)]
    ]
    assert selection.field_polygon is not None
    assert selection.field_polygon[0] == pytest.approx((1030, 980))
    editor.clear_button.click()
    assert editor.selection().field_polygon is None
    assert editor.selection().target_polygon is not None


def test_center_of_the_selection_can_be_typed(qtbot) -> None:
    editor = _editor(qtbot, FieldSelection("radius", target_radius=60, field_inner=100))
    assert editor.center() is None and editor.issues_list() == []
    _type(editor.center_edits[0], "1010")
    assert [i.field for i in editor.issues_list()] == ["center"]
    _type(editor.center_edits[1], "990")
    assert editor.center() == (1010.0, 990.0) and editor.issues_list() == []


# ---------------------------------------------------------------------- data page
@pytest.fixture
def page(qtbot, catalog: Path) -> DataPage:
    page = DataPage()
    qtbot.addWidget(page)
    session = Session(target=CatalogSource(path=str(catalog)), config=_config(RING))
    page.load_session(session)
    qtbot.waitUntil(lambda: page.target.selected() is not None, timeout=TIMEOUT)
    return page


def test_data_page_splits_the_catalog_by_position(page: DataPage, catalog: Path) -> None:
    page.refresh()
    assert page.is_ready(), page.issues.text()  # the field columns are not needed
    assert not page.column_combos["field_band1"].isEnabled()
    target, field = page.catalogs()
    assert target is not None and field is not None
    assert (len(target), len(field)) == _in_target_and_field(catalog)
    page.update_preview()
    titles = [ax.get_title() for ax in page.canvas.figure.axes]
    assert titles == [f"Target ({len(target):,})", f"Field ({len(field):,})"]


def test_data_page_reports_a_wrong_selection(page: DataPage) -> None:
    _type(page.region_editor.form.editors["field_inner"], "20")
    page.refresh()
    assert not page.is_ready()
    assert "outside the target radius" in page.issues.text()
    _type(page.region_editor.form.editors["field_inner"], "abc")
    page.refresh()
    assert not page.is_ready() and "not a number" in page.issues.text()
    _type(page.region_editor.form.editors["field_inner"], "5000")
    page.refresh()
    assert not page.is_ready() and "field region" in page.issues.text()


def test_changing_the_source_keeps_the_radii(page: DataPage) -> None:
    session = Session()
    page.set_field_source("separate")
    page.update_session(session)
    assert not session.config.field_selection.is_spatial
    assert not page.is_ready()  # no parallel catalog
    page.set_field_source("position")
    page.update_session(session)
    assert session.config.field_selection == RING


# ---------------------------------------------------------------------- parameters
def test_parameters_page_does_not_ask_for_the_computed_area(qtbot) -> None:
    config = _config(RING)
    config.parallel_fov = 0.0012  # computed in step 1
    page = ParametersPage()
    qtbot.addWidget(page)
    page.set_context(None, config)
    page.show()
    area = page.regions_form.editors["parallel_fov"]
    assert not area.isVisible() and not page.center_edits[0].isVisible()
    assert "0.0012" in page.computed_field.text()
    assert not [i for i in page.issues_list() if i.severity == "error"]

    out = _config(RING)
    page.update_config(out)
    assert out.center == (RA0, DEC0)  # chosen in step 1, not in the hidden fields
    page.restore_defaults()
    assert page.config().field_selection == RING

    page.set_context(None, _config(FieldSelection()))
    assert area.isVisible() and page.center_edits[0].isVisible()
    assert page.config().parallel_fov is None  # the computed area does not leak


# ---------------------------------------------------------------------- session and script
def test_session_of_an_older_version_still_opens(tmp_path: Path) -> None:
    data = Session(parallel_same_file=True).to_dict()
    del data["config"]["field_selection"]
    data["version"] = 1
    session = Session.from_dict(json.loads(json.dumps(data)))
    assert session.parallel_same_file and not session.config.field_selection.is_spatial


def test_whole_workflow_and_exported_script(qtbot, tmp_path: Path, catalog: Path) -> None:
    window = MainWindow(settings=QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(window)
    session = Session(target=CatalogSource(path=str(catalog)), config=_config(RING))
    assert window.open_session(session.save(tmp_path / "analysis"))
    data = window.data_page
    qtbot.waitUntil(lambda: data.is_ready(), timeout=TIMEOUT)
    n_target, n_field = _in_target_and_field(catalog)

    window.go_to_step(PARAMETERS)
    assert "deg" in window.parameters_page.computed_field.text()
    window.go_to_step(ROI_STEP)
    assert window.roi_page._band1 is not None and len(window.roi_page._band1) == n_target
    window.go_to_step(RUN)
    run = window.run_page
    assert run.start_button.isEnabled(), run.issues.text()
    with qtbot.waitSignal(run.result_ready, timeout=120_000):
        run.start()

    results = window.results_page
    result = results._result
    assert result is not None and len(result) == n_target
    area = results.config.parallel_fov
    assert area is not None
    expected = (216**2 * np.cos(np.deg2rad(DEC0)) - np.pi * 85**2) / 3600**2
    assert area == pytest.approx(expected, rel=0.05)
    figure = results.draw_tab("Regions and grids")
    assert figure is not None
    sizes = [len(np.asarray(c.get_offsets())) for c in figure.axes[0].collections]
    assert sizes == [n_target, n_field]

    # the saved session keeps the selection, not the numbers computed from it
    assert window._write_session(tmp_path / "after")
    saved = Session.load(tmp_path / "after.mgcs.json").config
    assert saved.field_selection == RING and saved.parallel_fov is None

    output, script = tmp_path / "out.csv", tmp_path / "membership.py"
    script.write_text(python_script(window.current_session(), str(output)), encoding="utf-8")
    runpy.run_path(str(script), run_name="__main__")
    np.testing.assert_allclose(pd.read_csv(output)["membership"], result["membership"])
    window.close()
