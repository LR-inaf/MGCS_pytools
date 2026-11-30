"""Tests of the Qt GUI (run offscreen, see conftest.py)."""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import QSettings

from mgcs_pytools.gui import help as gui_help
from mgcs_pytools.gui.main_window import MainWindow
from mgcs_pytools.gui.pages.data_page import DataPage
from mgcs_pytools.gui.session import CatalogSource, Session
from mgcs_pytools.gui.widgets.catalog_panel import (
    CatalogPanel,
    format_sentinels,
    parse_sentinels,
)
from mgcs_pytools.gui.widgets.log_panel import LogPanel
from mgcs_pytools.statistical_membership.config import ColumnMapping

TIMEOUT = 10_000


@pytest.fixture
def hst_catalog(tmp_path: Path) -> Path:
    """Small HST-like catalog with target (m1 > 0) and parallel (m3 > 0) stars."""
    rng = np.random.default_rng(0)
    n = 300
    target = np.arange(n) < 200
    m1 = np.where(target, rng.uniform(16, 24, n), 0.0)
    m3 = np.where(target, 0.0, rng.uniform(16, 24, n))
    df = pd.DataFrame(
        {
            "ra(1)": 150 + rng.uniform(0, 0.02, n),
            "dec(2)": 2 + rng.uniform(0, 0.02, n),
            "m1(3)": m1,
            "m2(4)": np.where(target, m1 - 0.8, 0.0),
            "m3(5)": m3,
            "m4(6)": np.where(target, 0.0, m3 - 0.8),
            "e1(7)": np.where(np.arange(n) % 50 == 0, 10.0, 0.02),
            "e2(8)": 0.02,
            "ok(9)": 1,
        }
    )
    path = tmp_path / "TEST.CAT.v1"
    df.to_csv(path, sep=" ", index=False)
    return path


@pytest.fixture
def settings(tmp_path: Path) -> QSettings:
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


def _wait_loaded(qtbot, panel: CatalogPanel) -> None:
    qtbot.waitUntil(lambda: panel.raw() is not None, timeout=TIMEOUT)


def _n_selected(panel: CatalogPanel) -> int:
    selected = panel.selected()
    assert selected is not None
    return len(selected)


# ---------------------------------------------------------------------- session (no Qt)
def test_session_roundtrip_and_path_resolution(tmp_path: Path, hst_catalog: Path) -> None:
    session = Session(target=CatalogSource(path=str(hst_catalog), query="m1 > 0"))
    session.config.columns = ColumnMapping(ra="ra", dec="dec")
    written = session.save(tmp_path / "analysis")
    assert written.name == "analysis.mgcs.json"
    loaded = Session.load(written)
    assert loaded.target == session.target
    assert loaded.config == session.config

    # a relative path is resolved against the session folder
    data = json.loads(written.read_text())
    data["target"]["path"] = hst_catalog.name
    written.write_text(json.dumps(data))
    assert Session.load(written).target.path == str(hst_catalog.resolve())

    data["version"] = 99
    written.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="newer"):
        Session.load(written)


def test_catalog_source_load(hst_catalog: Path) -> None:
    source = CatalogSource(path=str(hst_catalog), query="m1 > 0 and e1 < 5", sentinels={"e1": 10.0})
    df = source.load()
    assert len(df) == 196  # 200 target stars, 4 with e1 = 10 (NaN, so e1 < 5 is False)
    with pytest.raises(ValueError, match="No catalog"):
        CatalogSource().load()


def test_sentinel_parsing() -> None:
    assert parse_sentinels("e1 = 10, m1=0") == {"e1": 10.0, "m1": 0.0}
    assert parse_sentinels("  ") == {}
    assert format_sentinels({"e1": 10.0}) == "e1 = 10"
    with pytest.raises(ValueError, match="column = value"):
        parse_sentinels("e1 10")
    with pytest.raises(ValueError, match="not a number"):
        parse_sentinels("e1 = ten")


# ---------------------------------------------------------------------- widgets
def test_catalog_panel_selection(qtbot, hst_catalog: Path) -> None:
    panel = CatalogPanel("Target", "help")
    qtbot.addWidget(panel)
    panel.open_file(str(hst_catalog))
    _wait_loaded(qtbot, panel)
    raw = panel.raw()
    assert raw is not None and list(raw.columns)[:2] == ["ra", "dec"]

    panel.query_edit.setText("m1 > 0")
    panel.apply_selection()
    assert _n_selected(panel) == 200
    assert "200 of 300 rows selected" in panel.status.text()

    panel.query_edit.setText("m1 >")
    panel.apply_selection()
    assert panel.selected() is None
    assert "Invalid row selection" in panel.status.text()


def test_catalog_panel_reports_unreadable_files(qtbot, tmp_path: Path) -> None:
    bad = tmp_path / "bad.fits"
    bad.write_text("not a fits file")
    panel = CatalogPanel("Target", "help")
    qtbot.addWidget(panel)
    panel.open_file(str(bad))
    qtbot.waitUntil(lambda: "Could not read" in panel.status.text(), timeout=TIMEOUT)
    assert panel.raw() is None and panel.browse.isEnabled()


def test_data_page_same_file_mapping_and_preview(qtbot, hst_catalog: Path) -> None:
    page = DataPage()
    qtbot.addWidget(page)
    page.same_file.setChecked(True)
    page.target.query_edit.setText("m1 > 0")
    page.parallel.query_edit.setText("m3 > 0")
    page.target.open_file(str(hst_catalog))
    _wait_loaded(qtbot, page.target)
    qtbot.waitUntil(lambda: page.parallel.selected() is not None, timeout=TIMEOUT)
    assert _n_selected(page.parallel) == 100
    assert not page.parallel.browse.isEnabled()

    # RA/Dec are guessed, the magnitudes must be chosen
    assert page.column_combos["ra"].currentText() == "ra"
    assert not page.is_ready()
    with qtbot.waitSignal(page.ready_changed, timeout=TIMEOUT):
        page.set_column_mapping(
            ColumnMapping(ra="ra", dec="dec", target_band1="m1", target_band2="m2",
                          target_err1="e1", target_err2="e2", field_band1="m3", field_band2="m4")
        )  # fmt: skip
    assert page.is_ready()
    page.update_preview()
    assert len(page.canvas.figure.axes) == 2

    session = Session()
    page.update_session(session)
    assert session.parallel_same_file and session.parallel.query == "m3 > 0"
    assert session.config.columns.field_band1 == "m3"


def test_log_panel_shows_library_messages(qtbot) -> None:
    panel = LogPanel()
    qtbot.addWidget(panel)
    logging.getLogger("mgcs_pytools.statistical_membership").info("hello from the pipeline")
    qtbot.waitUntil(lambda: "hello from the pipeline" in panel.text.toPlainText(), timeout=TIMEOUT)
    panel.detach()


# ---------------------------------------------------------------------- main window
def test_main_window_session_cycle(qtbot, tmp_path: Path, hst_catalog: Path, settings) -> None:
    window = MainWindow(settings=settings)
    qtbot.addWidget(window)
    assert window.steps.count() == 5
    assert not window.steps.item(1).flags() & window.steps.item(1).flags().ItemIsEnabled

    page = window.data_page
    page.target.query_edit.setText("m1 > 0")
    page.target.open_file(str(hst_catalog))
    _wait_loaded(qtbot, page.target)
    assert window._write_session(tmp_path / "s")
    assert window.recent_sessions() == [str(tmp_path / "s.mgcs.json")]
    assert "s.mgcs.json" in window.windowTitle()

    window.new_session()
    assert window.data_page.target.raw() is None
    assert window.open_session(tmp_path / "s.mgcs.json")
    _wait_loaded(qtbot, window.data_page.target)
    assert window.data_page.target.query_edit.text() == "m1 > 0"
    assert _n_selected(window.data_page.target) == 200
    window.close()


def test_help_documentation(monkeypatch, qtbot, tmp_path: Path) -> None:
    opened = []

    def fake_open(url) -> bool:
        opened.append(url)
        return True

    index = tmp_path / "index.html"
    index.write_text("docs")
    monkeypatch.setattr(gui_help.QDesktopServices, "openUrl", fake_open)
    monkeypatch.setattr(gui_help, "get_docs_path", lambda: index)

    # parameter anchors live in the parameter reference page: with outdated docs
    # (no such page) the user is told and the main page is opened
    warnings = []
    monkeypatch.setattr(gui_help.QMessageBox, "information", lambda *a, **k: warnings.append(a[1]))
    assert gui_help.open_documentation(anchor="param-roi")
    assert opened[-1].toLocalFile() == str(index).replace("\\", "/")
    assert opened[-1].fragment() == ""
    assert warnings == ["Documentation out of date"]
    reference = tmp_path / "gui" / "parameter_reference.html"
    reference.parent.mkdir()
    reference.write_text("reference")
    assert gui_help.open_documentation(anchor="param-roi")
    assert opened[-1].toLocalFile().endswith("gui/parameter_reference.html")
    assert opened[-1].fragment() == "param-roi"
    assert len(warnings) == 1  # no warning when the page exists
    assert gui_help.documentation_page("gui-run") == "gui/run.html"
    assert gui_help.documentation_page("unknown") == "index.html"

    monkeypatch.setattr(gui_help, "get_docs_path", lambda: None)
    monkeypatch.setattr(gui_help.QMessageBox, "information", lambda *a, **k: None)
    assert not gui_help.open_documentation()


def test_gui_entry_point_is_exposed() -> None:
    import mgcs_pytools.gui as gui

    assert callable(gui.main)


def test_logo_icon_and_about(monkeypatch, qtbot) -> None:
    assert gui_help.logo_path().is_file()
    icon = gui_help.app_icon()
    assert not icon.isNull() and 256 in [s.width() for s in icon.availableSizes()]
    shown = []
    monkeypatch.setattr(gui_help.QMessageBox, "exec", lambda self: shown.append(self.text()))
    gui_help.show_about()
    assert "MGCS_pytools" in shown[0] and "Voronoi" in shown[0]
