"""Reading options of the text catalogs in the GUI, and their round trip in the sessions."""

import json
from pathlib import Path

import pytest
from PySide6.QtWidgets import QDialogButtonBox

from mgcs_pytools.gui.pages.data_page import DataPage
from mgcs_pytools.gui.script import python_script
from mgcs_pytools.gui.session import CatalogSource, Session
from mgcs_pytools.gui.widgets.catalog_panel import CatalogPanel
from mgcs_pytools.gui.widgets.layout_dialog import TextLayoutDialog
from mgcs_pytools.io import TextLayout, read_catalog, write_catalog

TIMEOUT = 10_000
ROWS = "10.1 1.1 20.5 19.5\n10.2 1.2 21.5 20.5\n10.3 1.3 22.5 21.5\n"
MANUAL = TextLayout(header_line=2, data_line=3)


@pytest.fixture
def odd_file(tmp_path: Path) -> Path:
    """The automatic reading takes the first line, with fewer names than the values."""
    path = tmp_path / "odd.txt"
    path.write_text("first second\n1 2 3 4\n" + ROWS)
    return path


@pytest.fixture
def panel(qtbot) -> CatalogPanel:
    panel = CatalogPanel("Catalog", "help")
    qtbot.addWidget(panel)
    panel.show()
    return panel


def _open(qtbot, panel: CatalogPanel, path: Path, layout: TextLayout | None = None) -> None:
    with qtbot.waitSignal(
        panel.loading, timeout=TIMEOUT, check_params_cb=lambda busy: not busy
    ):  # fmt: skip
        panel.open_file(str(path), layout=layout)


def test_error_can_be_fixed_with_the_options(qtbot, panel, odd_file: Path) -> None:
    assert not panel.layout_button.isVisible()
    _open(qtbot, panel, odd_file)
    assert panel.selected() is None and "2 column names" in panel.status.text()
    assert panel.layout_button.isVisible()
    dialog = panel.layout_dialog()
    dialog.header_spin.setValue(2)
    dialog.data_spin.setValue(3)
    assert dialog.text_layout() == MANUAL
    with qtbot.waitSignal(panel.loading, timeout=TIMEOUT, check_params_cb=lambda busy: not busy):
        dialog.accept()
    assert len(panel.selected()) == 3 and list(panel.selected().columns) == ["1", "2", "3", "4"]
    assert panel.source().layout == MANUAL
    assert panel.layout_dialog().text_layout() == MANUAL  # shown again


def test_a_new_file_is_read_automatically(qtbot, panel, odd_file: Path, tmp_path: Path) -> None:
    _open(qtbot, panel, odd_file, MANUAL)
    other = tmp_path / "other.csv"
    other.write_text("a,b\n1,2\n")
    _open(qtbot, panel, other)
    assert panel.source().layout == TextLayout() and list(panel.raw().columns) == ["a", "b"]


def test_options_only_for_text_catalogs(qtbot, panel, tmp_path: Path) -> None:
    path = tmp_path / "a.csv"
    path.write_text("a,b\n1,2\n")
    fits = write_catalog(read_catalog(path), tmp_path / "a.fits")
    _open(qtbot, panel, path)
    assert panel.layout_button.isVisible()
    _open(qtbot, panel, fits)
    assert not panel.layout_button.isVisible()


def test_missing_names_are_reported(qtbot, panel, tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_text(ROWS)
    _open(qtbot, panel, path)
    assert len(panel.raw()) == 3 and "no column names" in panel.status.text()


def test_dialog_shows_the_file_and_the_result(qtbot, tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_text("# made by X\nra;dec;mag\n" + "1.5;2.5;3.5\n" * 3)
    dialog = TextLayoutDialog(path, "ascii", TextLayout())
    qtbot.addWidget(dialog)
    assert dialog.preview.toPlainText().splitlines()[1].split(maxsplit=1) == ["2", "ra;dec;mag"]
    result = dialog.result_label.text()
    assert "ra, dec, mag" in result and "line 2" in result and "line 3" in result
    ok = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
    dialog.separator_combo.setCurrentIndex(dialog.separator_combo.findData("semicolon"))
    assert dialog.text_layout() == TextLayout(separator="semicolon") and ok.isEnabled()
    dialog.header_spin.setValue(4)
    dialog.data_spin.setValue(3)  # before the names
    assert not ok.isEnabled() and "after the line" in dialog.result_label.text()


def test_layout_is_saved_and_exported(tmp_path: Path, odd_file: Path) -> None:
    session = Session(target=CatalogSource(path=str(odd_file), format="ascii", layout=MANUAL))
    restored = Session.load(session.save(tmp_path / "s"))
    assert restored.target.layout == MANUAL and len(restored.target.load()) == 3
    assert restored.parallel.layout == TextLayout()
    script = python_script(session, "out.csv")
    compile(script, "script", "exec")
    assert "layout=TextLayout(header_line=2, data_line=3)" in script
    assert "import TextLayout, read_catalog, write_catalog" in script
    assert "TextLayout" not in python_script(Session(target=CatalogSource(path="a.csv")), "o.csv")
    data = json.loads((tmp_path / "s.mgcs.json").read_text())
    del data["target"]["layout"]  # sessions of the previous versions
    assert Session.from_dict(data).target.layout == TextLayout()


def test_field_in_the_same_file_uses_its_layout(qtbot, odd_file: Path) -> None:
    page = DataPage()
    qtbot.addWidget(page)
    page.source_combo.setCurrentIndex(page.source_combo.findData("query"))
    page.target.open_file(str(odd_file), layout=MANUAL)
    qtbot.waitUntil(lambda: page.parallel.raw() is not None, timeout=TIMEOUT)
    assert page.parallel.source().layout == MANUAL
    assert not page.parallel.layout_button.isEnabled()
