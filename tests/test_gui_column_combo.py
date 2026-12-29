"""Choice of a catalog column by typing part of its name."""

from collections.abc import Iterator

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QVBoxLayout, QWidget

from mgcs_pytools.gui.kinematics.data_page import VpdDataPage
from mgcs_pytools.gui.pages.data_page import DataPage
from mgcs_pytools.gui.widgets.column_combo import ColumnCombo

TIMEOUT = 10_000
COLUMNS = ["ra", "dec", "m606", "m814", "err_m606", "E(B-V)"]
Key = Qt.Key


@pytest.fixture
def combos(qtbot) -> Iterator[tuple[ColumnCombo, ColumnCombo, list[str]]]:
    """Two combos in a window, the first with the focus, and its chosen columns."""
    window = QWidget()
    qtbot.addWidget(window)
    layout = QVBoxLayout(window)
    first, second = ColumnCombo(), ColumnCombo()
    for combo in (first, second):
        layout.addWidget(combo)
        combo.set_columns(COLUMNS, "ra")
    changes: list[str] = []
    first.column_changed.connect(changes.append)
    window.show()
    qtbot.waitExposed(window)
    window.activateWindow()
    first.setFocus()
    qtbot.waitUntil(first.lineEdit().hasFocus, timeout=TIMEOUT)
    qtbot.waitUntil(lambda: first.lineEdit().selectedText() == "ra", timeout=TIMEOUT)
    yield first, second, changes


def test_typing_replaces_the_name_and_tab_takes_the_first_match(qtbot, combos) -> None:
    combo, second, changes = combos
    edit = combo.lineEdit()
    qtbot.keyClicks(edit, "M6")
    assert edit.suggestions() == ["m606", "err_m606"]
    assert combo.currentText() == "ra" and changes == []  # not changed while typing
    qtbot.keyClick(edit, Key.Key_Tab)
    assert combo.currentText() == edit.text() == "m606" and changes == ["m606"]
    qtbot.keyClick(edit, Key.Key_Tab)
    assert second.lineEdit().hasFocus() and changes == ["m606"]


def test_enter_takes_the_first_match_or_the_selected_one(qtbot, combos) -> None:
    combo, _, changes = combos
    edit = combo.lineEdit()
    qtbot.keyClicks(edit, "81")
    qtbot.keyClick(edit.popup(), Key.Key_Return)
    assert combo.currentText() == edit.text() == "m814"
    edit.selectAll()
    qtbot.keyClicks(edit, "606")
    qtbot.keyClick(edit.popup(), Key.Key_Down)
    qtbot.keyClick(edit.popup(), Key.Key_Down)
    qtbot.keyClick(edit.popup(), Key.Key_Return)
    assert combo.currentText() == edit.text() == "err_m606"
    assert changes == ["m814", "err_m606"]


def test_special_names_are_not_quoted(qtbot, combos) -> None:
    combo, _, _ = combos
    qtbot.keyClicks(combo.lineEdit(), "(b-")
    qtbot.keyClick(combo.lineEdit(), Key.Key_Tab)
    assert combo.currentText() == "E(B-V)"


@pytest.mark.parametrize("text", ["m6", "zzz"])
def test_incomplete_names_are_not_kept(qtbot, combos, text: str) -> None:
    combo, second, changes = combos
    qtbot.keyClicks(combo.lineEdit(), text)
    combo.lineEdit().popup().hide()
    second.setFocus()
    qtbot.waitUntil(second.lineEdit().hasFocus, timeout=TIMEOUT)
    assert combo.currentText() == combo.lineEdit().text() == "ra" and changes == []


@pytest.mark.parametrize(("text", "column"), [("DEC", "dec"), ("m606", "m606"), ("", "")])
def test_complete_names_are_accepted_when_leaving(qtbot, combos, text: str, column: str) -> None:
    combo, second, changes = combos
    qtbot.keyClick(combo.lineEdit(), Key.Key_Backspace)
    qtbot.keyClicks(combo.lineEdit(), text)
    combo.lineEdit().popup().hide()
    second.setFocus()
    qtbot.waitUntil(second.lineEdit().hasFocus, timeout=TIMEOUT)
    assert combo.currentText() == combo.lineEdit().text() == column and changes == [column]


def test_choice_from_the_list_and_from_the_code(qtbot, combos) -> None:
    combo, _, changes = combos
    assert [combo.itemText(i) for i in range(combo.count())] == ["", *COLUMNS]
    combo.setCurrentIndex(2)
    assert combo.currentText() == "dec" and changes == ["dec"]
    combo.set_column("other")  # of a session whose catalog is not loaded yet
    assert combo.currentText() == combo.lineEdit().text() == "other"
    combo.set_columns(["a", "b"], "b")  # a new catalog: the page updates itself
    assert combo.currentText() == combo.lineEdit().text() == "b"
    assert changes == ["dec", "other"]


@pytest.mark.parametrize("page_class", [DataPage, VpdDataPage])
def test_pages_use_the_search(qtbot, page_class) -> None:
    page = page_class()
    qtbot.addWidget(page)
    assert all(isinstance(combo, ColumnCombo) for combo in page.column_combos.values())
