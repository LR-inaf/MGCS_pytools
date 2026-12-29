"""Suggestions of column names while typing the row selection and the missing-value codes."""

import re
from collections.abc import Callable, Iterator
from pathlib import Path

import pandas as pd
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QVBoxLayout, QWidget

from mgcs_pytools.gui.widgets.catalog_panel import CatalogPanel
from mgcs_pytools.gui.widgets.column_edit import ColumnEdit
from mgcs_pytools.io import select_rows

TIMEOUT = 10_000
COLUMNS = ["ra", "dec", "mag_b", "mag_v", "err_mag_b", "flag", "E(B-V)", "ra.1", "class"]


Show = Callable[..., None]


@pytest.fixture
def show(qtbot) -> Iterator[Show]:
    """Show some edits in one window, kept until the end of the test, and focus the first."""
    windows = []

    def show_edits(*edits: ColumnEdit) -> None:
        window = QWidget()
        windows.append(window)
        qtbot.addWidget(window)
        layout = QVBoxLayout(window)
        for edit in edits:
            layout.addWidget(edit)
            edit.set_columns(COLUMNS)
        window.show()
        qtbot.waitExposed(window)
        window.activateWindow()
        edits[0].setFocus()
        qtbot.waitUntil(edits[0].hasFocus, timeout=TIMEOUT)

    yield show_edits


@pytest.fixture
def edit(show: Show) -> ColumnEdit:
    edit = ColumnEdit()
    show(edit)
    return edit


def test_matching_columns_are_suggested_prefixes_first(qtbot, edit: ColumnEdit) -> None:
    qtbot.keyClicks(edit, "MAG")
    assert edit.suggestions() == ["mag_b", "mag_v", "err_mag_b"]
    qtbot.keyClicks(edit, "x")
    assert edit.suggestions() == []


def test_tab_inserts_the_first_suggestion(qtbot, edit: ColumnEdit) -> None:
    qtbot.keyClicks(edit, "ma")
    qtbot.keyClick(edit, Qt.Key.Key_Tab)
    assert edit.text() == "mag_b" and edit.suggestions() == []
    assert edit.hasFocus()
    qtbot.keyClicks(edit, " > 0 and fl")
    qtbot.keyClick(edit, Qt.Key.Key_Tab)
    assert edit.text() == "mag_b > 0 and flag"


def test_word_in_the_middle_is_replaced(qtbot, edit: ColumnEdit) -> None:
    edit.setText("mag > 0 and flag == 1")
    edit.setCursorPosition(2)
    qtbot.keyClicks(edit, "g")  # "magg"
    qtbot.keyClick(edit, Qt.Key.Key_Backspace)
    qtbot.keyClick(edit, Qt.Key.Key_Tab)
    assert edit.text() == "mag_b > 0 and flag == 1"
    assert edit.cursorPosition() == len("mag_b")


def test_an_arrow_and_enter_choose_another_suggestion(qtbot, edit: ColumnEdit) -> None:
    finished = []
    edit.editingFinished.connect(lambda: finished.append(edit.text()))
    qtbot.keyClicks(edit, "mag")
    popup = edit.popup()
    qtbot.keyClick(popup, Qt.Key.Key_Down)
    qtbot.keyClick(popup, Qt.Key.Key_Down)
    qtbot.keyClick(popup, Qt.Key.Key_Return)
    assert edit.text() == "mag_v"
    assert finished == []  # the incomplete text is never applied
    qtbot.keyClick(edit, Qt.Key.Key_Return)
    assert finished == ["mag_v"]


def test_enter_applies_the_text_as_typed(qtbot, edit: ColumnEdit) -> None:
    qtbot.keyClicks(edit, "ra")  # also the start of "ra.1"
    assert edit.suggestions()
    with qtbot.waitSignal(edit.editingFinished, timeout=TIMEOUT):
        qtbot.keyClick(edit.popup(), Qt.Key.Key_Return)
    assert edit.text() == "ra"


def test_tab_moves_the_focus_without_suggestions(qtbot, show: Show) -> None:
    first, second = ColumnEdit(), ColumnEdit()
    show(first, second)
    qtbot.keyClicks(first, "flag")  # complete: nothing to suggest
    assert first.suggestions() == []
    qtbot.keyClick(first, Qt.Key.Key_Tab)
    assert second.hasFocus()


@pytest.mark.parametrize("typed", ["mag_b > 1e", "flag == 1 or", "flag == 'ma", "0.5"])
def test_no_suggestions_for_numbers_operators_and_strings(qtbot, edit, typed: str) -> None:
    qtbot.keyClicks(edit, typed)
    assert edit.suggestions() == []


@pytest.mark.parametrize(
    ("typed", "name"), [("E", "E(B-V)"), ("`E(", "E(B-V)"), ("ra.", None), ("cl", "class")]
)
def test_special_names_are_quoted_for_the_query(qtbot, edit, typed: str, name: str | None) -> None:
    qtbot.keyClicks(edit, typed)
    if name is None:  # a dot is not part of a plain name
        assert edit.suggestions() == []
        return
    choice = edit.suggestions().index(name)
    for _ in range(choice + 1):
        qtbot.keyClick(edit.popup(), Qt.Key.Key_Down)
    qtbot.keyClick(edit.popup(), Qt.Key.Key_Return)
    assert edit.text() == f"`{name}`"
    qtbot.keyClicks(edit, " > 0")
    df = pd.DataFrame({c: [1.0, -1.0] for c in COLUMNS})
    assert len(select_rows(df, edit.text())) == 1


def test_missing_value_codes_suggest_only_names(qtbot, show: Show) -> None:
    edit = ColumnEdit(assignments=True)
    show(edit)
    qtbot.keyClicks(edit, "err")
    qtbot.keyClick(edit, Qt.Key.Key_Tab)
    qtbot.keyClicks(edit, " = 9")
    assert edit.suggestions() == []
    qtbot.keyClicks(edit, ", E")
    assert "E(B-V)" in edit.suggestions()
    edit.insert_suggestion("E(B-V)")
    assert edit.text() == "err_mag_b = 9, E(B-V)"  # no quotes in this field


def test_panel_suggests_the_columns_of_its_file(qtbot, tmp_path: Path) -> None:
    path = tmp_path / "cat.csv"
    pd.DataFrame({"alpha": [1.0], "beta": [2.0]}).to_csv(path, index=False)
    panel = CatalogPanel("Catalog", "help")
    qtbot.addWidget(panel)
    examples = panel.query_edit.placeholderText() + panel.sentinel_edit.placeholderText()
    assert not re.search(r"\d{4}|oktot", examples)  # no names of a particular catalog
    panel.show()
    panel.open_file(str(path))
    qtbot.waitUntil(lambda: panel.selected() is not None, timeout=TIMEOUT)
    for edit in (panel.query_edit, panel.sentinel_edit):
        edit.setFocus()
        qtbot.keyClicks(edit, "al")
        assert edit.suggestions() == ["alpha"]
        qtbot.keyClick(edit, Qt.Key.Key_Tab)
        assert edit.text() == "alpha"
        edit.clear()
