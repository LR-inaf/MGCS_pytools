"""Line edit that suggests the column names of a catalog while typing."""

from __future__ import annotations

import keyword
import re

from PySide6.QtCore import QEvent, QModelIndex, QStringListModel, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QCompleter, QLineEdit, QListView, QWidget

_WORD = re.compile(r"(?<![\w.])[^\W\d]\w*$")  # not the "e5" of 1e5
_QUOTED = re.compile(r"`[^`]*$")
_ASSIGNED_NAME = re.compile(r"[^\s,=][^,=]*$")
_OPERATORS = {"and", "or", "not", "in", "True", "False"}


class ColumnEdit(QLineEdit):
    """Text with column names, suggested in a list under the cursor.

    Tab inserts the first suggestion, or the one selected with the arrows, which Enter
    inserts too. Without suggestions the keys work as usual.

    Parameters
    ----------
    assignments : bool, optional
        The text is ``name = value, name = value`` instead of a query: only the names are
        completed, without quotes. Default is False.
    """

    def __init__(self, assignments: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._assignments = assignments
        self._columns: list[str] = []
        self._model = QStringListModel(self)
        self._completer = QCompleter(self._model, self)
        self._popup = QListView()
        self._completer.setPopup(self._popup)  # the completer owns it
        self._completer.setCompletionMode(QCompleter.CompletionMode.UnfilteredPopupCompletion)
        self._completer.setWidget(self)  # not setCompleter, which replaces the whole text
        self._completer.activated.connect(self.insert_suggestion)
        self.textEdited.connect(self._suggest)

    def set_columns(self, columns: list[str]) -> None:
        """Set the names to suggest."""
        self._columns = list(columns)

    def popup(self) -> QListView:
        """List of the suggestions."""
        return self._popup

    def suggestions(self) -> list[str]:
        """Names now shown in the list."""
        return self._model.stringList() if self.popup().isVisible() else []

    # ------------------------------------------------------------------ completion
    def _name_start(self) -> int | None:
        """Position where the name at the cursor starts (None if it is not a name)."""
        before = self.text()[: self.cursorPosition()]
        if self._assignments:
            match = _ASSIGNED_NAME.search(before)
            is_value = "=" in before[before.rfind(",") + 1 :]
            return None if match is None or is_value else match.start()
        if before.count("`") % 2:
            match = _QUOTED.search(before)
        else:
            outside = re.sub(r"`[^`]*`", "", before)
            if outside.count("'") % 2 or outside.count('"') % 2:  # inside a string
                return None
            match = _WORD.search(before)
        return None if match is None or match.group() in _OPERATORS else match.start()

    def matches(self) -> list[str]:
        """Columns that match the name at the cursor, the best first."""
        start = self._name_start()
        typed = "" if start is None else self.text()[start : self.cursorPosition()]
        return _matches(typed.lstrip("`"), self._columns)

    def _suggest(self) -> None:
        names = self.matches()
        self._model.setStringList(names)
        if names:
            self._completer.complete()
            # Qt selects the first name when the list opens: Enter would insert it
            self.popup().setCurrentIndex(QModelIndex())
        else:
            self.popup().hide()

    def insert_suggestion(self, name: str) -> None:
        """Replace the name at the cursor with ``name``, quoted when the query needs it."""
        start, end, text = self._name_start(), self.cursorPosition(), self.text()
        if start is None:
            return
        if not self._assignments:
            if text[start] == "`":  # up to the closing quote, if there is one
                closing = text.find("`", end)
                end = closing + 1 if closing >= 0 else end
            else:
                rest = text[end:]
                end = len(text) - len(re.sub(r"^\w+", "", rest))
            if not name.isidentifier() or keyword.iskeyword(name):
                name = f"`{name}`"
        self.setText(text[:start] + name + text[end:])
        self.setCursorPosition(start + len(name))
        self.popup().hide()

    def event(self, event: QEvent) -> bool:
        """Insert a suggestion with Tab (the first one by default) or Enter (if selected)."""
        if (
            isinstance(event, QKeyEvent)
            and event.type() == QEvent.Type.KeyPress
            and self.suggestions()
        ):
            row = self.popup().currentIndex().row()
            enter = event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            if event.key() == Qt.Key.Key_Tab or (enter and row >= 0):
                self.insert_suggestion(self.suggestions()[max(0, row)])
                event.accept()
                return True
        return super().event(event)


def _matches(typed: str, columns: list[str]) -> list[str]:
    """Columns containing ``typed`` (any case): equal, then starting with it, then the rest."""
    key = typed.strip().lower()
    if not key:
        return []
    found = [c for c in columns if key in c.lower()]
    if found == [typed]:  # already complete
        return []
    return sorted(found, key=lambda c: (c != typed, not c.lower().startswith(key)))
