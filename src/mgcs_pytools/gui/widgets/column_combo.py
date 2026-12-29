"""Drop-down list of the catalog columns, searched by typing part of a name."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFocusEvent
from PySide6.QtWidgets import QComboBox, QWidget

from .column_edit import ColumnEdit


class _NameEdit(ColumnEdit):
    """Edit whose whole text is one column name."""

    def _name_start(self) -> int | None:
        return 0

    def insert_suggestion(self, name: str) -> None:
        """Replace the text with ``name`` and choose it."""
        self.setText(name)
        self.popup().hide()
        self.editingFinished.emit()

    def focusInEvent(self, event: QFocusEvent) -> None:  # noqa: N802 (Qt name)
        """Select the text, so that typing starts a new search."""
        super().focusInEvent(event)
        if event.reason() != Qt.FocusReason.PopupFocusReason:
            QTimer.singleShot(0, self, self.selectAll)  # after the click that gave the focus

    def focusOutEvent(self, event: QFocusEvent) -> None:  # noqa: N802 (Qt name)
        """Go on editing while the list of the suggestions opens."""
        if event.reason() != Qt.FocusReason.PopupFocusReason:
            super().focusOutEvent(event)


class ColumnCombo(QComboBox):
    """Choice of a column, from the list or by typing part of its name.

    Tab or Enter take the first column that matches, or the one selected with the arrows.
    The choice changes only to a column of the list: an incomplete name is discarded.

    Signals
    -------
    column_changed(str)
        Emitted when another column is chosen (not by :meth:`set_columns`).
    """

    column_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self._edit = _NameEdit()
        self._edit.setPlaceholderText("Type to search")
        self.setLineEdit(self._edit)
        # The edit has its own suggestions. Qt accepts None, but the PySide6 stubs do not.
        self.setCompleter(None)  # type: ignore[arg-type]
        self._edit.returnPressed.connect(self._take_first)
        self._edit.editingFinished.connect(self._commit)
        self.currentIndexChanged.connect(lambda _: self.column_changed.emit(self.currentText()))

    def lineEdit(self) -> ColumnEdit:  # noqa: N802 (Qt name)
        """The edit where the name is typed."""
        return self._edit

    def currentText(self) -> str:  # noqa: N802 (Qt name)
        """Chosen column, also while another name is being typed."""
        return self.itemText(self.currentIndex())

    def setCurrentText(self, text: str) -> None:  # noqa: N802 (Qt name)
        """Choose a column of the list (nothing happens if there is none with this name)."""
        index = self.findText(text)
        if index >= 0:
            self.setCurrentIndex(index)
            self._edit.setText(text)

    def set_columns(self, names: list[str], current: str) -> None:
        """Replace the columns, after an empty choice, without emitting signals."""
        self.blockSignals(True)
        self.clear()
        self.addItems(["", *names])
        self._edit.set_columns(names)
        self.setCurrentText(current)
        self.blockSignals(False)

    def set_column(self, name: str) -> None:
        """Choose a column, added to the list if its catalog is not loaded yet."""
        if self.findText(name) < 0:
            self.addItem(name)
        self.setCurrentText(name)

    def _take_first(self) -> None:
        """Enter: the first match, unless the name is complete."""
        if self._complete_name() is None:
            self._edit.setText(next(iter(self._edit.matches()), self.currentText()))

    def _complete_name(self) -> str | None:
        """Column with the typed name, in any case (None if there is none)."""
        typed = self._edit.text().strip()
        for flag in (Qt.MatchFlag.MatchCaseSensitive, Qt.MatchFlag(0)):
            index = self.findText(typed, Qt.MatchFlag.MatchFixedString | flag)
            if index >= 0:
                return self.itemText(index)
        return None

    def _commit(self) -> None:
        """Choose the typed column, or show the current one again."""
        name = self._complete_name()
        self.setCurrentText(self.currentText() if name is None else name)
