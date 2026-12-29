"""Dialog to tell how a text catalog is read, when it is not recognized."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QPlainTextEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from mgcs_pytools.io import TextLayout
from mgcs_pytools.text_table import find_table, first_lines, standard_format

_SEPARATOR_LABELS = {
    "space": "Spaces or tabs",
    "tab": "Tab",
    "comma": "Comma  ,",
    "semicolon": "Semicolon  ;",
    "pipe": "Vertical bar  |",
}
_PREVIEW_LINES = 100
_SHOWN_NAMES = 12
_AUTOMATIC = -1  # lowest value of the spin boxes, shown as "Automatic"


class TextLayoutDialog(QDialog):
    """Separator, line of the names and first row of a text catalog, next to its first lines.

    Parameters
    ----------
    path : str or pathlib.Path
        Catalog.
    fmt : str
        Its format, one of :data:`mgcs_pytools.io.TEXT_FORMATS`.
    layout : TextLayout
        Options shown at the beginning.
    """

    def __init__(
        self, path: str | Path, fmt: str, layout: TextLayout, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._path, self._format = Path(path), fmt
        self.setWindowTitle(f"Reading options: {self._path.name}")
        self.resize(760, 520)

        self.preview = QPlainTextEdit(readOnly=True)
        self.preview.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.preview.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        lines = first_lines(self._path, _PREVIEW_LINES)
        self.preview.setPlainText("\n".join(f"{i:4d}  {ln}" for i, ln in enumerate(lines, 1)))

        self.separator_combo = QComboBox()
        self.separator_combo.addItem("Automatic", None)
        for key, label in _SEPARATOR_LABELS.items():
            self.separator_combo.addItem(label, key)
        self.separator_combo.setCurrentIndex(self.separator_combo.findData(layout.separator))
        self.header_spin = _line_spin(layout.header_line)
        self.header_spin.setToolTip("Line with the column names; 0 if the file has no names.")
        self.data_spin = _line_spin(layout.data_line)
        self.data_spin.setToolTip("First line with the values of a star.")
        self.result_label = QLabel(wordWrap=True)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        form = QFormLayout()
        form.addRow("Separator:", self.separator_combo)
        form.addRow("Line of the column names:", self.header_spin)
        form.addRow("First line of data:", self.data_spin)
        page = QVBoxLayout(self)
        page.addWidget(QLabel("First lines of the file, with their numbers:"))
        page.addWidget(self.preview, stretch=1)
        page.addLayout(form)
        page.addWidget(self.result_label)
        page.addWidget(self.buttons)
        self.separator_combo.currentIndexChanged.connect(self._update_result)
        self.header_spin.valueChanged.connect(self._update_result)
        self.data_spin.valueChanged.connect(self._update_result)
        self._update_result()

    def text_layout(self) -> TextLayout:
        """Options chosen by the user.

        Raises
        ------
        ValueError
            If the data start before the names.
        """
        header, data = self.header_spin.value(), self.data_spin.value()
        return TextLayout(
            separator=self.separator_combo.currentData(),
            header_line=None if header == _AUTOMATIC else header,
            data_line=None if data == _AUTOMATIC else data,
        )

    def _update_result(self) -> None:
        """Show the columns found with the current options, or why they are wrong."""
        try:
            text, valid = self._describe(self.text_layout()), True
        except ValueError as exc:
            text, valid = str(exc), False
        self.result_label.setStyleSheet("" if valid else "color: #c62828;")
        self.result_label.setText(text)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(valid)

    def _describe(self, layout: TextLayout) -> str:
        if layout.is_automatic and standard_format(first_lines(self._path)) is not None:
            return "The header follows a standard format, which is read automatically."
        table = find_table(self._path, self._format, layout)
        found, names = table.layout, [name for name in table.names if name]
        shown = ", ".join(names[:_SHOWN_NAMES]) + (", …" if len(names) > _SHOWN_NAMES else "")
        if table.standard or found.header_line == 0:
            origin = "from the header" if table.standard else "not in the file"
        else:
            origin = f"from line {found.header_line}"
        separator = _SEPARATOR_LABELS[found.separator or "space"].lower()
        return (
            f"{len(names)} columns (names {origin}): {shown}\n"
            f"Data from line {found.data_line}; separator: {separator}"
        )


def _line_spin(value: int | None) -> QSpinBox:
    """Line number, or "Automatic"."""
    spin = QSpinBox(minimum=_AUTOMATIC, maximum=1_000_000)
    spin.setSpecialValueText("Automatic")
    spin.setValue(_AUTOMATIC if value is None else value)
    return spin
