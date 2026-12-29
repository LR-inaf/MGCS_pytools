"""Form generated from the metadata of a configuration dataclass."""

from __future__ import annotations

from dataclasses import Field, fields
from typing import Any, Callable, Sequence

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
    QToolButton,
    QWidget,
)

from mgcs_pytools.statistical_membership.config import ValidationIssue

INT_LIMIT = 2_000_000_000


def format_number(value: float | int | None) -> str:
    """Text of a number in a line edit (empty for None)."""
    return "" if value is None else f"{value:g}"


class ConfigForm(QWidget):
    """Editors for some fields of a configuration dataclass.

    The editor of each field is chosen from its type and metadata (see
    :func:`mgcs_pytools.statistical_membership.config.param`): a check box for booleans, a
    combo box for fields with ``choices``, a spin box for integers and a line edit for the
    other numbers (empty means None for optional fields). The label, the tooltip, the unit
    and a "?" button opening the documentation section come from the metadata.

    Parameters
    ----------
    cls : type
        The dataclass (e.g. ``PhotometricConfig``).
    names : sequence of str
        Fields to show, in order.
    prefix : str, optional
        Prefix of the field paths in the validation issues (e.g. ``"reddening."``).
    open_help : callable or None, optional
        Called with the documentation anchor when a "?" button is pressed.

    Signals
    -------
    changed()
        Emitted when the user edits a value.
    """

    changed = Signal()

    def __init__(
        self,
        cls: type,
        names: Sequence[str],
        prefix: str = "",
        open_help: Callable[[str], object] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.prefix = prefix
        self._fields: dict[str, Field[Any]] = {f.name: f for f in fields(cls)}
        self.editors: dict[str, QWidget] = {}
        self.labels: dict[str, QLabel] = {}
        self.layout_ = QFormLayout(self)
        for name in names:
            self._add_row(self._fields[name], open_help)

    # ------------------------------------------------------------------ building
    def _add_row(self, f: Field[Any], open_help: Callable[[str], object] | None) -> None:
        meta = f.metadata
        editor = self._make_editor(f)
        editor.setToolTip(meta["help"])
        self.editors[f.name] = editor
        row = QHBoxLayout()
        row.addWidget(editor, stretch=1)
        if meta["unit"]:
            row.addWidget(QLabel(meta["unit"]))
        if open_help is not None and meta["anchor"]:
            button = QToolButton()
            button.setText("?")
            button.setToolTip("Open the documentation of this parameter.")
            button.clicked.connect(lambda _=False, a=meta["anchor"]: open_help(a))
            row.addWidget(button)
        label = QLabel(meta["label"] + ":")
        label.setToolTip(meta["help"])
        self.labels[f.name] = label
        self.layout_.addRow(label, row)

    def _make_editor(self, f: Field[Any]) -> QWidget:
        meta, kind = f.metadata, str(f.type)
        if kind == "bool":
            box = QCheckBox()
            box.toggled.connect(self.changed)
            return box
        if meta["choices"]:
            combo = QComboBox()
            combo.addItems(list(meta["choices"]))
            combo.currentTextChanged.connect(self.changed)
            return combo
        if kind == "int":
            spin = QSpinBox()
            spin.setRange(int(meta["minimum"] or 0), int(meta["maximum"] or INT_LIMIT))
            spin.setGroupSeparatorShown(True)
            spin.valueChanged.connect(self.changed)
            return spin
        edit = QLineEdit()
        if "None" in kind:
            edit.setPlaceholderText("not set")
        edit.textEdited.connect(self.changed)
        return edit

    # ------------------------------------------------------------------ values
    def set_values(self, obj: Any) -> None:
        """Show the values of a dataclass instance (no ``changed`` signal)."""
        for name, editor in self.editors.items():
            value = getattr(obj, name)
            editor.blockSignals(True)
            if isinstance(editor, QCheckBox):
                editor.setChecked(bool(value))
            elif isinstance(editor, QComboBox):
                editor.setCurrentText(str(value))
            elif isinstance(editor, QSpinBox):
                editor.setValue(int(value))
            elif isinstance(editor, QLineEdit):
                editor.setText(format_number(value))
            editor.blockSignals(False)

    def apply_to(self, obj: Any) -> list[ValidationIssue]:
        """Write the edited values into ``obj``; return the values that cannot be parsed.

        Unparsable fields keep their previous value in ``obj``.
        """
        issues = []
        for name, editor in self.editors.items():
            try:
                setattr(obj, name, self._value(name, editor))
            except ValueError as exc:
                issues.append(ValidationIssue(self.prefix + name, str(exc)))
        return issues

    def _value(self, name: str, editor: QWidget) -> Any:
        if isinstance(editor, QCheckBox):
            return editor.isChecked()
        if isinstance(editor, QComboBox):
            return editor.currentText()
        if isinstance(editor, QSpinBox):
            return editor.value()
        assert isinstance(editor, QLineEdit)
        f = self._fields[name]
        text, kind = editor.text().strip(), str(f.type)
        label = f.metadata["label"]
        if not text:
            if "None" in kind:
                return None
            raise ValueError(f"{label} is required.")
        try:
            return int(text) if kind.startswith("int") else float(text)
        except ValueError:
            raise ValueError(f"{label}: '{text}' is not a number.") from None

    def set_enabled(self, name: str, enabled: bool) -> None:
        """Enable or disable the editor (and its label) of a field."""
        self.editors[name].setEnabled(enabled)
        self.labels[name].setEnabled(enabled)

    def set_visible(self, name: str, visible: bool) -> None:
        """Show or hide the row of a field."""
        self.layout_.setRowVisible(self.labels[name], visible)
