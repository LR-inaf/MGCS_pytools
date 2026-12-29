"""Panel to open a catalog, pick its table, select rows and preview it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from mgcs_pytools.io import detect_format, list_tables, read_catalog

from ..session import CatalogSource
from ..workers import FunctionWorker, run_in_background
from .column_edit import ColumnEdit
from .dataframe_model import DataFrameModel

FILE_FILTER = (
    "Catalogs (*.csv *.tsv *.tab *.txt *.dat *.cat *.fits *.fit *.fts *.fits.gz *.h5 *.hdf5 *.hdf *.v1);;"
    "All files (*)"
)


def parse_sentinels(text: str) -> dict[str, float]:
    """Parse ``"col = value, col2 = value2"`` into a dictionary.

    Raises
    ------
    ValueError
        If an entry is not ``name = number``.
    """
    sentinels: dict[str, float] = {}
    for item in filter(None, (part.strip() for part in text.split(","))):
        name, sep, value = item.partition("=")
        if not sep or not name.strip():
            raise ValueError(f"Missing-value code {item!r} must look like 'column = value'.")
        try:
            sentinels[name.strip()] = float(value)
        except ValueError as exc:
            raise ValueError(
                f"Missing-value code {item!r}: {value.strip()!r} is not a number."
            ) from exc
    return sentinels


def format_sentinels(sentinels: dict[str, float]) -> str:
    """Inverse of :func:`parse_sentinels`."""
    return ", ".join(f"{name} = {value:g}" for name, value in sentinels.items())


def load_catalog_task(path: str, table: str | None) -> dict[str, Any]:
    """Read a catalog and list its tables (runs in a worker thread)."""
    fmt = detect_format(path)
    tables = list_tables(path, fmt)
    table = table if table in tables else (tables[0] if tables else None)
    return {"path": path, "format": fmt, "tables": tables, "table": table,
            "df": read_catalog(path, fmt, table)}  # fmt: skip


class CatalogPanel(QGroupBox):
    """Open a catalog, choose its table, select rows and show a preview.

    Signals
    -------
    changed
        Emitted when the selected rows change (new file, table, selection or codes).
    loading(bool)
        Emitted when a file starts (True) or ends (False) loading.
    """

    changed = Signal()
    loading = Signal(bool)

    def __init__(self, title: str, help_text: str, parent: QWidget | None = None) -> None:
        super().__init__(title, parent)
        self.setToolTip(help_text)
        self._raw: pd.DataFrame | None = None
        self._selected: pd.DataFrame | None = None
        self._format: str | None = None
        self._path: str | None = None
        self._worker: FunctionWorker | None = None
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        self.path_edit = QLineEdit(readOnly=True, placeholderText="No file selected")
        self.browse = QPushButton("Open…")
        self.browse.setToolTip("Choose a catalog: CSV, TSV, whitespace ASCII, FITS or HDF5.")
        self.browse.clicked.connect(self._choose_file)
        self.table_combo = QComboBox()
        self.table_combo.setToolTip("Table (FITS extension or HDF5 dataset) to read.")
        self.table_combo.activated.connect(lambda _: self._reload_table())
        self.query_edit = ColumnEdit()
        self.query_edit.setPlaceholderText("e.g. mag1 > 0 and flag == 1")
        self.query_edit.setToolTip(
            "Keep only the rows matching this expression (pandas query syntax: and, or, "
            "not, ==, !=, <, >; quote column names with spaces in backticks). Empty = all rows. The column "
            "names are suggested while typing: Tab inserts the first one."
        )
        self.sentinel_edit = ColumnEdit(assignments=True)
        self.sentinel_edit.setPlaceholderText("e.g. mag1 = 99.99, err1 = 9.99")
        self.sentinel_edit.setToolTip(
            "Values that mean 'not measured' in a column; they are turned into missing "
            "values (NaN) before the row selection. Format: column = value, column = value."
        )
        for edit in (self.query_edit, self.sentinel_edit):
            edit.editingFinished.connect(self.apply_selection)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.model = DataFrameModel()
        self.preview = QTableView()
        self.preview.setModel(self.model)
        self.preview.setToolTip(
            "First 200 selected rows (the row header is the row number in the file)."
        )

        file_row = QHBoxLayout()
        file_row.addWidget(self.path_edit)
        file_row.addWidget(self.browse)
        form = self._form = QFormLayout()
        form.addRow("File:", file_row)
        form.addRow("Table:", self.table_combo)
        form.addRow("Row selection:", self.query_edit)
        form.addRow("Missing-value codes:", self.sentinel_edit)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.status)
        layout.addWidget(self.preview, stretch=1)
        self._set_table_choices([], None)

    # ------------------------------------------------------------------ loading
    def _choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open catalog", "", FILE_FILTER)
        if path:
            self.open_file(path)

    def _reload_table(self) -> None:
        if self._path:
            self.open_file(self._path, self.table_combo.currentText() or None)

    def open_file(self, path: str, table: str | None = None) -> None:
        """Read ``path`` in the background (the panel is updated when done)."""
        self._set_busy(True, f"Reading {Path(path).name}…")
        self._worker = run_in_background(
            load_catalog_task, path, table, on_finished=self._on_loaded, on_failed=self._on_failed
        )

    def _on_loaded(self, result: dict[str, Any]) -> None:
        self.set_loaded(
            result["path"], result["format"], result["tables"], result["table"], result["df"]
        )
        self._set_busy(False)

    def _on_failed(self, message: str) -> None:
        self._set_busy(False)
        self._show_error(f"Could not read the file: {message}")

    def set_loaded(
        self, path: str, fmt: str, tables: list[str], table: str | None, df: pd.DataFrame
    ) -> None:
        """Show an already read catalog (also used to share a file between panels)."""
        self._path, self._format, self._raw = path, fmt, df
        self.path_edit.setText(path)
        self._set_table_choices(tables, table)
        for edit in (self.query_edit, self.sentinel_edit):
            edit.set_columns([str(c) for c in df.columns])
        self.apply_selection()

    def _set_table_choices(self, tables: list[str], current: str | None) -> None:
        self.table_combo.blockSignals(True)
        self.table_combo.clear()
        self.table_combo.addItems(tables)
        if current:
            self.table_combo.setCurrentText(current)
        self.table_combo.setEnabled(len(tables) > 1)
        self._form.setRowVisible(self.table_combo, bool(tables))  # only FITS and HDF5
        self.table_combo.blockSignals(False)

    def _set_busy(self, busy: bool, message: str = "") -> None:
        self.browse.setEnabled(not busy)
        if busy:
            self._set_status(message)
        self.loading.emit(busy)

    # ------------------------------------------------------------------ selection
    def apply_selection(self) -> None:
        """Apply the missing-value codes and the row selection to the loaded catalog."""
        if self._raw is None:
            return
        try:
            selected = self.source().apply(self._raw)
        except ValueError as exc:
            self._selected = None
            self._show_error(str(exc))
        else:
            self._selected = selected
            self._set_status(
                f"{self._format} · {len(selected):,} of {len(self._raw):,} rows selected · "
                f"{self._raw.shape[1]} columns"
            )
        self.model.set_dataframe(self._selected)
        self.changed.emit()

    def _set_status(self, text: str) -> None:
        self.status.setStyleSheet("")
        self.status.setText(text)

    def _show_error(self, text: str) -> None:
        self.status.setStyleSheet("color: #c62828;")
        self.status.setText(text)

    # ------------------------------------------------------------------ state
    def source(self) -> CatalogSource:
        """Current file, table, row selection and missing-value codes.

        Raises
        ------
        ValueError
            If the missing-value codes cannot be parsed.
        """
        return CatalogSource(
            path=self._path,
            format=self._format,
            table=self.table_combo.currentText() or None,
            query=self.query_edit.text().strip(),
            sentinels=parse_sentinels(self.sentinel_edit.text()),
        )

    def set_source(self, source: CatalogSource, load: bool = True) -> None:
        """Restore a source (from a session) and optionally read its file."""
        self.query_edit.setText(source.query)
        self.sentinel_edit.setText(format_sentinels(source.sentinels))
        if load and source.path:
            self.open_file(source.path, source.table)

    def raw(self) -> pd.DataFrame | None:
        """Whole catalog as read from the file (None before loading)."""
        return self._raw

    def selected(self) -> pd.DataFrame | None:
        """Selected rows (None if nothing is loaded or the selection is invalid)."""
        return self._selected

    def loaded_file(self) -> tuple[str, str, list[str], str | None] | None:
        """``(path, format, tables, table)`` of the loaded file, or None."""
        if self._path is None or self._format is None:
            return None
        tables = [self.table_combo.itemText(i) for i in range(self.table_combo.count())]
        return self._path, self._format, tables, self.table_combo.currentText() or None

    def set_file_controls_enabled(self, enabled: bool) -> None:
        """Enable or disable the choice of file and table (rows can still be selected)."""
        self.browse.setEnabled(enabled)
        self.table_combo.setEnabled(enabled and self.table_combo.count() > 1)
