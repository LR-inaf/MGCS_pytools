"""Step 1 of the photometric workflow: catalogs, row selections and column mapping."""

from __future__ import annotations

import html
from dataclasses import fields

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from mgcs_pytools import plotting
from mgcs_pytools.io import guess_columns
from mgcs_pytools.plotting._figure import cmd_labels
from mgcs_pytools.statistical_membership.config import (
    ColumnMapping,
    PhotometricConfig,
    ValidationIssue,
)

from ..session import Session
from ..widgets.catalog_panel import CatalogPanel
from ..widgets.mpl_canvas import MplCanvas

TARGET_HELP = (
    "Catalog of the cluster field (target). It must contain positions, the two magnitudes "
    "and their errors."
)
PARALLEL_HELP = (
    "Catalog of the parallel (control) field, used to estimate the field-star contamination. "
    "It may be the same file as the target, with a different row selection."
)
_TARGET_ROLES = ("ra", "dec", "target_band1", "target_band2", "target_err1", "target_err2")
_PARALLEL_ROLES = ("field_band1", "field_band2")
_FRAME_LABELS = {
    "sky": "Sky: RA / Dec in degrees",
    "tangent": "Tangent plane (any unit)",
    "detector": "Detector pixels",
}


class DataPage(QWidget):
    """Load the target and parallel-field catalogs and map their columns.

    Signals
    -------
    ready_changed(bool)
        Emitted when the page becomes valid (True) or invalid (False).
    """

    ready_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._ready = False
        self.target = CatalogPanel("Target catalog", TARGET_HELP)
        self.parallel = CatalogPanel("Parallel field catalog", PARALLEL_HELP)
        self.same_file = QCheckBox("Parallel field stars are in the target file")
        self.same_file.setToolTip(
            "Use the target file for the parallel field too, selecting its stars with a "
            "different row selection (e.g. HST catalogs with both fields)."
        )
        self.same_file.toggled.connect(self._on_same_file)
        self._preview_timer = QTimer(self, singleShot=True, interval=400)
        self._preview_timer.timeout.connect(self.update_preview)
        self._build()
        self.target.changed.connect(self._on_target_changed)
        self.parallel.changed.connect(self._on_catalogs_changed)

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        catalogs = QWidget()
        left = QVBoxLayout(catalogs)
        left.addWidget(self.target, stretch=1)
        left.addWidget(self.same_file)
        left.addWidget(self.parallel, stretch=1)

        mapping = self._build_mapping()
        self.issues = QLabel(wordWrap=True, textFormat=Qt.TextFormat.RichText)
        self.canvas = MplCanvas()
        right_widget = QWidget()
        right = QVBoxLayout(right_widget)
        right.addWidget(mapping)
        right.addWidget(self.issues)
        right.addWidget(self.canvas, stretch=1)

        splitter = QSplitter()
        splitter.addWidget(catalogs)
        splitter.addWidget(right_widget)
        splitter.setSizes([600, 500])
        layout = QHBoxLayout(self)
        layout.addWidget(splitter)

    def _build_mapping(self) -> QGroupBox:
        box = QGroupBox("Columns and coordinates")
        box.setToolTip("Tell the program which catalog columns hold the required quantities.")
        form = QFormLayout(box)
        self.column_combos: dict[str, QComboBox] = {}
        for f in fields(ColumnMapping):
            combo = QComboBox()
            combo.setToolTip(f.metadata["help"])
            combo.currentTextChanged.connect(self._on_mapping_changed)
            self.column_combos[f.name] = combo
            form.addRow(f.metadata["label"] + ":", combo)
        self.frame_combo = QComboBox()
        for key, label in _FRAME_LABELS.items():
            self.frame_combo.addItem(label, key)
        meta = {f.name: f.metadata for f in fields(PhotometricConfig)}
        self.frame_combo.setToolTip(meta["coordinate_frame"]["help"])
        self.frame_combo.currentIndexChanged.connect(self._on_frame_changed)
        self.scale_spin = QDoubleSpinBox(decimals=6, minimum=1e-6, maximum=1e6, value=1.0)
        self.scale_spin.setSuffix(" arcsec / unit")
        self.scale_spin.setToolTip(meta["coordinate_scale"]["help"])
        form.addRow("Coordinate frame:", self.frame_combo)
        form.addRow("Coordinate scale:", self.scale_spin)
        self._on_frame_changed()
        return box

    # ------------------------------------------------------------------ events
    def _on_same_file(self, checked: bool) -> None:
        self.parallel.set_file_controls_enabled(not checked)
        if checked:
            self._share_target_file()

    def _share_target_file(self) -> None:
        loaded = self.target.loaded_file()
        raw = self.target.raw()
        if loaded is not None and raw is not None:
            self.parallel.set_loaded(*loaded, raw)

    def _on_target_changed(self) -> None:
        if self.same_file.isChecked() and self.target.raw() is not self.parallel.raw():
            self._share_target_file()
        self._on_catalogs_changed()

    def _on_catalogs_changed(self) -> None:
        self._refresh_column_choices()
        self._validate()
        self._preview_timer.start()

    def _on_mapping_changed(self) -> None:
        self._validate()
        self._preview_timer.start()

    def _on_frame_changed(self) -> None:
        self.scale_spin.setEnabled(self.frame_combo.currentData() != "sky")

    # ------------------------------------------------------------------ columns
    def _refresh_column_choices(self) -> None:
        target_cols = _columns(self.target.raw())
        parallel_cols = _columns(self.parallel.raw())
        guesses = guess_columns(target_cols)
        for role, combo in self.column_combos.items():
            choices = parallel_cols if role in _PARALLEL_ROLES else target_cols
            if not choices:
                continue  # catalog not loaded yet: keep the choice (e.g. from a session)
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems([""] + choices)
            preferred = current if current in choices else guesses.get(role, "")
            combo.setCurrentText(preferred)
            combo.blockSignals(False)

    def column_mapping(self) -> ColumnMapping:
        """Column mapping chosen by the user (empty strings for unset roles)."""
        return ColumnMapping(**{role: c.currentText() for role, c in self.column_combos.items()})

    def set_column_mapping(self, mapping: ColumnMapping) -> None:
        """Select the columns of ``mapping`` (added to the choices if not loaded yet)."""
        for role, combo in self.column_combos.items():
            value = getattr(mapping, role)
            if value and combo.findText(value) < 0:
                combo.addItem(value)
            combo.setCurrentText(value)

    # ------------------------------------------------------------------ validation
    def _validate(self) -> None:
        issues = self.issues_list()
        errors = [i for i in issues if i.severity == "error"]
        lines = [
            f"<span style='color:{'#c62828' if i.severity == 'error' else '#b36b00'}'>• {html.escape(i.message)}</span>"
            for i in issues
        ]
        self.issues.setText(
            "<br>".join(lines) if lines else "<span style='color:#2e7d32'>✔ Data ready.</span>"
        )
        ready = not errors
        if ready != self._ready:
            self._ready = ready
            self.ready_changed.emit(ready)

    def issues_list(self) -> list[ValidationIssue]:
        """Problems that prevent (errors) or may affect (warnings) the analysis."""
        target, parallel = self.target.selected(), self.parallel.selected()
        if target is None or parallel is None:
            return [ValidationIssue("catalogs", "Load the target and the parallel field catalogs.")]
        mapping = self.column_mapping()
        unset = [f.metadata["label"] for f in fields(ColumnMapping) if not getattr(mapping, f.name)]
        if unset:
            return [ValidationIssue("columns", "Choose the columns: " + ", ".join(unset) + ".")]
        config = PhotometricConfig(columns=mapping)
        issues = self._selection_issues(mapping)
        issues += config.validate_catalogs(target, parallel)
        issues += _nan_warnings(target, mapping.target_columns(), "target")
        issues += _nan_warnings(parallel, mapping.field_columns(), "parallel field")
        issues += _sentinel_warnings(target, [mapping.target_band1, mapping.target_band2], "target")
        issues += _error_warnings(target, [mapping.target_err1, mapping.target_err2])
        issues += _sentinel_warnings(
            parallel, [mapping.field_band1, mapping.field_band2], "parallel field"
        )
        if len(target) == 0 or len(parallel) == 0:
            issues.append(ValidationIssue("catalogs", "A row selection keeps no stars."))
        return issues

    def _selection_issues(self, mapping: ColumnMapping) -> list[ValidationIssue]:
        """With a shared file, the target and parallel rows must be selected differently."""
        if not self.same_file.isChecked():
            return []
        if self.target.query_edit.text().strip() != self.parallel.query_edit.text().strip():
            return []
        return [
            ValidationIssue(
                "catalogs",
                "Target and parallel field come from the same file with the same row "
                "selection, so they contain the same stars. Write a row selection for each, "
                f"e.g. '{mapping.target_band1} > 0' for the target and "
                f"'{mapping.field_band1} > 0' for the parallel field.",
            )
        ]

    def is_ready(self) -> bool:
        """True when catalogs and columns are valid."""
        return self._ready

    # ------------------------------------------------------------------ preview
    def update_preview(self) -> None:
        """Draw the target and parallel-field CMDs with the mapped magnitudes."""
        fig = self.canvas.clear()
        target, parallel, mapping = (
            self.target.selected(),
            self.parallel.selected(),
            self.column_mapping(),
        )
        roles_ok = all(
            getattr(mapping, r)
            for r in ("target_band1", "target_band2", "field_band1", "field_band2")
        )
        if target is None or parallel is None or not roles_ok:
            self.canvas.draw()
            return
        ax_t, ax_p = fig.subplots(1, 2, sharex=True, sharey=True)
        labels = cmd_labels(mapping.target_band1, mapping.target_band2)
        b1, b2 = mapping.target_band1, mapping.target_band2
        f1, f2 = mapping.field_band1, mapping.field_band2
        try:
            plotting.plot_cmd(
                target[b1], target[b2], ax_t, title=f"Target ({len(target):,})", **labels
            )
            plotting.plot_cmd(
                parallel[f1], parallel[f2], ax_p, inverty=False,
                title=f"Parallel field ({len(parallel):,})", **labels,
            )  # fmt: skip
            ax_t.set(**robust_cmd_limits(target[b1], target[b2]))
        except (KeyError, ValueError, TypeError):
            fig.clear()
        self.canvas.draw()

    def refresh_plots(self) -> None:
        """Redraw after a change of theme."""
        self.update_preview()

    # ------------------------------------------------------------------ session
    def update_session(self, session: Session) -> None:
        """Write the state of the page into ``session``."""
        session.target = self.target.source()
        session.parallel = self.parallel.source()
        session.parallel_same_file = self.same_file.isChecked()
        session.config.columns = self.column_mapping()
        session.config.coordinate_frame = self.frame_combo.currentData()
        session.config.coordinate_scale = self.scale_spin.value()

    def load_session(self, session: Session) -> None:
        """Restore the page from ``session`` (catalogs are read in the background)."""
        self.same_file.setChecked(session.parallel_same_file)
        self.set_column_mapping(session.config.columns)
        self.frame_combo.setCurrentIndex(
            max(0, self.frame_combo.findData(session.config.coordinate_frame))
        )
        self.scale_spin.setValue(session.config.coordinate_scale)
        self.target.set_source(session.target)
        self.parallel.set_source(session.parallel, load=not session.parallel_same_file)


def robust_cmd_limits(band1: pd.Series, band2: pd.Series) -> dict[str, tuple[float, float]]:
    """CMD limits enclosing the central 99% of the stars (magnitude axis inverted)."""
    b1 = pd.to_numeric(band1, errors="coerce").to_numpy(dtype=float)
    color = b1 - pd.to_numeric(band2, errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(b1) & np.isfinite(color)
    if not ok.any():
        return {}
    c_lo, c_hi = np.percentile(color[ok], [0.5, 99.5])
    m_lo, m_hi = np.percentile(b1[ok], [0.5, 99.5])
    pad_c, pad_m = 0.1 * (c_hi - c_lo) + 0.05, 0.05 * (m_hi - m_lo) + 0.1
    return {"xlim": (c_lo - pad_c, c_hi + pad_c), "ylim": (m_hi + pad_m, m_lo - pad_m)}


def _columns(df: pd.DataFrame | None) -> list[str]:
    """Column names of a catalog (empty when not loaded)."""
    return [] if df is None else [str(c) for c in df.columns]


LARGE_ERROR = 1.0
"""Photometric errors at or above this value [mag] make a magnitude unusable."""

SENTINEL_MAGNITUDE = 90.0
"""Magnitudes at or above this value (or exactly 0) are usually missing-value codes."""


def _error_warnings(df: pd.DataFrame, columns: list[str]) -> list[ValidationIssue]:
    """Warn about photometric errors of 1 mag or more, often missing-value codes.

    When several Voronoi grids are averaged the magnitudes are perturbed with their
    errors: such stars land at random positions of the CMD and get a meaningless
    membership.
    """
    issues = []
    for column in columns:
        if column not in df.columns:
            continue
        errors = pd.to_numeric(df[column], errors="coerce")
        large = errors[errors >= LARGE_ERROR]
        if large.empty:
            continue
        message = f"{len(large):,} target stars have {column} >= {LARGE_ERROR:g} mag"
        counts = large.value_counts()
        if counts.iloc[0] >= max(10, 0.1 * len(large)):  # one repeated value: a code
            message += (
                f" ({counts.iloc[0]:,} equal to {counts.index[0]:g}, probably a missing-value code)"
            )
        issues.append(
            ValidationIssue(
                "columns",
                message + ". With more than one Voronoi grid their magnitudes are perturbed by "
                "these errors and their membership becomes meaningless: exclude them with "
                f"the row selection, e.g. '{column} < {LARGE_ERROR:g}'.",
                severity="warning",
            )
        )
    return issues


def _sentinel_warnings(df: pd.DataFrame, bands: list[str], name: str) -> list[ValidationIssue]:
    """Warn about magnitudes equal to 0 or >= 90, typical codes of a missing measurement."""
    issues = []
    for band in bands:
        if band not in df.columns:
            continue
        mag = pd.to_numeric(df[band], errors="coerce").to_numpy(dtype=float)
        n_bad = int(((mag == 0) | (mag >= SENTINEL_MAGNITUDE)).sum())
        if n_bad:
            issues.append(
                ValidationIssue(
                    "columns",
                    f"{n_bad:,} {name} stars have {band} = 0 or >= {SENTINEL_MAGNITUDE:g}, "
                    f"usually a missing-value code: exclude them with the row selection "
                    f"(e.g. '{band} > 0') or the missing-value codes.",
                    severity="warning",
                )
            )
    return issues


def _nan_warnings(df: pd.DataFrame, columns: list[str], name: str) -> list[ValidationIssue]:
    """Warn about selected stars with missing values in the mapped columns."""
    present = [c for c in columns if c in df.columns]
    numeric = df[present].apply(pd.to_numeric, errors="coerce")
    n_bad = int((~np.isfinite(numeric.to_numpy(dtype=float))).any(axis=1).sum())
    if n_bad == 0:
        return []
    return [
        ValidationIssue(
            "columns",
            f"{n_bad:,} {name} stars have missing or non-numeric values in the chosen columns; "
            "exclude them with the row selection.",
            severity="warning",
        )
    ]
