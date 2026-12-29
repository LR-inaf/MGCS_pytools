"""Step 1 of the photometric workflow: catalogs, row selections and column mapping."""

from __future__ import annotations

import html
from dataclasses import fields, replace

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from mgcs_pytools import plotting
from mgcs_pytools.io import guess_columns
from mgcs_pytools.plotting._figure import cmd_labels
from mgcs_pytools.statistical_membership.config import (
    ColumnMapping,
    FieldSelection,
    PhotometricConfig,
    ValidationIssue,
)
from mgcs_pytools.statistical_membership.field_selection import CatalogSplit, split_catalog

from ..session import Session
from ..widgets.catalog_panel import CatalogPanel
from ..widgets.field_region import FieldRegionEditor
from ..widgets.mpl_canvas import MplCanvas

TARGET_HELP = (
    "Catalog of the cluster field (target). It must contain positions, the two magnitudes "
    "and their errors."
)
PARALLEL_HELP = (
    "Catalog of the parallel (control) field, used to estimate the field-star contamination. "
    "It may be the same file as the target, with a different row selection."
)
FIELD_SOURCES = {
    "separate": ("Separate file", "The parallel field is another catalog file."),
    "query": (
        "Target file, selected by rows",
        "The target file also contains the parallel field: select its stars with a different "
        "row selection (e.g. HST catalogs with both fields).",
    ),
    "position": (
        "Target file, selected by position",
        "No parallel field: take the field stars from the outskirts of the target catalog.",
    ),
}
FIELD_TAB = "Parallel field catalog"
REGION_TAB = "Field region"
_TARGET_LABELS = {
    "ra": "X / RA",
    "dec": "Y / Dec",
    "target_band1": "Band 1",
    "target_band2": "Band 2",
    "target_err1": "Error 1",
    "target_err2": "Error 2",
}
_PARALLEL_LABELS = {
    "field_ra": "X / RA",
    "field_dec": "Y / Dec",
    "field_band1": "Band 1",
    "field_band2": "Band 2",
}
_CONFIG_METADATA = {f.name: f.metadata for f in fields(PhotometricConfig)}
SAME_FRAME = "target"
"""Choice of the field frame that takes the frame and the scale of the target."""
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
        self.target = CatalogPanel("File and rows", TARGET_HELP)
        self.parallel = CatalogPanel("File and rows", PARALLEL_HELP)
        self.region_editor = FieldRegionEditor()
        self.source_combo = QComboBox()
        for key, (label, tip) in FIELD_SOURCES.items():
            self.source_combo.addItem(label, key)
            self.source_combo.setItemData(
                self.source_combo.count() - 1, tip, Qt.ItemDataRole.ToolTipRole
            )
        self.source_combo.setToolTip("Where the field stars come from.")
        self._minstars = PhotometricConfig().minstars
        self._split_cache: tuple[pd.DataFrame, str, CatalogSplit] | None = None
        self._editor_key: tuple[object, ...] | None = None
        self._preview_timer = QTimer(self, singleShot=True, interval=400)
        self._preview_timer.timeout.connect(self.update_preview)
        self._region_timer = QTimer(self, singleShot=True, interval=300)
        self._region_timer.timeout.connect(self.refresh)
        self._build()
        self.source_combo.currentIndexChanged.connect(self._on_source)
        self.region_editor.changed.connect(self._region_timer.start)
        self.target.changed.connect(self._on_target_changed)
        self.parallel.changed.connect(self._on_catalogs_changed)

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        self.column_combos: dict[str, QComboBox] = {}
        self.frame_combo = self._frame_combo("coordinate_frame", dict(_FRAME_LABELS))
        self.scale_spin = self._scale_spin("coordinate_scale")
        self.field_frame_combo = self._frame_combo(
            "field_coordinate_frame", {SAME_FRAME: "Same as the target", **_FRAME_LABELS}
        )
        self.field_scale_spin = self._scale_spin("field_coordinate_scale")

        target_tab = QWidget()
        layout = QVBoxLayout(target_tab)
        layout.addWidget(self.target, stretch=1)
        layout.addWidget(self._columns_box(_TARGET_LABELS, self.frame_combo, self.scale_spin))

        parallel = QWidget()
        layout = QVBoxLayout(parallel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.parallel, stretch=1)
        self._field_columns = self._columns_box(
            _PARALLEL_LABELS, self.field_frame_combo, self.field_scale_spin
        )
        layout.addWidget(self._field_columns)
        self.field_stack = QStackedWidget()
        self.field_stack.addWidget(parallel)
        self.field_stack.addWidget(self.region_editor)
        source = QHBoxLayout()
        source.addWidget(QLabel("Field stars:"))
        source.addWidget(self.source_combo, stretch=1)
        field_tab = QWidget()
        layout = QVBoxLayout(field_tab)
        layout.addLayout(source)
        layout.addWidget(self.field_stack, stretch=1)

        self.tabs = QTabWidget()
        self.tabs.addTab(target_tab, "Target catalog")
        self.tabs.addTab(field_tab, FIELD_TAB)

        self.issues = QLabel(wordWrap=True, textFormat=Qt.TextFormat.RichText)
        self.canvas = MplCanvas()
        right_widget = QWidget()
        right = QVBoxLayout(right_widget)
        right.addWidget(self.issues)
        right.addWidget(self.canvas, stretch=1)

        splitter = QSplitter()
        splitter.addWidget(self.tabs)
        splitter.addWidget(right_widget)
        splitter.setSizes([600, 500])
        page = QHBoxLayout(self)
        page.addWidget(splitter)
        self._on_frame_changed()

    def _frame_combo(self, name: str, choices: dict[str, str]) -> QComboBox:
        combo = QComboBox()
        for key, label in choices.items():
            combo.addItem(label, key)
        combo.setToolTip(_CONFIG_METADATA[name]["help"])
        combo.currentIndexChanged.connect(self._on_frame_changed)
        return combo

    def _scale_spin(self, name: str) -> QDoubleSpinBox:
        spin = QDoubleSpinBox(decimals=6, minimum=1e-6, maximum=1e6, value=1.0)
        spin.setSuffix(" arcsec / unit")
        spin.setToolTip(_CONFIG_METADATA[name]["help"])
        spin.valueChanged.connect(self._on_mapping_changed)
        return spin

    def _columns_box(
        self, labels: dict[str, str], frame: QComboBox, scale: QDoubleSpinBox
    ) -> QGroupBox:
        """Columns and coordinates of a catalog, two settings per row."""
        box = QGroupBox("Columns and coordinates")
        box.setToolTip("Tell the program which catalog columns hold the required quantities.")
        metadata = {f.name: f.metadata for f in fields(ColumnMapping)}
        rows: list[tuple[str, QWidget]] = []
        for role, label in labels.items():
            combo = QComboBox()
            combo.setToolTip(metadata[role]["help"])
            combo.currentTextChanged.connect(self._on_mapping_changed)
            self.column_combos[role] = combo
            rows.append((label, combo))
        rows += [("Frame", frame), ("Scale", scale)]
        grid = QGridLayout(box)
        for i, (label, widget) in enumerate(rows):
            row, column = divmod(i, 2)
            widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            grid.addWidget(QLabel(f"{label}:"), row, 2 * column)
            grid.addWidget(widget, row, 2 * column + 1)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        return box

    # ------------------------------------------------------------------ events
    def field_source(self) -> str:
        """Where the field stars come from (a key of :data:`FIELD_SOURCES`)."""
        return str(self.source_combo.currentData())

    def set_field_source(self, source: str) -> None:
        """Choose where the field stars come from."""
        self.source_combo.setCurrentIndex(self.source_combo.findData(source))

    def _by_position(self) -> bool:
        return self.field_source() == "position"

    def _on_source(self) -> None:
        source = self.field_source()
        self.field_stack.setCurrentIndex(1 if self._by_position() else 0)
        self.tabs.setTabText(1, REGION_TAB if self._by_position() else FIELD_TAB)
        # by position, the columns and the coordinates are those of the target
        self._field_columns.setEnabled(not self._by_position())
        self.parallel.set_file_controls_enabled(source != "query")
        if source == "query":
            self._share_target_file()
        self._on_catalogs_changed()

    def _share_target_file(self) -> None:
        loaded = self.target.loaded_file()
        raw = self.target.raw()
        if loaded is not None and raw is not None:
            self.parallel.set_loaded(*loaded, raw)

    def _on_target_changed(self) -> None:
        if self.field_source() == "query" and self.target.raw() is not self.parallel.raw():
            self._share_target_file()
        self._on_catalogs_changed()

    def _on_catalogs_changed(self) -> None:
        self._refresh_column_choices()
        self._on_mapping_changed()

    def _on_mapping_changed(self) -> None:
        self._update_region_map()
        self._validate()
        self._preview_timer.start()

    def _on_frame_changed(self) -> None:
        self.scale_spin.setEnabled(self.frame_combo.currentData() != "sky")
        self.field_scale_spin.setEnabled(
            self.field_frame_combo.currentData() not in (SAME_FRAME, "sky")
        )
        if self._by_position():
            self._on_mapping_changed()

    def refresh(self) -> None:
        """Validate and draw the current state now."""
        self._region_timer.stop()
        self._validate()
        self.update_preview()

    # ------------------------------------------------------------------ field by position
    def _update_region_map(self) -> None:
        """Pass the star positions to the region editor, when they change."""
        if not self._by_position():
            return
        df, mapping = self.target.selected(), self.column_mapping()
        frame, scale = self.frame_combo.currentData(), self.scale_spin.value()
        key = (id(df), mapping.ra, mapping.dec, frame, scale)
        if key == self._editor_key:
            return
        self._editor_key = key
        if df is None or mapping.ra not in df or mapping.dec not in df:
            self.region_editor.clear_data()
            return
        x, y = (pd.to_numeric(df[c], errors="coerce") for c in (mapping.ra, mapping.dec))
        self.region_editor.set_data(x.to_numpy(), y.to_numpy(), frame, scale)

    def field_selection(self) -> FieldSelection:
        """Field selection of the page (the radii are kept with the other sources)."""
        selection = self.region_editor.selection()
        return selection if self._by_position() else replace(selection, mode="parallel")

    def _field_frame(self) -> tuple[str | None, float | None]:
        """Coordinate frame and scale of the field (None to use those of the target)."""
        frame = self.field_frame_combo.currentData()
        return (None, None) if frame == SAME_FRAME else (frame, self.field_scale_spin.value())

    def _page_config(self) -> PhotometricConfig:
        """Configuration with the settings of this page."""
        field_frame, field_scale = self._field_frame()
        return PhotometricConfig(
            columns=self.column_mapping(),
            coordinate_frame=self.frame_combo.currentData(),
            coordinate_scale=self.scale_spin.value(),
            field_coordinate_frame=field_frame,
            field_coordinate_scale=field_scale,
            center=self.region_editor.center() if self._by_position() else None,
            field_selection=self.field_selection(),
            minstars=self._minstars,
        )

    def split(self) -> CatalogSplit:
        """Target and field stars separated by position (computed again when needed).

        Raises
        ------
        ValueError, KeyError
            If the catalog, the columns or the regions are not valid.
        """
        df, config = self.target.selected(), self._page_config()
        if df is None:
            raise ValueError("Load the target catalog.")
        key = config.to_json()
        if (
            self._split_cache is None
            or self._split_cache[0] is not df
            or self._split_cache[1] != key
        ):
            self._split_cache = (df, key, split_catalog(df, config))
        return self._split_cache[2]

    def catalogs(self) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
        """Target and field stars (None when not available)."""
        if not self._by_position():
            return self.target.selected(), self.parallel.selected()
        try:
            split = self.split()
        except (KeyError, ValueError):
            return None, None
        return split.target, split.field

    def resolved(self, config: PhotometricConfig) -> PhotometricConfig:
        """``config`` with the field area and center computed from the regions.

        It is returned unchanged with a parallel field.
        """
        self._minstars = config.minstars
        if not self._by_position():
            return config
        try:
            computed = self.split().config
        except (KeyError, ValueError):
            return config
        return replace(config, parallel_fov=computed.parallel_fov, center=computed.center)

    def split_issues(self) -> list[ValidationIssue]:
        """Warnings about the regions (none with a parallel field)."""
        if not self._by_position():
            return []
        try:
            return list(self.split().issues)
        except (KeyError, ValueError) as exc:
            return [ValidationIssue("field_selection", str(exc))]

    # ------------------------------------------------------------------ columns
    def _refresh_column_choices(self) -> None:
        target_cols = _columns(self.target.raw())
        parallel_cols = _columns(self.parallel.raw())
        guesses = guess_columns(target_cols)
        guesses |= {f"field_{role}": c for role, c in guess_columns(parallel_cols).items()}
        for role, combo in self.column_combos.items():
            choices = parallel_cols if role in _PARALLEL_LABELS else target_cols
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
        field_ra, field_dec, *_ = mapping.field_columns()  # those of the target if not set
        mapping = replace(mapping, field_ra=field_ra, field_dec=field_dec)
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
        if self._by_position():
            return self._position_issues()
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

    def _position_issues(self) -> list[ValidationIssue]:
        """Problems of a catalog whose field stars are selected by position."""
        self.region_editor.status.setText("")
        catalog, mapping = self.target.selected(), self.column_mapping()
        if catalog is None:
            return [ValidationIssue("catalogs", "Load the target catalog.")]
        unset = [
            f.metadata["label"]
            for f in fields(ColumnMapping)
            if f.name in _TARGET_LABELS and not getattr(mapping, f.name)
        ]
        if unset:
            return [ValidationIssue("columns", "Choose the columns: " + ", ".join(unset) + ".")]
        config = self._page_config()
        issues = self.region_editor.issues_list() + config.field_selection.validate()
        issues += config.validate_catalogs(catalog, catalog)
        if any(i.severity == "error" for i in issues):
            return issues
        issues += self.split_issues()
        target, field = self.catalogs()
        if target is None or field is None:
            return issues
        area = self.split().field_area
        self.region_editor.status.setText(
            f"{len(target):,} target stars, {len(field):,} field stars, field area "
            f"{area:.4g} deg^2 ({area * 3600:.2f} arcmin^2)."
        )
        bands = [mapping.target_band1, mapping.target_band2]
        issues += _nan_warnings(target, mapping.target_columns(), "target")
        issues += _nan_warnings(field, bands, "field")
        issues += _sentinel_warnings(target, bands, "target")
        issues += _error_warnings(target, [mapping.target_err1, mapping.target_err2])
        issues += _sentinel_warnings(field, bands, "field")
        return issues

    def _selection_issues(self, mapping: ColumnMapping) -> list[ValidationIssue]:
        """With a shared file, the target and parallel rows must be selected differently."""
        if self.field_source() != "query":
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
        """Draw the target and field CMDs with the mapped magnitudes."""
        fig = self.canvas.clear()
        mapping = self.column_mapping()
        target, parallel = self.catalogs()
        b1, b2 = mapping.target_band1, mapping.target_band2
        f1, f2 = self._page_config().field_bands()
        if target is None or parallel is None or not all((b1, b2, f1, f2)):
            self.canvas.draw()
            return
        ax_t, ax_p = fig.subplots(1, 2, sharex=True, sharey=True)
        labels = cmd_labels(mapping.target_band1, mapping.target_band2)
        name = "Field" if self._by_position() else "Parallel field"
        try:
            plotting.plot_cmd(
                target[b1], target[b2], ax_t, title=f"Target ({len(target):,})", **labels
            )
            plotting.plot_cmd(
                parallel[f1], parallel[f2], ax_p, inverty=False,
                title=f"{name} ({len(parallel):,})", **labels,
            )  # fmt: skip
            ax_t.set(**robust_cmd_limits(target[b1], target[b2]))
        except (KeyError, ValueError, TypeError):
            fig.clear()
        self.canvas.draw()

    def refresh_plots(self) -> None:
        """Redraw after a change of theme."""
        self.region_editor.redraw()
        self.update_preview()

    # ------------------------------------------------------------------ session
    def update_session(self, session: Session) -> None:
        """Write the state of the page into ``session``."""
        session.target = self.target.source()
        session.parallel = self.parallel.source()
        session.parallel_same_file = self.field_source() == "query"
        session.config.columns = self.column_mapping()
        session.config.coordinate_frame = self.frame_combo.currentData()
        session.config.coordinate_scale = self.scale_spin.value()
        frame, scale = self._field_frame()
        session.config.field_coordinate_frame = frame
        session.config.field_coordinate_scale = scale
        session.config.field_selection = self.field_selection()
        if self._by_position():  # the area and the default center are computed when needed
            session.config.center = self.region_editor.center()
            session.config.parallel_fov = None

    def load_session(self, session: Session) -> None:
        """Restore the page from ``session`` (catalogs are read in the background)."""
        selection = session.config.field_selection
        self._minstars = session.config.minstars
        self.region_editor.set_selection(selection, session.config.center)
        source = "query" if session.parallel_same_file else "separate"
        self.set_field_source("position" if selection.is_spatial else source)
        self.set_column_mapping(session.config.columns)
        self.frame_combo.setCurrentIndex(
            max(0, self.frame_combo.findData(session.config.coordinate_frame))
        )
        self.scale_spin.setValue(session.config.coordinate_scale)
        field_frame, field_scale = (
            session.config.field_coordinate_frame,
            session.config.field_coordinate_scale,
        )
        self.field_frame_combo.setCurrentIndex(
            max(0, self.field_frame_combo.findData(field_frame or SAME_FRAME))
        )
        self.field_scale_spin.setValue(1.0 if field_scale is None else field_scale)
        self.target.set_source(session.target)
        self.parallel.set_source(session.parallel, load=self.field_source() == "separate")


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
