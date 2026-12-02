"""Step 1 of the proper-motion workflow: catalog, row selection and diagram columns."""

from __future__ import annotations

import html
from dataclasses import fields

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from mgcs_pytools.mcmc.config import VPDColumns
from mgcs_pytools.plotting._figure import foreground
from mgcs_pytools.statistical_membership.config import ValidationIssue

from ..session import CatalogSource
from ..widgets.catalog_panel import CatalogPanel
from ..widgets.mpl_canvas import MplCanvas

CATALOG_HELP = (
    "Catalog with the proper motions (or any pair of quantities forming the diagram) and "
    "their errors. Use the row selection for quality cuts, e.g. "
    "'(pmra_error**2 + pmdec_error**2)**0.5 < 0.66'."
)
_AXIS_KEYS = {"x": ("pmra", "pm_ra"), "y": ("pmdec", "pm_dec")}


def guess_vpd_columns(columns: list[str]) -> dict[str, str]:
    """Guess the diagram columns from common proper-motion names.

    Exact names (``pmra``, ``pm_ra``...) are preferred; correlation columns such as
    ``ra_pmra_corr`` are ignored. Errors are the columns starting with the chosen value
    column and containing ``err``.
    """
    guesses: dict[str, str] = {}
    for axis, keys in _AXIS_KEYS.items():
        candidates = [
            c
            for c in columns
            if any(k in c.lower() for k in keys)
            and "err" not in c.lower()
            and not _is_correlation(c)
        ]
        exact = [c for c in candidates if c.lower() in keys]
        if not (exact or candidates):
            continue
        value = (exact or candidates)[0]
        guesses[axis] = value
        errors = [c for c in columns if c.lower().startswith(value.lower()) and "err" in c.lower()]
        if errors:
            guesses[f"err_{axis}"] = errors[0]
    return guesses


def _is_correlation(name: str) -> bool:
    """Gaia-like correlation columns, e.g. ``ra_pmra_corr`` or ``pmra_pmdec_corr``."""
    low = name.lower()
    return low.endswith("_corr") and low.startswith(("ra_", "dec_", "parallax_", "pmra_pmdec"))


def robust_limits(values: NDArray, pad: float = 0.1) -> tuple[float, float]:
    """Range of the central 98% of the values, padded."""
    lo, hi = np.percentile(values, [1, 99])
    margin = pad * (hi - lo) + 1e-3
    return float(lo - margin), float(hi + margin)


class VpdDataPage(QWidget):
    """Load the proper-motion catalog and choose the columns of the diagram.

    Signals
    -------
    ready_changed(bool)
        Emitted when the page becomes valid (True) or invalid (False).
    """

    ready_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._ready = False
        self.catalog = CatalogPanel("Proper-motion catalog", CATALOG_HELP)
        self.catalog.changed.connect(self._on_catalog_changed)
        self._preview_timer = QTimer(self, singleShot=True, interval=400)
        self._preview_timer.timeout.connect(self.update_preview)
        box = QGroupBox("Columns of the diagram")
        form = QFormLayout(box)
        self.column_combos: dict[str, QComboBox] = {}
        for f in fields(VPDColumns):
            combo = QComboBox()
            combo.setToolTip(f.metadata["help"])
            combo.currentTextChanged.connect(self._on_mapping_changed)
            self.column_combos[f.name] = combo
            form.addRow(f.metadata["label"] + ":", combo)
        self.issues = QLabel(wordWrap=True, textFormat=Qt.TextFormat.RichText)
        self.canvas = MplCanvas()
        right = QWidget()
        column = QVBoxLayout(right)
        column.addWidget(box)
        column.addWidget(self.issues)
        column.addWidget(self.canvas, stretch=1)
        splitter = QSplitter()
        splitter.addWidget(self.catalog)
        splitter.addWidget(right)
        splitter.setSizes([600, 500])
        layout = QHBoxLayout(self)
        layout.addWidget(splitter)
        self._validate()

    # ------------------------------------------------------------------ columns
    def _on_catalog_changed(self) -> None:
        raw = self.catalog.raw()
        names = [] if raw is None else [str(c) for c in raw.columns]
        if names:  # while the catalog loads, keep the choices (e.g. of a session)
            guesses = guess_vpd_columns(names)
            for role, combo in self.column_combos.items():
                current = combo.currentText()
                combo.blockSignals(True)
                combo.clear()
                combo.addItems([""] + names)
                combo.setCurrentText(current if current in names else guesses.get(role, ""))
                combo.blockSignals(False)
        self._on_mapping_changed()

    def _on_mapping_changed(self) -> None:
        self._validate()
        self._preview_timer.start()

    def columns(self) -> VPDColumns:
        """Columns chosen by the user (empty strings for unset roles)."""
        return VPDColumns(**{role: c.currentText() for role, c in self.column_combos.items()})

    def set_columns(self, columns: VPDColumns) -> None:
        """Select the columns (added to the choices if not loaded yet)."""
        for role, combo in self.column_combos.items():
            value = getattr(columns, role)
            if value and combo.findText(value) < 0:
                combo.addItem(value)
            combo.setCurrentText(value)

    # ------------------------------------------------------------------ data
    def stars(self) -> pd.DataFrame | None:
        """Selected stars with finite values in the four columns (None if not ready)."""
        selected = self.catalog.selected()
        cols = self.columns().as_list()
        if selected is None or not all(cols) or not all(c in selected.columns for c in cols):
            return None
        values = selected[cols].apply(pd.to_numeric, errors="coerce")
        ok = np.isfinite(values.to_numpy(dtype=float)).all(axis=1)
        return selected[ok]

    def data(self) -> NDArray | None:
        """Array (N, 4) of x, y, err_x, err_y of the usable stars, or None."""
        stars = self.stars()
        if stars is None:
            return None
        return stars[self.columns().as_list()].to_numpy(dtype=float)

    # ------------------------------------------------------------------ validation
    def issues_list(self) -> list[ValidationIssue]:
        """Problems that prevent (errors) or may affect (warnings) the analysis."""
        selected = self.catalog.selected()
        if selected is None:
            return [ValidationIssue("catalog", "Load the proper-motion catalog.")]
        cols = self.columns()
        unset = [f.metadata["label"] for f in fields(VPDColumns) if not getattr(cols, f.name)]
        if unset:
            return [ValidationIssue("columns", "Choose the columns: " + ", ".join(unset) + ".")]
        missing = [c for c in cols.as_list() if c not in selected.columns]
        if missing:
            return [ValidationIssue("columns", f"Missing columns: {', '.join(missing)}.")]
        stars = self.stars()
        n = 0 if stars is None else len(stars)
        issues = []
        if n < len(selected):
            issues.append(
                ValidationIssue(
                    "columns",
                    f"{len(selected) - n:,} selected stars have missing values and are ignored.",
                    severity="warning",
                )
            )
        if n < 10:
            issues.append(ValidationIssue("catalog", "Fewer than 10 usable stars."))
        elif stars is not None:
            errors = stars[[cols.err_x, cols.err_y]].to_numpy(dtype=float)
            if (errors <= 0).any():
                issues.append(
                    ValidationIssue(
                        "columns", "Some errors are zero or negative: check the error columns.",
                        severity="warning",
                    )
                )  # fmt: skip
        return issues

    def _validate(self) -> None:
        issues = self.issues_list()
        lines = [
            f"<span style='color:{'#c62828' if i.severity == 'error' else '#b36b00'}'>"
            f"• {html.escape(i.message)}</span>"
            for i in issues
        ]
        stars = self.stars()
        ok = f"✔ {len(stars):,} stars ready." if stars is not None and len(stars) else ""
        self.issues.setText(
            "<br>".join(lines) if lines else f"<span style='color:#2e7d32'>{ok}</span>"
        )
        ready = not any(i.severity == "error" for i in issues)
        if ready != self._ready:
            self._ready = ready
            self.ready_changed.emit(ready)

    def is_ready(self) -> bool:
        """True when catalog and columns are valid."""
        return self._ready

    # ------------------------------------------------------------------ preview
    def update_preview(self) -> None:
        """Draw the vector point diagram of the usable stars."""
        fig = self.canvas.clear()
        data = self.data()
        if data is not None and len(data):
            ax = fig.subplots()
            ax.scatter(data[:, 0], data[:, 1], s=4, lw=0, alpha=0.6, color=foreground())
            cols = self.columns()
            ax.set(
                xlabel=cols.x, ylabel=cols.y, title=f"Vector point diagram ({len(data):,} stars)",
                xlim=robust_limits(data[:, 0]), ylim=robust_limits(data[:, 1]), aspect="equal",
            )  # fmt: skip
        self.canvas.draw()

    def refresh_plots(self) -> None:
        """Redraw after a change of theme."""
        self.update_preview()

    # ------------------------------------------------------------------ session
    def source(self) -> CatalogSource:
        """Catalog file, table, row selection and missing-value codes."""
        return self.catalog.source()

    def load_source(self, source: CatalogSource, columns: VPDColumns) -> None:
        """Restore the page from a session (the catalog is read in the background)."""
        self.set_columns(columns)
        self.catalog.set_source(source)
