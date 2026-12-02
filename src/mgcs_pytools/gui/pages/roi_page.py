"""Step 3 of the photometric workflow: turn-off and region of interest of the reference stars."""

from __future__ import annotations

import copy
import html
import json
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shapely
from matplotlib.backend_bases import MouseEvent
from matplotlib.widgets import PolygonSelector
from numpy.typing import ArrayLike, NDArray
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mgcs_pytools import plotting
from mgcs_pytools.plotting._figure import cmd_labels
from mgcs_pytools.statistical_membership.config import (
    PhotometricConfig,
    ReddeningParams,
    ValidationIssue,
)
from mgcs_pytools.statistical_membership.dr_correction import fit_fiducial_line, rotate_cmd

from .. import help as gui_help
from ..widgets.config_form import format_number
from ..widgets.mpl_canvas import MplCanvas

ROI_FILTER = "Region of interest (*.json);;All files (*)"
INSTRUCTIONS = (
    "<b>1.</b> Press <i>Pick turn-off</i> and click the main-sequence turn-off (the bluest "
    "point of the main sequence) on the CMD, or type its magnitude and color.<br>"
    "<b>2.</b> On the rotated CMD, where reddening moves the stars horizontally, draw a "
    "polygon around the main sequence below the turn-off: click to add vertices and click "
    "the first vertex to close it. Drag the vertices to adjust it, press Esc to start "
    "again. The stars inside it (orange) define the fiducial line (red)."
)
_PAGE_FIELDS = ("reddening.to_mag", "reddening.to_color", "reddening.roi", "reddening.ord_step")


class RoiPage(QWidget):
    """Choose the turn-off and draw the region of interest on the rotated CMD.

    Signals
    -------
    changed()
        Emitted when the turn-off or the region of interest change.
    """

    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._config = PhotometricConfig.recommended()
        self._band1: NDArray | None = None
        self._band2: NDArray | None = None
        self._rotated: tuple[NDArray, NDArray] | None = None
        self._roi: list[tuple[float, float]] | None = None
        self._n_inside = 0
        self._selector: PolygonSelector | None = None
        self._updating = False
        self._data_key: tuple[Any, ...] | None = None
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        self.to_mag_edit, self.to_color_edit = QLineEdit(), QLineEdit()
        for edit, name in ((self.to_mag_edit, "to_mag"), (self.to_color_edit, "to_color")):
            edit.setPlaceholderText("not set")
            edit.setToolTip(_help(name))
            edit.editingFinished.connect(self._on_turnoff_edited)
        self.pick_button = QPushButton("Pick turn-off")
        self.pick_button.setCheckable(True)
        self.pick_button.setToolTip("Then click the turn-off on the CMD (left).")
        help_button = QPushButton("?")
        help_button.setFixedWidth(28)
        help_button.setToolTip("Open the documentation of the region of interest.")
        help_button.clicked.connect(lambda: gui_help.open_documentation(self, "param-roi"))
        turnoff = QHBoxLayout()
        form = QFormLayout()
        form.addRow("Turn-off magnitude:", self.to_mag_edit)
        form.addRow("Turn-off color:", self.to_color_edit)
        turnoff.addLayout(form)
        turnoff.addWidget(self.pick_button, alignment=Qt.AlignmentFlag.AlignTop)
        instructions = QLabel(INSTRUCTIONS, wordWrap=True, textFormat=Qt.TextFormat.RichText)
        turnoff.addWidget(instructions, stretch=1)
        turnoff.addWidget(help_button, alignment=Qt.AlignmentFlag.AlignTop)

        self.cmd_canvas, self.rot_canvas = MplCanvas(), MplCanvas()
        self.cmd_canvas.canvas.mpl_connect("button_press_event", self._on_cmd_click)

        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["abscissa", "ordinate"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setToolTip("Vertices of the region of interest; edit them to fine-tune it.")
        self.table.itemChanged.connect(self._on_table_edited)
        self.clear_button = QPushButton("Clear")
        self.clear_button.clicked.connect(lambda: self.set_roi(None))
        self.import_button = QPushButton("Import…")
        self.import_button.setToolTip("Read turn-off and region of interest from a JSON file.")
        self.import_button.clicked.connect(self.import_dialog)
        self.export_button = QPushButton("Export…")
        self.export_button.setToolTip("Save turn-off and region of interest to a JSON file.")
        self.export_button.clicked.connect(self.export_dialog)
        buttons = QHBoxLayout()
        for button in (self.clear_button, self.import_button, self.export_button):
            buttons.addWidget(button)
        self.info = QLabel(wordWrap=True)
        self.issues = QLabel(wordWrap=True, textFormat=Qt.TextFormat.RichText)
        side = QWidget()
        side_layout = QVBoxLayout(side)
        side_layout.addWidget(QLabel("<b>Region of interest</b>"))
        side_layout.addWidget(self.table, stretch=1)
        side_layout.addLayout(buttons)
        side_layout.addWidget(self.info)
        side_layout.addWidget(self.issues)

        splitter = QSplitter()
        for widget in (self.cmd_canvas, self.rot_canvas, side):
            splitter.addWidget(widget)
        splitter.setSizes([450, 650, 260])
        layout = QVBoxLayout(self)
        layout.addLayout(turnoff)
        layout.addWidget(splitter, stretch=1)

    # ------------------------------------------------------------------ inputs
    def set_data(self, target: pd.DataFrame | None, config: PhotometricConfig) -> None:
        """Target stars and current configuration (columns, extinction, turn-off, ROI)."""
        c, r = config.columns, config.reddening
        key = (id(target), c.target_band1, c.target_band2, r.rband1, r.rband2)
        self._config = copy.deepcopy(config)
        self._show_turnoff(r.to_mag, r.to_color)
        self._roi = copy.deepcopy(r.roi)
        if key == self._data_key:
            self._draw_rotated()
            return
        self._data_key = key
        self._band1 = self._band2 = None
        if target is not None and c.target_band1 in target and c.target_band2 in target:
            b1 = pd.to_numeric(target[c.target_band1], errors="coerce").to_numpy(dtype=float)
            b2 = pd.to_numeric(target[c.target_band2], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(b1) & np.isfinite(b2)
            self._band1, self._band2 = b1[ok], b2[ok]
        self._draw_cmd()
        self._draw_rotated()

    def set_config(self, config: PhotometricConfig) -> None:
        """Show the turn-off and region of interest of ``config`` (e.g. from a session)."""
        self._config = copy.deepcopy(config)
        self._show_turnoff(config.reddening.to_mag, config.reddening.to_color)
        self._roi = copy.deepcopy(config.reddening.roi)
        self._draw_cmd()
        self._draw_rotated()

    def update_config(self, config: PhotometricConfig) -> list[ValidationIssue]:
        """Write turn-off and region of interest into ``config``; return parsing problems."""
        issues = []
        for name, edit in (("to_mag", self.to_mag_edit), ("to_color", self.to_color_edit)):
            try:
                setattr(config.reddening, name, _parse(edit.text()))
            except ValueError:
                issues.append(
                    ValidationIssue(f"reddening.{name}", f"'{edit.text()}' is not a number.")
                )
        config.reddening.roi = copy.deepcopy(self._roi)
        return issues

    def roi(self) -> list[tuple[float, float]] | None:
        """Vertices of the region of interest (None if not drawn)."""
        return copy.deepcopy(self._roi)

    def set_roi(self, vertices: list[tuple[float, float]] | None) -> None:
        """Replace the region of interest."""
        self._roi = None if not vertices else [(float(x), float(y)) for x, y in vertices]
        self._sync_selector()
        self._update_overlay()
        self.changed.emit()

    def set_turnoff(self, mag: float, color: float) -> None:
        """Set the turn-off and redraw the rotated CMD."""
        self._show_turnoff(mag, color)
        self._on_turnoff_edited()

    def refresh_plots(self) -> None:
        """Redraw after a change of theme."""
        self._draw_cmd()
        self._draw_rotated()

    # ------------------------------------------------------------------ turn-off
    def _show_turnoff(self, mag: float | None, color: float | None) -> None:
        self.to_mag_edit.setText(format_number(None if mag is None else round(mag, 4)))
        self.to_color_edit.setText(format_number(None if color is None else round(color, 4)))

    def _turnoff(self) -> tuple[float, float] | None:
        try:
            mag, color = _parse(self.to_mag_edit.text()), _parse(self.to_color_edit.text())
        except ValueError:
            return None
        return None if mag is None or color is None else (mag, color)

    def _on_turnoff_edited(self) -> None:
        turnoff = self._turnoff()
        current = (self._config.reddening.to_mag, self._config.reddening.to_color)
        if turnoff is not None and turnoff == current:
            return
        self._config.reddening.to_mag, self._config.reddening.to_color = turnoff or (None, None)
        self._update_turnoff_marker()
        self._draw_rotated()
        self.changed.emit()

    def _on_cmd_click(self, event: MouseEvent) -> None:
        if not self.pick_button.isChecked() or event.inaxes is None or event.button != 1:
            return
        if event.xdata is None or event.ydata is None:
            return
        self.pick_button.setChecked(False)
        self.set_turnoff(float(event.ydata), float(event.xdata))

    # ------------------------------------------------------------------ drawing
    def _draw_cmd(self) -> None:
        fig = self.cmd_canvas.clear()
        self._to_marker = None
        if self._band1 is None or self._band2 is None or len(self._band1) == 0:
            self.cmd_canvas.draw()
            return
        ax = fig.subplots()
        c = self._config.columns
        plotting.plot_cmd(
            self._band1, self._band2, ax, title="Target CMD",
            **cmd_labels(c.target_band1, c.target_band2),
        )  # fmt: skip
        color = self._band1 - self._band2
        ax.set(xlim=_limits(color, 0.5, 0.1), ylim=_limits(self._band1, 0.5, 0.05)[::-1])
        (self._to_marker,) = ax.plot([], [], "+", color="red", ms=18, mew=2, label="turn-off")
        self._update_turnoff_marker()

    def _update_turnoff_marker(self) -> None:
        if self._to_marker is not None:
            turnoff = self._turnoff()
            self._to_marker.set_data(([turnoff[1]], [turnoff[0]]) if turnoff else ([], []))
            self.cmd_canvas.draw()

    def _draw_rotated(self) -> None:
        fig = self.rot_canvas.clear()
        self._selector, self._rotated = None, None
        turnoff, r = self._turnoff(), self._config.reddening
        if self._band1 is None or self._band2 is None or turnoff is None:
            fig.text(0.5, 0.5, "Set the turn-off first.", ha="center", va="center")
            self.rot_canvas.draw()
            self._update_overlay()
            return
        abscissa, ordinate = rotate_cmd(self._band1, self._band2, r.rband1, r.rband2, *turnoff)
        self._rotated = (abscissa, ordinate)
        ax = fig.subplots()
        plotting.plot_rotated_cmd(abscissa, ordinate, ax=ax)
        ax.set_title("Rotated CMD (reddening vector horizontal)")
        ax.set(xlim=_limits(abscissa, 1.0, 0.1), ylim=_limits(ordinate, 1.0, 0.05)[::-1])
        self._reference = ax.scatter([], [], s=1, lw=0, c="tab:orange", label="in the region")
        (self._fiducial,) = ax.plot([], [], color="red", lw=1.5, label="fiducial line")
        ax.legend(loc="lower right", markerscale=5)
        self._selector = PolygonSelector(
            ax, self._on_polygon, useblit=True, props={"color": "tab:blue", "lw": 1.5}
        )
        self._sync_selector()
        self._update_overlay()

    def _on_polygon(self, vertices: ArrayLike, *_: object) -> None:
        if not self._updating:
            self._roi = [(float(x), float(y)) for x, y in np.asarray(vertices)]
            self._update_overlay()
            self.changed.emit()

    def _sync_selector(self) -> None:
        if self._selector is None:
            return
        self._updating = True
        try:
            if self._roi:
                self._selector.verts = self._roi
            else:
                self._selector.clear()
        finally:
            self._updating = False

    def _update_overlay(self) -> None:
        """Stars in the region, fiducial line, vertex table and messages."""
        self._fill_table()
        inside = self._inside()
        self._n_inside = int(inside.sum()) if inside is not None else 0
        if self._rotated is not None and inside is not None:
            abscissa, ordinate = self._rotated
            self._reference.set_offsets(np.column_stack((abscissa[inside], ordinate[inside])))
            self._fiducial.set_data([], [])
            if self._n_inside >= 2 and self._roi:
                fiducial = fit_fiducial_line(
                    ordinate[inside], abscissa[inside], self._config.reddening.ord_step
                )
                ys = np.array([y for _, y in self._roi])
                line = np.linspace(ys.min(), ys.max(), 200)
                self._fiducial.set_data(fiducial(line), line)
                n_bins = fiducial.n_bins
            else:
                n_bins = 0
            self.info.setText(
                f"{self._n_inside:,} stars in the region of interest, {n_bins} fiducial bins."
            )
        elif self._rotated is not None:
            self._reference.set_offsets(np.empty((0, 2)))
            self._fiducial.set_data([], [])
            self.info.setText("Draw the region of interest on the rotated CMD.")
        else:
            self.info.setText("")
        self.rot_canvas.draw()
        self._show_issues()

    def _inside(self) -> NDArray | None:
        if self._rotated is None or not self._roi or len(self._roi) < 3:
            return None
        polygon = shapely.Polygon(self._roi)
        if not polygon.is_valid:
            return None
        return shapely.contains_xy(polygon, *self._rotated)

    def _fill_table(self) -> None:
        self.table.blockSignals(True)
        vertices = self._roi or []
        self.table.setRowCount(len(vertices))
        for row, vertex in enumerate(vertices):
            for col, value in enumerate(vertex):
                self.table.setItem(row, col, QTableWidgetItem(f"{value:.4f}"))
        self.table.blockSignals(False)

    def _on_table_edited(self) -> None:
        try:
            vertices = [
                (float(_text(self.table.item(r, 0))), float(_text(self.table.item(r, 1))))
                for r in range(self.table.rowCount())
            ]
        except ValueError:
            self.info.setText("Vertex coordinates must be numbers.")
            return
        self.set_roi(vertices)

    # ------------------------------------------------------------------ validation
    def issues_list(self) -> list[ValidationIssue]:
        """Problems of the turn-off and region of interest."""
        config = copy.deepcopy(self._config)
        issues = self.update_config(config)
        issues += [i for i in config.validate() if i.field in _PAGE_FIELDS]
        if self._rotated is not None and self._roi and self._n_inside == 0:
            issues.append(
                ValidationIssue("reddening.roi", "The region of interest contains no stars.")
            )
        return issues

    def _show_issues(self) -> None:
        lines = [
            f"<span style='color:{'#c62828' if i.severity == 'error' else '#b36b00'}'>"
            f"• {html.escape(i.message)}</span>"
            for i in self.issues_list()
        ]
        self.issues.setText(
            "<br>".join(lines) if lines else "<span style='color:#2e7d32'>✔ Ready.</span>"
        )

    # ------------------------------------------------------------------ files
    def to_dict(self) -> dict[str, Any]:
        """Turn-off, extinction ratios and region of interest (JSON serializable)."""
        turnoff = self._turnoff()
        r = self._config.reddening
        return {
            "to_mag": turnoff[0] if turnoff else None,
            "to_color": turnoff[1] if turnoff else None,
            "rband1": r.rband1,
            "rband2": r.rband2,
            "roi": [list(v) for v in self._roi] if self._roi else None,
        }

    def load_dict(self, data: dict[str, Any]) -> None:
        """Restore what :meth:`to_dict` wrote (the extinction ratios are not changed)."""
        if data.get("to_mag") is not None and data.get("to_color") is not None:
            self._show_turnoff(float(data["to_mag"]), float(data["to_color"]))
            self._on_turnoff_edited()
        roi = data.get("roi")
        self.set_roi([(float(x), float(y)) for x, y in roi] if roi else None)

    def export_dialog(self) -> None:
        """Save turn-off and region of interest to a JSON file."""
        path, _ = QFileDialog.getSaveFileName(self, "Export region of interest", "", ROI_FILTER)
        if path:
            Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def import_dialog(self) -> None:
        """Read turn-off and region of interest from a JSON file."""
        path, _ = QFileDialog.getOpenFileName(self, "Import region of interest", "", ROI_FILTER)
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            self.load_dict(data)
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.critical(self, "Cannot import the region of interest", str(exc))
            return
        r = self._config.reddening
        if (data.get("rband1"), data.get("rband2")) not in ((None, None), (r.rband1, r.rband2)):
            QMessageBox.warning(
                self,
                "Different extinction ratios",
                "The region was drawn with different extinction ratios, so the rotated CMD "
                "differs: check that it still encloses the main sequence.",
            )


def _help(name: str) -> str:
    return str({f.name: f.metadata for f in fields(ReddeningParams)}[name]["help"])


def _parse(text: str) -> float | None:
    """Number in a line edit (None if empty)."""
    text = text.strip()
    return float(text) if text else None


def _text(item: QTableWidgetItem | None) -> str:
    return item.text() if item is not None else ""


def _limits(values: NDArray, percentile: float, pad: float) -> tuple[float, float]:
    """Axis range enclosing the central stars, padded by a fraction of its width."""
    lo, hi = np.percentile(values, [percentile, 100 - percentile])
    margin = pad * (hi - lo) + 1e-3
    return float(lo - margin), float(hi + margin)
