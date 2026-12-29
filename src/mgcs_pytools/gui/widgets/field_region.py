"""Editor of the target and field regions of a single catalog, on a sky map."""

from __future__ import annotations

import copy

import numpy as np
from matplotlib.backend_bases import MouseEvent
from matplotlib.patches import Circle, Polygon
from matplotlib.widgets import PolygonSelector
from numpy.typing import ArrayLike, NDArray
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from mgcs_pytools.plotting._figure import foreground
from mgcs_pytools.statistical_membership.config import FieldSelection, ValidationIssue
from mgcs_pytools.statistical_membership.coordinates import (
    frame_center,
    from_tangent_arcsec,
    to_tangent_arcsec,
)

from .. import help as gui_help
from .config_form import ConfigForm, format_number
from .mpl_canvas import MplCanvas

HELP = (
    "Separate the target and the field stars by position in the target catalog, when no "
    "parallel field exists. Take the field as far from the cluster as possible."
)
MODES = {"radius": "Circle and ring", "polygon": "Polygons"}
RADII = ("target_radius", "field_inner", "field_outer")
TARGET_COLOR, FIELD_COLOR = "tab:orange", "tab:blue"
GRAB_PIXELS = 8
"""A circle is dragged when the mouse is pressed within this distance from it."""

Vertices = list[tuple[float, float]]


class FieldRegionEditor(QGroupBox):
    """Choose the target and the field region with radii or polygons.

    The map shows the catalog on the tangent plane [arcsec]. The circles can be dragged;
    the polygons are drawn on the map and stored in the units of the catalog.

    Signals
    -------
    changed()
        Emitted when the user edits the regions or their center.
    """

    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Field stars in the target catalog", parent)
        self.setToolTip(HELP)
        self._selection = FieldSelection("radius")
        self._data: tuple[NDArray, NDArray, str, float] | None = None
        self._selector: PolygonSelector | None = None
        self._syncing = False
        self._grabbed: str | None = None
        self._redraw_timer = QTimer(self, singleShot=True, interval=200)
        self._redraw_timer.timeout.connect(self.redraw)
        self._build()
        self._update_mode()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        self.mode_combo = QComboBox()
        for key, label in MODES.items():
            self.mode_combo.addItem(label, key)
        self.mode_combo.setToolTip(
            "Circle and ring: the target is a disc around the center and the field a ring. "
            "Polygons: draw the two regions on the map."
        )
        self.mode_combo.currentIndexChanged.connect(self._on_mode)
        self.center_edits = (QLineEdit(), QLineEdit())
        center = QVBoxLayout()
        for edit, axis in zip(self.center_edits, ("X / RA", "Y / Dec")):
            edit.setPlaceholderText(f"{axis}: catalog center")
            edit.setToolTip(
                "Cluster center, in the units of the coordinate columns: center of the circles "
                "and of the spatial regions. Empty: center of the catalog."
            )
            edit.textEdited.connect(self._on_center)
            center.addWidget(edit)
        top = QFormLayout()
        top.addRow("Regions:", self.mode_combo)
        top.addRow("Cluster center:", center)
        self.form = ConfigForm(
            FieldSelection,
            (*RADII, "tidal_radius"),
            "field_selection.",
            lambda anchor: gui_help.open_documentation(self, anchor),
        )
        self.form.changed.connect(self._on_form)

        self.draw_target = QPushButton("Draw target")
        self.draw_field = QPushButton("Draw field")
        self._draw_group = QButtonGroup(self)  # exclusive: one polygon is edited at a time
        self.polygon_tools = QWidget()
        tools = QHBoxLayout(self.polygon_tools)
        tools.setContentsMargins(0, 0, 0, 0)
        for button in (self.draw_target, self.draw_field):
            button.setCheckable(True)
            button.setToolTip(
                "Click on the map to add vertices and click the first one to close the "
                "polygon; then drag the vertices to adjust it."
            )
            button.toggled.connect(self._on_draw_button)
            self._draw_group.addButton(button)
            tools.addWidget(button)
        self.clear_button = QPushButton("Clear")
        self.clear_button.setToolTip("Delete the polygon being drawn.")
        self.clear_button.clicked.connect(lambda: self.set_drawn_polygon(None))
        tools.addWidget(self.clear_button)

        self.canvas = MplCanvas(toolbar=False)  # the mouse edits the regions
        self.canvas.setMinimumSize(280, 280)
        canvas = self.canvas.canvas
        canvas.mpl_connect("button_press_event", self._on_press)
        canvas.mpl_connect("motion_notify_event", self._on_motion)
        canvas.mpl_connect("button_release_event", self._on_release)
        self.status = QLabel(wordWrap=True)
        controls = QVBoxLayout()
        controls.addLayout(top)
        controls.addWidget(self.form)
        controls.addWidget(self.polygon_tools)
        controls.addWidget(self.status)
        controls.addStretch(1)
        layout = QHBoxLayout(self)
        layout.addLayout(controls, stretch=2)
        layout.addWidget(self.canvas, stretch=3)

    # ------------------------------------------------------------------ values
    def set_selection(self, selection: FieldSelection, center: tuple[float, float] | None) -> None:
        """Show a selection (no ``changed`` signal)."""
        self._selection = copy.deepcopy(selection)
        if self._selection.mode not in MODES:  # parallel field: values for a later choice
            self._selection.mode = "radius"
        self.mode_combo.blockSignals(True)
        self.mode_combo.setCurrentIndex(self.mode_combo.findData(self._selection.mode))
        self.mode_combo.blockSignals(False)
        self.form.set_values(self._selection)
        for edit, value in zip(self.center_edits, center or (None, None)):
            edit.setText("" if value is None else repr(float(value)))
        self._update_mode()

    def selection(self) -> FieldSelection:
        """Copy of the selection; values that cannot be parsed are not applied."""
        return copy.deepcopy(self._selection)

    def center(self) -> tuple[float, float] | None:
        """Cluster center (None: center of the catalog, or an invalid text)."""
        try:
            x, y = (float(edit.text()) for edit in self.center_edits)
        except ValueError:
            return None
        return (x, y) if np.isfinite((x, y)).all() else None

    def issues_list(self) -> list[ValidationIssue]:
        """Values that cannot be parsed."""
        issues = self.form.apply_to(self.selection())
        if self.center() is None and any(edit.text().strip() for edit in self.center_edits):
            message = "The cluster center needs two numbers, or none."
            issues.append(ValidationIssue("center", message))
        return issues

    def set_data(self, x: ArrayLike, y: ArrayLike, frame: str, scale: float) -> None:
        """Positions of the catalog stars, in the units of the coordinate columns."""
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        self._data = (x[ok], y[ok], frame, scale) if ok.any() else None
        self.redraw()

    def clear_data(self) -> None:
        """Forget the catalog."""
        self._data = None
        self.redraw()

    # ------------------------------------------------------------------ edits
    def _on_mode(self) -> None:
        self._selection.mode = self.mode_combo.currentData()
        self._update_mode()
        self.changed.emit()

    def _update_mode(self) -> None:
        polygons = self._selection.mode == "polygon"
        for name in RADII:
            self.form.set_visible(name, not polygons)
        self.polygon_tools.setVisible(polygons)
        if polygons and self._draw_group.checkedButton() is None:
            self.draw_target.setChecked(True)  # redraws
        else:
            self.redraw()

    def _on_form(self) -> None:
        self.form.apply_to(self._selection)
        self._draw_overlay()
        self.changed.emit()

    def _on_center(self) -> None:
        self._redraw_timer.start()
        self.changed.emit()

    def _on_draw_button(self, checked: bool) -> None:
        if checked:
            self._draw_overlay()

    # ------------------------------------------------------------------ map
    def _projection(self) -> tuple[tuple[float, float], str, float] | None:
        """Center, frame and scale of the map."""
        if self._data is None:
            return None
        x, y, frame, scale = self._data
        return self.center() or frame_center(x, y, frame), frame, scale

    def redraw(self) -> None:
        """Draw the stars and the regions."""
        self._redraw_timer.stop()
        self._drop_selector()
        fig = self.canvas.clear()
        projection = self._projection()
        if self._data is None or projection is None:
            self.canvas.draw()
            return
        xi, eta = to_tangent_arcsec(self._data[0], self._data[1], *projection)
        ax = fig.subplots()
        ax.scatter(xi, eta, s=1, lw=0, color=foreground(), alpha=0.4)
        ax.plot(0, 0, "+", color="red", ms=10)
        sky = projection[1] == "sky"
        ax.set(
            aspect="equal",
            xlabel=r"$\Delta\alpha\,\cos\delta$ [arcsec]" if sky else "x [arcsec]",
            ylabel=r"$\Delta\delta$ [arcsec]" if sky else "y [arcsec]",
        )
        ax.set(xlim=ax.get_xlim(), ylim=ax.get_ylim())  # not changed by the regions
        if sky:
            ax.invert_xaxis()
        self._draw_overlay()

    def _draw_overlay(self) -> None:
        """Draw the regions over the stars."""
        self._drop_selector()
        if not self.canvas.figure.axes:
            return
        ax = self.canvas.figure.axes[0]
        for patch in list(ax.patches):
            patch.remove()
        s = self._selection
        circles = [(s.tidal_radius, "0.5", "--")]
        if s.mode == "radius":
            circles += [
                (s.target_radius, TARGET_COLOR, "-"),
                (s.field_inner, FIELD_COLOR, "-"),
                (s.field_outer, FIELD_COLOR, "-"),
            ]
        for radius, color, style in circles:
            if radius:
                ax.add_patch(Circle((0, 0), radius, fill=False, ec=color, ls=style, lw=1.5))
        if s.mode == "polygon":
            self._draw_polygons()
        self.canvas.draw()

    def _draw_polygons(self) -> None:
        """The polygon being edited in a selector, the other one as an outline."""
        ax = self.canvas.figure.axes[0]
        active = self._active_polygon()
        for name, color in (("target_polygon", TARGET_COLOR), ("field_polygon", FIELD_COLOR)):
            vertices = self._to_map(getattr(self._selection, name))
            if name == active:
                self._selector = PolygonSelector(
                    ax, self._on_polygon, useblit=True, props={"color": color, "lw": 1.5}
                )
                if vertices:
                    self._syncing = True
                    self._selector.verts = vertices
                    self._syncing = False
            elif vertices:
                ax.add_patch(Polygon(vertices, fill=False, ec=color, lw=1.5))

    def _drop_selector(self) -> None:
        if self._selector is not None:
            self._selector.set_active(False)
            self._selector.disconnect_events()
            self._selector.set_visible(False)
            self._selector = None

    # ------------------------------------------------------------------ polygons
    def _active_polygon(self) -> str:
        return "field_polygon" if self.draw_field.isChecked() else "target_polygon"

    def set_drawn_polygon(self, vertices: Vertices | None) -> None:
        """Replace the polygon being drawn (vertices on the map [arcsec])."""
        self._store_polygon(vertices)
        self._draw_overlay()
        self.changed.emit()

    def _on_polygon(self, vertices: ArrayLike, *_: object) -> None:
        if not self._syncing:
            self._store_polygon([(float(x), float(y)) for x, y in np.asarray(vertices)])
            self.changed.emit()

    def _store_polygon(self, vertices: Vertices | None) -> None:
        projection = self._projection()
        stored: Vertices | None = None
        if vertices and projection is not None:
            xy = np.asarray(vertices, dtype=float)
            x, y = from_tangent_arcsec(xy[:, 0], xy[:, 1], *projection)
            stored = list(zip(x.tolist(), y.tolist()))
        setattr(self._selection, self._active_polygon(), stored)

    def _to_map(self, vertices: Vertices | None) -> Vertices:
        projection = self._projection()
        if not vertices or projection is None:
            return []
        xy = np.asarray(vertices, dtype=float)
        xi, eta = to_tangent_arcsec(xy[:, 0], xy[:, 1], *projection)
        return list(zip(xi.tolist(), eta.tolist()))

    # ------------------------------------------------------------------ dragging circles
    def _on_press(self, event: MouseEvent) -> None:
        if self._selection.mode != "radius" or event.button != 1 or event.inaxes is None:
            return
        distance = _pixels_from_center(event)
        nearest = min(
            (abs(distance - radius * _pixels_per_arcsec(event)), name)
            for name in RADII
            if (radius := getattr(self._selection, name) or np.inf)
        )
        self._grabbed = nearest[1] if nearest[0] <= GRAB_PIXELS else None

    def _on_motion(self, event: MouseEvent) -> None:
        if self._grabbed is None or event.inaxes is None:
            return
        radius = _pixels_from_center(event) / _pixels_per_arcsec(event)
        setattr(self._selection, self._grabbed, float(format_number(round(radius, 1))))
        self.form.set_values(self._selection)
        self._draw_overlay()

    def _on_release(self, _event: MouseEvent) -> None:
        if self._grabbed is not None:
            self._grabbed = None
            self.changed.emit()


def _pixels_per_arcsec(event: MouseEvent) -> float:
    """Scale of the map (the same on both axes)."""
    assert event.inaxes is not None
    (x0, y0), (x1, y1) = event.inaxes.transData.transform([(0, 0), (1, 0)])
    return float(np.hypot(x1 - x0, y1 - y0))


def _pixels_from_center(event: MouseEvent) -> float:
    """Distance of the mouse from the center of the map."""
    assert event.inaxes is not None
    x0, y0 = event.inaxes.transData.transform((0, 0))
    return float(np.hypot(event.x - x0, event.y - y0))
