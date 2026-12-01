"""Matplotlib figure embedded in a Qt widget, with the navigation toolbar."""

from __future__ import annotations

from typing import Literal
from weakref import WeakKeyDictionary

import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

ASPECTS = {
    "default": "As plotted",
    "equal": "Equal",
    "auto": "Auto (fill)",
}
"""Aspect modes of the plots: as drawn by the plotting function (sky maps equal, CMDs
filling the panel), the same scale on both axes, or filling the panel."""


def plot_axes(figure: Figure) -> list[Axes]:
    """Axes of a figure that show data (color bars excluded)."""
    return [ax for ax in figure.axes if ax.get_label() != "<colorbar>"]


def apply_aspect(figure: Figure, aspect: str) -> None:
    """Set the aspect of every data axes of ``figure`` (``"equal"`` or ``"auto"``).

    ``"default"`` leaves the figure as drawn.
    """
    if aspect == "default":
        return
    if aspect == "equal":
        value: Literal["auto", "equal"] = "equal"
    elif aspect == "auto":
        value = "auto"
    else:
        raise ValueError(f"Unknown aspect {aspect!r}; use one of {tuple(ASPECTS)}.")
    for ax in plot_axes(figure):
        ax.set_aspect(value, adjustable="box")


class MplCanvas(QWidget):
    """A :class:`matplotlib.figure.Figure` shown in the GUI.

    The figure is not managed by pyplot: pass :attr:`figure` (or its axes) to the
    functions of :mod:`mgcs_pytools.plotting` and call :meth:`draw`. The toolbar has
    zoom/pan/save buttons and the choice of the aspect of the axes, which also applies to
    the saved images.

    Parameters
    ----------
    toolbar : bool, optional
        Show the toolbar. Default is True.
    parent : QWidget or None, optional
        Parent widget.
    """

    def __init__(self, toolbar: bool = True, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.figure = Figure(layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self._drawn_aspects: WeakKeyDictionary[Axes, float | Literal["auto", "equal"]] = (
            WeakKeyDictionary()
        )
        self.aspect_combo = QComboBox()
        for key, label in ASPECTS.items():
            self.aspect_combo.addItem(label, key)
        self.aspect_combo.setToolTip(
            "Aspect of the plots, also used when saving them. 'As plotted': sky maps with "
            "the same scale on both axes, diagrams filling the panel. 'Equal': one unit "
            "has the same length on both axes. 'Auto': the plots fill the panel."
        )
        self.aspect_combo.currentIndexChanged.connect(lambda _: self.draw())
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(0, 0, 0, 0)
        self.toolbar: NavigationToolbar2QT | None = None
        self.toolbar_row = QHBoxLayout()
        if toolbar:
            self.toolbar = NavigationToolbar2QT(self.canvas, self)
            self.toolbar_row.addWidget(self.toolbar, stretch=1)
            self.toolbar_row.addWidget(QLabel("Aspect:"))
            self.toolbar_row.addWidget(self.aspect_combo)
            self.layout_.addLayout(self.toolbar_row)
        self.layout_.addWidget(self.canvas)

    def aspect(self) -> str:
        """Current aspect mode (a key of :data:`ASPECTS`)."""
        return str(self.aspect_combo.currentData())

    def set_aspect(self, aspect: str) -> None:
        """Choose the aspect mode and redraw."""
        index = self.aspect_combo.findData(aspect)
        if index < 0:
            raise ValueError(f"Unknown aspect {aspect!r}; use one of {tuple(ASPECTS)}.")
        self.aspect_combo.setCurrentIndex(index)

    def restyle(self) -> None:
        """Follow a theme change: recolor the toolbar icons for the new palette.

        The toolbar is kept (replacing it left its mouse callbacks connected to a deleted
        widget); its icons are rebuilt, since matplotlib colors them when they are made.
        """
        self.figure.set_facecolor(mpl.rcParams["figure.facecolor"])
        toolbar = self.toolbar
        if toolbar is None:
            return
        # matplotlib keeps the actions of the toolitems in _actions and colors icons in _icon
        actions = getattr(toolbar, "_actions", {})
        for _, _, image, callback in toolbar.toolitems:
            if image is not None and callback in actions:
                actions[callback].setIcon(toolbar._icon(image + ".png"))

    def clear(self) -> Figure:
        """Remove every axes and return the empty figure."""
        self.figure.clear()
        return self.figure

    def draw(self) -> None:
        """Apply the aspect mode and redraw the canvas when Qt is idle."""
        axes = plot_axes(self.figure)
        for ax in axes:
            self._drawn_aspects.setdefault(ax, ax.get_aspect())
        if self.aspect() == "default":
            for ax in axes:
                ax.set_aspect(self._drawn_aspects[ax], adjustable="box")
        else:
            apply_aspect(self.figure, self.aspect())
        self.canvas.draw_idle()
