"""Matplotlib figure embedded in a Qt widget, with the navigation toolbar."""

from __future__ import annotations

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtWidgets import QVBoxLayout, QWidget


class MplCanvas(QWidget):
    """A :class:`matplotlib.figure.Figure` shown in the GUI.

    The figure is not managed by pyplot: pass :attr:`figure` (or its axes) to the
    functions of :mod:`mgcs_pytools.plotting` and call :meth:`draw`.

    Parameters
    ----------
    toolbar : bool, optional
        Show the zoom/pan/save toolbar. Default is True.
    parent : QWidget or None, optional
        Parent widget.
    """

    def __init__(self, toolbar: bool = True, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.figure = Figure(layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        if toolbar:
            self.toolbar = NavigationToolbar2QT(self.canvas, self)
            layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

    def clear(self) -> Figure:
        """Remove every axes and return the empty figure."""
        self.figure.clear()
        return self.figure

    def draw(self) -> None:
        """Redraw the canvas when Qt is idle."""
        self.canvas.draw_idle()
