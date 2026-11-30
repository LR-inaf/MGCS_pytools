"""Figure and axes helpers shared by the plotting modules.

Every plotting function accepts an optional ``fig`` (multi-panel figures) or ``ax``
(single-panel figures). When none is given, a new figure is created with pyplot, so that
it is shown by ``plt.show()`` and in notebooks; a GUI passes its own figure instead. No
function uses the pyplot "current figure/axes" state.
"""

from __future__ import annotations

from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure
from numpy.typing import ArrayLike, NDArray

DEFAULT_BAND1_LABEL = r"$m_{\mathrm{B}}$"
DEFAULT_BAND2_LABEL = r"$m_{\mathrm{V}}$"


def new_figure(
    fig: Figure | None = None,
    figsize: tuple[float, float] | None = None,
    layout: str | None = "constrained",
) -> Figure:
    """Return ``fig`` when given, otherwise a new pyplot figure.

    Parameters
    ----------
    fig : matplotlib.figure.Figure or None, optional
        Figure to draw on (it should have no axes yet). Default is None.
    figsize : tuple of float or None, optional
        Size of a new figure [inches]. Default is None (matplotlib default).
    layout : str or None, optional
        Layout engine of a new figure. Default is ``"constrained"``.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    if fig is not None:
        return fig
    return plt.figure(figsize=figsize, layout=layout)


def root_figure(ax: Axes) -> Figure:
    """Top-level figure containing ``ax`` (also when ``ax`` lives in a subfigure)."""
    fig = ax.figure
    while isinstance(fig, SubFigure):
        fig = fig.figure
    if not isinstance(fig, Figure):  # pragma: no cover - axes always belong to a figure
        raise TypeError("The axes are not attached to a figure.")
    return fig


def axes_or_new(
    ax: Axes | None = None, figsize: tuple[float, float] | None = None
) -> tuple[Figure, Axes]:
    """Return ``(figure, ax)``, creating a single-panel figure when ``ax`` is None."""
    if ax is not None:
        return root_figure(ax), ax
    fig = new_figure(figsize=figsize)
    return fig, fig.add_subplot()


def foreground() -> Any:
    """Color of the stars and lines drawn without a colormap: the text color of the
    current matplotlib style (black by default, light with a dark style)."""
    return mpl.rcParams["text.color"]


def cmd_labels(band1_label: str, band2_label: str) -> dict[str, Any]:
    """Axis labels of a CMD (band 1 against band 1 - band 2)."""
    return {"xlabel": f"{band1_label} - {band2_label}", "ylabel": band1_label}


def as_array(values: ArrayLike) -> NDArray:
    """Convert pandas objects and sequences to a float NumPy array."""
    return np.asarray(values, dtype=float)
