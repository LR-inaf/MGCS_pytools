"""Color-magnitude diagrams: observed and rotated (reddening-aligned) frames."""

from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Polygon as PolygonPatch
from numpy.typing import ArrayLike
from shapely import Polygon

from ._figure import as_array, axes_or_new, foreground


def plot_cmd(
    b: ArrayLike,
    v: ArrayLike,
    ax: Axes | None = None,
    ms: float = 1,
    lw: float = 0.3,
    color: Any = None,
    cmap: str | None = None,
    alpha: float = 0.3,
    inverty: bool = True,
    **kwargs: Any,
) -> Figure:
    """Plot a color-magnitude diagram: ``b`` against ``b - v``.

    Parameters
    ----------
    b : array-like
        Magnitudes in band 1.
    v : array-like
        Magnitudes in band 2.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, a new figure is created.
    ms : float, optional
        Marker size. Default is 1.
    lw : float, optional
        Marker edge line width. Default is 0.3.
    color : str or array-like, optional
        Marker color, or values mapped through ``cmap``. Default is None (the text
        color of the matplotlib style, black by default).
    cmap : str or None, optional
        Colormap for ``color`` values. Default is None.
    alpha : float, optional
        Transparency. Default is 0.3.
    inverty : bool, optional
        Invert the magnitude axis (brighter stars up). Default is True.
    **kwargs
        Keyword arguments passed to :meth:`matplotlib.axes.Axes.set` (labels, limits...).

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the CMD.
    """
    fig, ax = axes_or_new(ax)
    b_arr, v_arr = as_array(b), as_array(v)
    c = foreground() if color is None else color
    ax.scatter(b_arr - v_arr, b_arr, s=ms, lw=lw, c=c, cmap=cmap, alpha=alpha)
    if inverty and not ax.yaxis_inverted():
        ax.invert_yaxis()
    ax.set(**kwargs)
    return fig


def plot_rotated_cmd(
    abscissa: ArrayLike,
    ordinate: ArrayLike,
    roi: Polygon | ArrayLike | None = None,
    fiducial: Any = None,
    reference: ArrayLike | None = None,
    ax: Axes | None = None,
    ms: float = 1,
) -> Figure:
    """Plot the CMD in the rotated frame where the reddening vector is horizontal.

    This is the plane where the region of interest (ROI) of the reference main-sequence
    stars is drawn (see :func:`mgcs_pytools.statistical_membership.rotate_cmd`).

    Parameters
    ----------
    abscissa, ordinate : array-like
        Rotated coordinates of the stars.
    roi : shapely.Polygon or array-like of vertices, optional
        Region of interest to overplot. Default is None.
    fiducial : callable, optional
        Fiducial line (e.g. a :class:`~mgcs_pytools.statistical_membership.FiducialLine`)
        giving the abscissa as a function of the ordinate. Drawn across the ROI ordinate
        range (or the data range without ROI). Default is None.
    reference : array-like of bool, optional
        Mask of the reference stars, highlighted in orange. Default is None.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, a new figure is created.
    ms : float, optional
        Marker size. Default is 1.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the rotated CMD.
    """
    fig, ax = axes_or_new(ax)
    x, y = as_array(abscissa), as_array(ordinate)
    ax.scatter(x, y, s=ms, lw=0, c=foreground(), alpha=0.3, label="stars")
    if reference is not None:
        ref = np.asarray(reference, dtype=bool)
        ax.scatter(x[ref], y[ref], s=ms, lw=0, c="tab:orange", label="reference stars")

    y_range = (np.nanmin(y), np.nanmax(y))
    if roi is not None:
        vertices = np.asarray(roi.exterior.coords if isinstance(roi, Polygon) else roi)
        ax.add_patch(PolygonPatch(vertices, closed=True, fc="tab:blue", ec="tab:blue", alpha=0.2))
        y_range = (vertices[:, 1].min(), vertices[:, 1].max())
    if fiducial is not None:
        y_line = np.linspace(*y_range, 200)
        ax.plot(fiducial(y_line), y_line, color="red", lw=1.5, label="fiducial line")

    ax.set(xlabel="abscissa (along the reddening vector)", ylabel="ordinate")
    if not ax.yaxis_inverted():
        ax.invert_yaxis()
    ax.legend(loc="best", markerscale=5)
    return fig
