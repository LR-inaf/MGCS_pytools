"""Spatial maps: differential reddening and per-star quantities on the sky or detector."""

from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import ArrayLike, NDArray

from ..statistical_membership.coordinates import frame_center
from ._figure import as_array, axes_or_new


def sky_offsets(
    x: ArrayLike,
    y: ArrayLike,
    frame: str = "sky",
    center: tuple[float, float] | None = None,
) -> tuple[NDArray, NDArray, dict[str, Any], bool]:
    """Offsets from ``center`` for spatial maps.

    Parameters
    ----------
    x, y : array-like
        Coordinates (RA/Dec in degrees for ``frame="sky"``).
    frame : {"sky", "tangent", "detector"}, optional
        Coordinate frame. Default is ``"sky"``.
    center : tuple of float, optional
        Reference position. Default is the center of the footprint.

    Returns
    -------
    dx, dy : NDArray
        Offsets: ``(dRA cos(Dec), dDec)`` in arcsec for sky coordinates, otherwise in the
        input units.
    labels : dict
        ``xlabel`` and ``ylabel`` for :meth:`matplotlib.axes.Axes.set`.
    invert_x : bool
        True for sky coordinates (East to the left).
    """
    xa, ya = as_array(x), as_array(y)
    x0, y0 = center if center is not None else frame_center(xa, ya, frame)
    if frame == "sky":
        dra = (xa - x0 + 180.0) % 360.0 - 180.0
        dx = dra * np.cos(np.deg2rad(y0)) * 3600.0
        labels = {
            "xlabel": r"$\Delta\alpha\,\cos\delta$ [arcsec]",
            "ylabel": r"$\Delta\delta$ [arcsec]",
        }
        return dx, (ya - y0) * 3600.0, labels, True
    unit = "pixel" if frame == "detector" else "units"
    return (
        xa - x0,
        ya - y0,
        {"xlabel": f"$\\Delta$X [{unit}]", "ylabel": f"$\\Delta$Y [{unit}]"},
        False,
    )


def plot_reddening_map(
    ra: ArrayLike,
    dec: ArrayLike,
    ra0: float | None = None,
    dec0: float | None = None,
    delta_E_B_V: ArrayLike | None = None,
    ax: Axes | None = None,
    frame: str = "sky",
    gridsize: int = 60,
    cmap: str = "RdBu_r",
    symmetric: bool = True,
    vlim: tuple[float, float] | None = None,
    colorbar_label: str = r"$\Delta$E(B-V) [mag]",
) -> Figure:
    """Map of the differential reddening (median per hexagonal cell).

    Parameters
    ----------
    ra, dec : array-like
        Coordinates of the stars (RA/Dec in degrees for ``frame="sky"``).
    ra0, dec0 : float, optional
        Reference position of the offsets. Default is the center of the footprint.
    delta_E_B_V : array-like
        Value of each star (differential reddening, or e.g. its uncertainty).
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, a new figure is created.
    frame : {"sky", "tangent", "detector"}, optional
        Coordinate frame. Sky maps show arcsec offsets with East to the left.
        Default is ``"sky"``.
    gridsize : int, optional
        Number of hexagons along x. Default is 60.
    cmap : str, optional
        Colormap. Default is ``"RdBu_r"``.
    symmetric : bool, optional
        Color scale symmetric around zero (``[-max|v|, max|v|]``). Default is True.
    vlim : tuple of float, optional
        Explicit color limits (override ``symmetric``). Default is None.
    colorbar_label : str, optional
        Label of the color bar.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the map.

    Raises
    ------
    ValueError
        If ``delta_E_B_V`` is not given.
    """
    if delta_E_B_V is None:
        raise ValueError("delta_E_B_V (the values to map) is required.")
    fig, ax = axes_or_new(ax, figsize=(8, 7))
    center = (ra0, dec0) if ra0 is not None and dec0 is not None else None
    x, y, labels, invert_x = sky_offsets(ra, dec, frame, center)
    values = as_array(delta_E_B_V)
    vmin, vmax = _color_limits(values, symmetric, vlim)
    hexes = ax.hexbin(
        x, y, C=values, cmap=cmap, vmin=vmin, vmax=vmax, gridsize=gridsize,
        reduce_C_function=np.median,
    )  # fmt: skip
    fig.colorbar(hexes, ax=ax, label=colorbar_label)
    ax.set(aspect="equal", **labels)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    if invert_x and not ax.xaxis_inverted():
        ax.invert_xaxis()
    return fig


def _color_limits(
    values: NDArray, symmetric: bool, vlim: tuple[float, float] | None
) -> tuple[float | None, float | None]:
    """Color limits of a map."""
    if vlim is not None:
        return vlim
    if not symmetric:
        return None, None
    vmax = float(np.nanmax(np.abs(values))) if values.size else 0.0
    vmax = vmax if vmax > 0 else 1e-6
    return -vmax, vmax
