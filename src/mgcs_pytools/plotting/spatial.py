"""Spatial maps: differential reddening and per-star quantities on the sky or detector."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from numpy.typing import ArrayLike, NDArray

from ..statistical_membership.coordinates import frame_center
from ._figure import as_array, axes_or_new, foreground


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


def plot_spatial_regions(
    xi: ArrayLike,
    eta: ArrayLike,
    regions: Sequence[Any],
    highlight: int | None = None,
    frame: str = "sky",
    ax: Axes | None = None,
    field: tuple[ArrayLike, ArrayLike] | None = None,
) -> Figure:
    """Concentric spatial regions of the decontamination, over the target stars.

    Parameters
    ----------
    xi, eta : array-like
        Tangent-plane coordinates of the target stars [arcsec] (see
        :func:`mgcs_pytools.statistical_membership.membership.project_catalog`).
    regions : sequence of shapely.Polygon
        The regions on the same plane, as returned by
        :func:`~mgcs_pytools.statistical_membership.spatial_groupby` (``subfovs``).
    highlight : int or None, optional
        Index of a region to fill. Default is None.
    frame : {"sky", "tangent", "detector"}, optional
        Frame of the input coordinates: for sky coordinates East is to the left. Default
        is ``"sky"``.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, a new figure is created.
    field : tuple of array-like or None, optional
        Tangent-plane coordinates [arcsec] of the field stars, when they come from the same
        catalog as the target. Default is None.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the map.
    """
    fig, ax = axes_or_new(ax, figsize=(7, 7))
    ax.scatter(as_array(xi), as_array(eta), s=1, lw=0, color=foreground(), alpha=0.25)
    if field is not None:
        ax.scatter(
            as_array(field[0]), as_array(field[1]), s=1, lw=0, color="tab:blue", alpha=0.5,
            label="field stars",
        )  # fmt: skip
        ax.legend(loc="upper right", markerscale=5, fontsize=8)
    for i, region in enumerate(regions):
        selected = i == highlight
        for part in getattr(region, "geoms", [region]):
            rings = [part.exterior, *part.interiors]
            if selected:
                ax.add_patch(PathPatch(_polygon_path(part), fc="tab:orange", ec="none", alpha=0.35))
            for ring in rings:
                x, y = np.asarray(ring.coords).T
                ax.plot(x, y, color="tab:orange" if selected else "0.5", lw=2 if selected else 1)
        point = region.representative_point()
        ax.text(
            point.x, point.y, str(i + 1), ha="center", va="center", fontsize=9,
            fontweight="bold" if selected else "normal", color=foreground(),
        )  # fmt: skip
    labels = {"xlabel": r"$\xi$ [arcsec]", "ylabel": r"$\eta$ [arcsec]"}
    if frame == "sky":
        labels = {
            "xlabel": r"$\Delta\alpha\,\cos\delta$ [arcsec]",
            "ylabel": r"$\Delta\delta$ [arcsec]",
        }
    ax.set(aspect="equal", title="Spatial regions", **labels)
    if frame == "sky" and not ax.xaxis_inverted():
        ax.invert_xaxis()
    return fig


def _polygon_path(polygon: Any) -> Path:
    """Matplotlib path of a shapely polygon, holes included."""
    rings = [np.asarray(polygon.exterior.coords)] + [
        np.asarray(r.coords) for r in polygon.interiors
    ]
    vertices = np.concatenate(rings)
    codes = np.concatenate(
        [[Path.MOVETO] + [Path.LINETO] * (len(r) - 2) + [Path.CLOSEPOLY] for r in rings]
    )
    return Path(vertices, codes)
