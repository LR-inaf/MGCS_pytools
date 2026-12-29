"""Conversion of catalog coordinates to a local tangent plane in arcseconds.

The spatial part of the pipeline (concentric regions, areas, nearest reference stars)
works in a flat frame with true angular units, whatever the input coordinates are:

- ``"sky"``: RA/Dec in degrees, projected with the gnomonic (TAN) projection around the
  center of the field, so that areas include the cos(Dec) factor;
- ``"tangent"``: coordinates already projected on a tangent plane, in any unit;
  ``scale`` gives the arcseconds per unit (1 for arcsec, 60 for arcmin, 3600 for deg);
- ``"detector"``: detector coordinates in pixels; ``scale`` is the pixel scale in
  arcsec/pixel.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

CoordinateFrame = Literal["sky", "tangent", "detector"]
COORDINATE_FRAMES: tuple[str, ...] = ("sky", "tangent", "detector")
ARCSEC_PER_RAD = 180.0 / np.pi * 3600.0


def frame_center(x: NDArray, y: NDArray, frame: str = "sky") -> tuple[float, float]:
    """Center of the bounding box of the coordinates.

    For sky coordinates the RA values are unwrapped first, so fields crossing RA = 0 deg
    get a sensible center.

    Parameters
    ----------
    x, y : NDArray
        Coordinates (RA/Dec in degrees for ``frame="sky"``).
    frame : {"sky", "tangent", "detector"}, optional
        Coordinate frame. Default is ``"sky"``.

    Returns
    -------
    tuple of float
        Center (x0, y0) in the input units.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if frame == "sky":
        x = _unwrap_ra(x)
        x0 = (x.min() + (x.max() - x.min()) / 2) % 360.0
    else:
        x0 = x.min() + (x.max() - x.min()) / 2
    return float(x0), float(y.min() + (y.max() - y.min()) / 2)


def to_tangent_arcsec(
    x: NDArray,
    y: NDArray,
    center: tuple[float, float],
    frame: str = "sky",
    scale: float = 1.0,
) -> tuple[NDArray, NDArray]:
    """Project coordinates on a tangent plane centred on ``center``, in arcseconds.

    Parameters
    ----------
    x, y : NDArray
        Input coordinates.
    center : tuple of float
        Projection center, in the input units.
    frame : {"sky", "tangent", "detector"}, optional
        Coordinate frame of the input. Default is ``"sky"``.
    scale : float, optional
        Arcseconds per input unit (ignored for ``"sky"``). Default is 1.

    Returns
    -------
    xi, eta : NDArray
        Tangent-plane coordinates [arcsec]. For ``"sky"``, ``xi`` grows with RA (east).

    Raises
    ------
    ValueError
        If ``frame`` is unknown or ``scale`` is not positive.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if frame == "sky":
        return _gnomonic(x, y, center[0], center[1])
    if frame not in COORDINATE_FRAMES:
        raise ValueError(f"Unknown coordinate frame {frame!r}; use one of {COORDINATE_FRAMES}.")
    if scale <= 0:
        raise ValueError("The coordinate scale (arcsec per unit) must be positive.")
    return (x - center[0]) * scale, (y - center[1]) * scale


def from_tangent_arcsec(
    xi: NDArray,
    eta: NDArray,
    center: tuple[float, float],
    frame: str = "sky",
    scale: float = 1.0,
) -> tuple[NDArray, NDArray]:
    """Inverse of :func:`to_tangent_arcsec`.

    Parameters
    ----------
    xi, eta : NDArray
        Tangent-plane coordinates [arcsec].
    center : tuple of float
        Projection center, in the units of the output.
    frame : {"sky", "tangent", "detector"}, optional
        Coordinate frame of the output. Default is ``"sky"``.
    scale : float, optional
        Arcseconds per output unit (ignored for ``"sky"``). Default is 1.

    Returns
    -------
    x, y : NDArray
        Coordinates in the original frame (RA in [0, 360) deg for ``"sky"``).
    """
    xi = np.asarray(xi, dtype=float)
    eta = np.asarray(eta, dtype=float)
    if frame != "sky":
        return xi / scale + center[0], eta / scale + center[1]
    u, v = xi / ARCSEC_PER_RAD, eta / ARCSEC_PER_RAD
    d0 = np.deg2rad(center[1])
    w = np.cos(d0) - v * np.sin(d0)
    ra = center[0] + np.rad2deg(np.arctan2(u, w))
    dec = np.rad2deg(np.arctan2(np.sin(d0) + v * np.cos(d0), np.hypot(u, w)))
    return ra % 360.0, dec


def _gnomonic(ra: NDArray, dec: NDArray, ra0: float, dec0: float) -> tuple[NDArray, NDArray]:
    """Gnomonic (TAN) projection of RA/Dec [deg] around (ra0, dec0), in arcsec."""
    a = np.deg2rad(ra - ra0)
    d = np.deg2rad(dec)
    d0 = np.deg2rad(dec0)
    cos_c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a)
    xi = np.cos(d) * np.sin(a) / cos_c
    eta = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a)) / cos_c
    return xi * ARCSEC_PER_RAD, eta * ARCSEC_PER_RAD


def _unwrap_ra(ra: NDArray) -> NDArray:
    """Shift RA values so that a field crossing RA = 0 deg is contiguous."""
    if ra.size and ra.max() - ra.min() > 180.0:
        return np.where(ra > 180.0, ra - 360.0, ra)
    return ra


def footprint_area(x: ArrayLike, y: ArrayLike, frame: str = "sky", scale: float = 1.0) -> float:
    """Area of the convex hull of the stars, in deg^2.

    Useful to estimate the ``parallel_fov`` of a parallel-field catalog. The convex hull
    slightly underestimates the area of a sparse field and overestimates that of a
    concave footprint (e.g. a mosaic with gaps).

    Parameters
    ----------
    x, y : NDArray
        Coordinates of the stars (RA/Dec in degrees for ``frame="sky"``).
    frame : {"sky", "tangent", "detector"}, optional
        Coordinate frame. Default is ``"sky"``.
    scale : float, optional
        Arcseconds per coordinate unit (ignored for ``"sky"``). Default is 1.

    Returns
    -------
    float
        Area [deg^2]; 0 with fewer than three distinct positions.
    """
    import shapely

    xs = np.asarray(x, dtype=float)
    ys = np.asarray(y, dtype=float)
    ok = np.isfinite(xs) & np.isfinite(ys)
    if ok.sum() < 3:
        return 0.0
    xs, ys = xs[ok], ys[ok]
    xi, eta = to_tangent_arcsec(xs, ys, frame_center(xs, ys, frame), frame, scale)
    hull = shapely.MultiPoint(np.column_stack((xi, eta))).convex_hull
    return float(hull.area) / 3600.0**2
