"""Target and field stars selected by position in a single catalog.

When no parallel field was observed, the outskirts of the target catalog can play its
role: :func:`split_catalog` separates the target and the field stars with the
:class:`~mgcs_pytools.statistical_membership.FieldSelection` of a configuration and
measures the sky area of the field, which the pipeline needs to rescale the star counts.

Example
-------
>>> split = split_catalog(catalog, config)  # doctest: +SKIP
>>> result = compute_statistical_membership(  # doctest: +SKIP
...     split.target, split.field, **split.config.pipeline_kwargs()
... )
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import shapely
from numpy.typing import NDArray
from pandas import DataFrame
from scipy.spatial import cKDTree
from shapely.geometry.base import BaseGeometry

from .config import FieldSelection, PhotometricConfig, ValidationIssue
from .coordinates import frame_center, to_tangent_arcsec

VOID_STARS = 20.0
"""A disc without stars is a gap of the footprint if this many were expected in it."""


@dataclass
class CatalogSplit:
    """Target and field stars of a single catalog.

    Attributes
    ----------
    target, field : DataFrame
        Rows of the two selections. Stars in neither (e.g. between the target radius and
        the inner field radius) are left out of both.
    field_area : float
        Sky area of the field region covered by the catalog [deg^2].
    target_region, field_region : shapely geometry
        The two regions, clipped to the catalog footprint, on the tangent plane centred
        on ``config.center`` [arcsec].
    config : PhotometricConfig
        Copy of the input configuration with the field area and the center filled in,
        ready for :meth:`PhotometricConfig.pipeline_kwargs`.
    issues : list of ValidationIssue
        Warnings about the selection.
    """

    target: DataFrame
    field: DataFrame
    field_area: float
    target_region: BaseGeometry
    field_region: BaseGeometry
    config: PhotometricConfig
    issues: list[ValidationIssue]


def split_catalog(df: DataFrame, config: PhotometricConfig) -> CatalogSplit:
    """Separate the target and the field stars of a catalog by position.

    The field area is that of the field region inside the footprint of the catalog. The
    footprint is the convex hull of the stars without the gaps, i.e. the discs with no
    stars where the field density predicts at least ``VOID_STARS``. Gaps narrower than
    such a disc are not detected.

    Parameters
    ----------
    df : DataFrame
        Catalog with target and field stars.
    config : PhotometricConfig
        Configuration with a ``"radius"`` or ``"polygon"`` field selection.

    Returns
    -------
    CatalogSplit
        The two catalogs, the field area and the configuration to run the pipeline.

    Raises
    ------
    ValueError
        If the selection is not valid or one of the two regions has too few stars.
    """
    selection = config.field_selection
    if not selection.is_spatial:
        raise ValueError("The field stars come from a parallel catalog: nothing to split.")
    errors = [i for i in selection.validate() if i.severity == "error"]
    if errors:
        raise ValueError("; ".join(f"{i.field}: {i.message}" for i in errors))

    x = df[config.columns.ra].to_numpy(dtype=float)
    y = df[config.columns.dec].to_numpy(dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        raise ValueError("The catalog has no stars with a position.")
    center = config.center or frame_center(x[ok], y[ok], config.coordinate_frame)
    points = _project(np.column_stack((x, y)), center, config)
    target_shape, field_shape = _shapes(selection, points[ok], center, config)

    in_target = ok & shapely.intersects_xy(target_shape, *points.T)
    in_field = ok & ~in_target & shapely.intersects_xy(field_shape, *points.T)
    for name, mask in (("target", in_target), ("field", in_field)):
        if mask.sum() < 3:
            raise ValueError(f"The {name} region contains {mask.sum()} stars: at least 3 needed.")

    hull = shapely.MultiPoint(points[ok]).convex_hull
    footprint = _without_gaps(hull, points[ok], field_shape, int(in_field.sum()))
    field_region = field_shape.intersection(footprint)
    area = float(field_region.area) / 3600.0**2
    if area <= 0:
        raise ValueError("The field region has no area: its stars are aligned.")
    return CatalogSplit(
        target=df[in_target].copy(),
        field=df[in_field].copy(),
        field_area=area,
        target_region=target_shape.intersection(footprint),
        field_region=field_region,
        config=replace(config, parallel_fov=area, center=center),
        issues=_warnings(config, int(in_field.sum()), target_shape, field_region),
    )


def _project(
    vertices: NDArray | list[tuple[float, float]],
    center: tuple[float, float],
    config: PhotometricConfig,
) -> NDArray:
    """Catalog coordinates, shape (n, 2), on the tangent plane [arcsec]."""
    xy = np.asarray(vertices, dtype=float)
    frame, scale = config.coordinate_frame, config.coordinate_scale
    return np.column_stack(to_tangent_arcsec(xy[:, 0], xy[:, 1], center, frame, scale))


def _shapes(
    selection: FieldSelection,
    points: NDArray,
    center: tuple[float, float],
    config: PhotometricConfig,
) -> tuple[BaseGeometry, BaseGeometry]:
    """Target and field regions on the tangent plane, not clipped to the footprint."""
    if selection.mode == "polygon":
        assert selection.target_polygon is not None and selection.field_polygon is not None
        target = shapely.Polygon(_project(selection.target_polygon, center, config))
        field = shapely.Polygon(_project(selection.field_polygon, center, config))
        return target, field.difference(target)
    assert selection.target_radius is not None and selection.field_inner is not None
    outer = selection.field_outer
    if outer is None:  # beyond the farthest star
        outer = max(float(np.hypot(*points.T).max()), selection.field_inner) * 1.01
    return (
        _disc(selection.target_radius),
        _disc(outer).difference(_disc(selection.field_inner)),
    )


def _disc(radius: float) -> BaseGeometry:
    return shapely.Point(0.0, 0.0).buffer(radius, quad_segs=90)


def _without_gaps(
    hull: BaseGeometry, points: NDArray, field_shape: BaseGeometry, n_field: int
) -> BaseGeometry:
    """Remove from ``hull`` the discs too large to be empty by chance.

    The density comes from the field region, where the catalog is sparsest. A large gap
    makes it too low at first, so it is measured again without the gaps found.
    """
    footprint = hull
    tree = cKDTree(points)
    for _ in range(2):
        density = n_field / field_shape.intersection(footprint).area
        radius = float(np.sqrt(VOID_STARS / (np.pi * density)))
        centers = _lattice(hull, radius / 4)
        distance, _ = tree.query(centers)
        empty = distance > radius
        if not empty.any():
            return hull
        discs = shapely.buffer(shapely.points(centers[empty]), distance[empty])
        footprint = hull.difference(shapely.union_all(discs))
    return footprint


def _lattice(region: BaseGeometry, step: float) -> NDArray:
    """Points of a square lattice inside ``region``, shape (n, 2)."""
    xmin, ymin, xmax, ymax = region.bounds
    x, y = np.meshgrid(np.arange(xmin, xmax + step, step), np.arange(ymin, ymax + step, step))
    inside = shapely.intersects_xy(region, x.ravel(), y.ravel())
    return np.column_stack((x.ravel()[inside], y.ravel()[inside]))


def _warnings(
    config: PhotometricConfig, n_field: int, target: BaseGeometry, field_region: BaseGeometry
) -> list[ValidationIssue]:
    """Selections that run but may give a biased membership."""
    selection = config.field_selection
    issues = []
    if n_field < config.minstars:
        message = (
            f"Only {n_field} field stars, fewer than the {config.minstars} expected in each "
            "spatial region: the subtraction is noisy. Enlarge the field region or lower "
            "the number of field stars per region."
        )
        issues.append(ValidationIssue("minstars", message, "warning"))
    tidal = selection.tidal_radius
    if tidal is not None and field_region.distance(shapely.Point(0.0, 0.0)) < tidal:
        message = (
            "The field region starts inside the tidal radius: the cluster stars in it are "
            "subtracted as field stars and the membership is underestimated."
        )
        issues.append(ValidationIssue("field_selection.tidal_radius", message, "warning"))
    if target.area < 0.98 * target.convex_hull.area:
        message = (
            "The target polygon is concave, but the pipeline uses the convex hull of the "
            "target stars as the target area: too many field stars are subtracted."
        )
        issues.append(ValidationIssue("field_selection.target_polygon", message, "warning"))
    return issues
