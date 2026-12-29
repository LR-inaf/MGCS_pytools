"""Statistical membership of cluster stars via CMD decontamination.

Cluster stars are grouped in concentric spatial regions, corrected for differential
reddening and compared with a field CMD on a Voronoi grid to estimate the membership
probability of each star.
"""

import logging
import warnings
from dataclasses import dataclass
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from pandas import DataFrame
from scipy.spatial import ConvexHull
from shapely import Point, Polygon

from .coordinates import frame_center, to_tangent_arcsec
from .cvt_grid import cvtGrid
from .dr_correction import R_V, DifferentialReddeningResult, differential_reddening
from .region_tools import get_pts_in_regions, get_regions_count

logger = logging.getLogger(__name__)

# temporary columns with the tangent-plane coordinates of the target stars [arcsec]
_XI_COL = "_xi_arcsec"
_ETA_COL = "_eta_arcsec"


class PipelineCancelled(RuntimeError):
    """Raised when ``should_stop`` asks :func:`compute_statistical_membership` to stop."""


@dataclass(frozen=True)
class GroupGrid:
    """Voronoi grid of the CMD of one spatial group, as used by the decontamination.

    Attributes
    ----------
    regions : NDArray
        Cells of the grid (shapely polygons; merged cells may be multipolygons).
    points_in_regions : list of tuple
        ``(cell, star positions)`` pairs: the target stars of the group in each cell.
    field_counts : dict of int to float
        Expected number of field stars in each cell (parallel-field count rescaled to
        the area of the group).
    cmd_points : NDArray
        (color, magnitude) of the target stars used to build the grid: the corrected
        magnitudes, perturbed with their errors when several grids are averaged.
    """

    regions: NDArray
    points_in_regions: list[tuple[int, list[int]]]
    field_counts: dict[int, float]
    cmd_points: NDArray


@dataclass(frozen=True)
class ProgressReport:
    """Progress information sent by :func:`compute_statistical_membership`.

    Attributes
    ----------
    stage : {"reddening", "group", "iteration"}
        ``"reddening"`` after the differential reddening correction of an iteration,
        ``"group"`` after the decontamination of a spatial group, ``"iteration"`` at the
        end of an iteration.
    iteration : int
        Current iteration (1-based).
    max_iter : int
        Maximum number of iterations.
    n_groups : int
        Number of spatial groups (concentric regions).
    group : int or None
        Current group (1-based) for the ``"group"`` stage, None otherwise.
    message : str
        Human readable description of the step.
    delta_ebv : NDArray or None
        Differential reddening correction applied in the current iteration
        (``"reddening"``).
    delta_ebv_estimated : NDArray or None
        Differential reddening estimated for every star in the current iteration, before
        the correction threshold (``"reddening"``).
    membership : NDArray or None
        Membership of all target stars at the end of the iteration (``"iteration"``).
    regions : NDArray or None
        Voronoi cells used for the current group (``"group"``).
    converged : bool
        True if the convergence criterion has been met (``"iteration"``).
    grid : GroupGrid or None
        Grid of the current group (``"group"``; the last one when several are averaged).
    group_index : NDArray or None
        DataFrame index of the target stars of the current group (``"group"``).
    spatial_regions : list of shapely.Polygon or None
        The concentric regions on the tangent plane, in arcsec (``"reddening"``).
    reddening : DifferentialReddeningResult or None
        Details of the reddening correction: rotated CMD, reference stars, fiducial line
        (``"reddening"``).
    residual : float or None
        Typical residual color correction of the iteration [mag], compared with
        ``color_error`` by the convergence criterion (``"iteration"``).
    color_error : float or None
        Median color error of the target stars [mag] (``"iteration"``).
    """

    stage: str
    iteration: int
    max_iter: int
    n_groups: int
    group: int | None = None
    message: str = ""
    delta_ebv: NDArray | None = None
    delta_ebv_estimated: NDArray | None = None
    membership: NDArray | None = None
    regions: NDArray | None = None
    converged: bool = False
    grid: GroupGrid | None = None
    group_index: NDArray | None = None
    spatial_regions: list[Polygon] | None = None
    reddening: DifferentialReddeningResult | None = None
    residual: float | None = None
    color_error: float | None = None


ProgressCallback = Callable[[ProgressReport], None]
StopCallback = Callable[[], bool]


def _check_stop(should_stop: StopCallback | None) -> None:
    """Raise :class:`PipelineCancelled` if the caller asked to stop."""
    if should_stop is not None and should_stop():
        raise PipelineCancelled("Statistical membership computation cancelled.")


def _notify(callback: ProgressCallback | None, report: ProgressReport) -> None:
    """Send a progress report to the callback, if any."""
    if callback is not None:
        callback(report)


def project_catalog(
    df: DataFrame,
    xcol: str,
    ycol: str,
    frame: str = "sky",
    scale: float = 1.0,
    center: tuple[float, float] | None = None,
) -> tuple[NDArray, NDArray]:
    """Tangent-plane coordinates [arcsec] of a catalog, centred on ``center``.

    Parameters
    ----------
    df : DataFrame
        Catalog.
    xcol, ycol : str
        Coordinate columns (RA/Dec in degrees for ``frame="sky"``).
    frame : {"sky", "tangent", "detector"}, optional
        Coordinate frame (see :mod:`mgcs_pytools.statistical_membership.coordinates`).
    scale : float, optional
        Arcseconds per coordinate unit (ignored for ``"sky"``). Default is 1.
    center : tuple of float or None, optional
        Projection center in the input units. Default is None (center of the bounding
        box of the catalog).

    Returns
    -------
    xi, eta : NDArray
        Projected coordinates [arcsec].
    """
    x = df[xcol].to_numpy(dtype=float)
    y = df[ycol].to_numpy(dtype=float)
    if center is None:
        center = frame_center(x, y, frame)
    return to_tangent_arcsec(x, y, center, frame, scale)


def _radial_boundaries(fov: Polygon, max_r: float, region_area: float) -> list[float]:
    """Radii of concentric regions of ``fov`` (centred on the origin) of equal area."""
    from scipy.optimize import root_scalar

    center_pt = Point(0.0, 0.0)

    def fov_area_within(r: float) -> float:
        return center_pt.buffer(r).intersection(fov).area

    r_boundaries = [0.0]
    current_r_in = 0.0
    current_area_in = 0.0
    while True:
        if fov.area - current_area_in < region_area:
            r_boundaries.append(max_r)
            break

        def area_diff(r: float) -> float:
            return fov_area_within(r) - current_area_in - region_area

        try:
            res = root_scalar(area_diff, bracket=[current_r_in, max_r], method="brentq")
        except ValueError:
            r_boundaries.append(max_r)
            break
        r_boundaries.append(res.root)
        current_r_in = res.root
        current_area_in = fov_area_within(res.root)
    return r_boundaries


def _region_polygons(fov: Polygon, r_boundaries: list[float]) -> list[Polygon]:
    """Disc and annuli (clipped to ``fov``) delimited by ``r_boundaries``."""
    center_pt = Point(0.0, 0.0)
    subfovs = []
    for i in range(1, len(r_boundaries)):
        r_in, r_out = r_boundaries[i - 1], r_boundaries[i]
        if r_in == 0.0:
            subf = center_pt.buffer(r_out).intersection(fov)
        elif i == len(r_boundaries) - 1:
            subf = fov.difference(center_pt.buffer(r_in))
        else:
            subf = center_pt.buffer(r_out).difference(center_pt.buffer(r_in)).intersection(fov)
        subfovs.append(subf)
    return subfovs


def _field_density(xi: NDArray, eta: NDArray, parallel_fov: float | None) -> float:
    """Field star density [stars / arcsec^2] of the projected parallel field catalog."""
    if parallel_fov is not None:
        area = parallel_fov * 3600.0**2
    else:
        points = np.column_stack((xi, eta))
        area = float(ConvexHull(points).volume)  # in 2D, `volume` is the area
    return len(xi) / area


def spatial_groupby(
    df_cluster: DataFrame,
    df_field: DataFrame,
    racol: str,
    deccol: str,
    minstars: int = 200,
    coordinate_frame: str = "sky",
    coordinate_scale: float = 1.0,
    parallel_fov: float | None = None,
    center: tuple[float, float] | None = None,
    field_racol: str | None = None,
    field_deccol: str | None = None,
    field_coordinate_frame: str | None = None,
    field_coordinate_scale: float = 1.0,
) -> tuple[list[DataFrame], list[Polygon], Polygon]:
    """Group stars in the cluster dataframe by their spatial location.

    Both catalogs are projected on a tangent plane in arcseconds (see
    :func:`project_catalog`), so areas are true sky areas whatever the input frame. The
    convex hull of the cluster star positions is used as the FoV and is split in
    concentric regions (a central disc followed by annuli) around ``center`` (by default
    the center of the cluster bounding box). Each region has the area expected to contain about ``minstars``
    field stars, given the field star density (number of field stars divided by the
    parallel field area); the last region absorbs the remainder.

    Parameters
    ----------
    df_cluster : DataFrame
        DataFrame containing the cluster stars.
    df_field : DataFrame
        DataFrame containing the field stars.
    racol : str
        Name of the column with the first coordinate (RA for sky coordinates).
    deccol : str
        Name of the column with the second coordinate (Dec for sky coordinates).
    minstars : int, optional
        Target number of field stars in each region (sets the area of the regions).
        Default is 200.
    coordinate_frame : {"sky", "tangent", "detector"}, optional
        Frame of the coordinates: RA/Dec in degrees, tangent-plane coordinates or
        detector pixels. Default is ``"sky"``.
    coordinate_scale : float, optional
        Arcseconds per coordinate unit for the ``"tangent"`` and ``"detector"`` frames
        (e.g. the pixel scale). Default is 1.
    parallel_fov : float or None, optional
        Sky area of the parallel field [deg^2], used to compute the field star density.
        If None, the area of the convex hull of the field stars is used. Default is None.
    center : tuple of float or None, optional
        Center of the concentric regions, in the units of ``racol``/``deccol`` (e.g. the
        cluster center from the literature). Default is None (center of the bounding box
        of the cluster catalog).
    field_racol, field_deccol : str or None, optional
        Position columns of ``df_field``. Default is None (the same names as in
        ``df_cluster``).
    field_coordinate_frame : {"sky", "tangent", "detector"} or None, optional
        Frame of the positions of ``df_field``. Default is None (frame and scale of
        ``df_cluster``).
    field_coordinate_scale : float, optional
        Arcseconds per coordinate unit of ``df_field``, used with ``field_coordinate_frame``.
        Default is 1.

    Returns
    -------
    groups : list of DataFrame
        List of DataFrames, each containing the cluster stars in a region.
    subfovs : list of Polygon
        Regions in the cluster tangent plane [arcsec], centred on the cluster.
    fov : Polygon
        Convex hull of the cluster star positions in the same frame.
    """
    if field_coordinate_frame is None:
        field_coordinate_frame, field_coordinate_scale = coordinate_frame, coordinate_scale
    xi_f, eta_f = project_catalog(
        df_field,
        field_racol or racol,
        field_deccol or deccol,
        field_coordinate_frame,
        field_coordinate_scale,
    )
    star_density = _field_density(xi_f, eta_f, parallel_fov)
    min_area = minstars / star_density
    logger.info(f"Star density: {star_density:.4f} stars / arcsec^2")
    logger.info(f"Min area for at least {minstars} stars: {min_area:.2f} arcsec^2")

    xi, eta = project_catalog(df_cluster, racol, deccol, coordinate_frame, coordinate_scale, center)
    points = np.column_stack((xi, eta))
    hull = ConvexHull(points)
    fov = Polygon(points[hull.vertices])
    radii = np.hypot(xi, eta)
    max_r = float(radii.max()) + 1e-3

    r_boundaries = _radial_boundaries(fov, max_r, min_area)
    subfovs = _region_polygons(fov, r_boundaries)

    groups = []
    for i in range(1, len(r_boundaries)):
        r_in, r_out = r_boundaries[i - 1], r_boundaries[i]
        upper = radii <= r_out if i == len(r_boundaries) - 1 else radii < r_out
        groups.append(df_cluster[(radii >= r_in) & upper].copy())

    return groups, subfovs, fov


def _montecarlo_retention(
    target_counts: NDArray,
    field_counts: NDArray,
    n_iter: int,
    rng: np.random.Generator,
    max_chunk_elements: int = 5_000_000,
) -> NDArray:
    """Fraction of Monte Carlo realizations in which each target star survives subtraction.

    In every realization, each cell ``j`` loses ``n'_j`` randomly chosen target stars, where
    ``n'_j`` is the integer part of the rescaled field count plus a Bernoulli draw on its
    fractional part (all stars are removed if ``n'_j`` exceeds the cell population).

    The realizations are vectorized: each star gets a uniform random key, the keys are
    sorted within each cell and the ``n'_j`` stars with the smallest keys are removed, which
    is equivalent to drawing a random subset of size ``n'_j`` without replacement.

    Parameters
    ----------
    target_counts : NDArray
        Number of target stars in each cell; the stars are assumed to be stored
        contiguously cell after cell.
    field_counts : NDArray
        Rescaled (non integer) number of field stars in each cell.
    n_iter : int
        Number of Monte Carlo realizations.
    rng : numpy.random.Generator
        Random generator.
    max_chunk_elements : int, optional
        Maximum size of the (realizations x stars) arrays processed at once.

    Returns
    -------
    NDArray
        Survival fraction of each star, in the cell-by-cell storage order.
    """
    n_cells = len(target_counts)
    n_stars = int(target_counts.sum())
    cell_of_star = np.repeat(np.arange(n_cells), target_counts)
    first_of_cell = np.concatenate(([0], np.cumsum(target_counts)[:-1]))
    position_in_cell = np.arange(n_stars) - first_of_cell[cell_of_star]

    frac = field_counts % 1
    whole = field_counts.astype(int)

    retained = np.zeros(n_stars, dtype=np.int64)
    chunk = max(1, max_chunk_elements // max(n_stars, 1))
    for start in range(0, n_iter, chunk):
        k = min(chunk, n_iter - start)
        n_removed = np.minimum(whole + (rng.random((k, n_cells)) < frac), target_counts)
        # random order of the stars inside each cell (cells stay contiguous)
        order = np.argsort(rng.random((k, n_stars)) + cell_of_star, axis=1)
        removed_slots = position_in_cell < n_removed[:, cell_of_star]
        removed = np.zeros((k, n_stars), dtype=bool)
        np.put_along_axis(removed, order, removed_slots, axis=1)
        retained += k - removed.sum(axis=0)

    return retained / n_iter


def get_membership(
    cell_counts: list[tuple[int, int]],
    cell_points: list[tuple[int, list[int]]],
    common_regions: list[int],
    iter: int = 1000,
    fov_ratio: float = 1.0,
    method: str = "analytical",
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Get the membership of each star.

    Parameters
    ----------
    cell_counts : list of tuple of (int, int)
        List of tuples containing the region id and the number of field stars
        in that region.
    cell_points : list of tuple of (int, list of int)
        List of tuples containing the region id and the positional indices of the
        cluster stars in that region.
    common_regions : list of int
        List of region ids to evaluate (if a region is missing from ``cell_counts``,
        its field star count defaults to 0).
    iter : int, optional
        Number of iterations to perform if using montecarlo. Default is 1000.
    fov_ratio : float, optional
        Ratio between the sub-FoV area and the area covered by the field sample
        (used to rescale the field counts). Default is 1.0.
    method : {"analytical", "montecarlo"}, optional
        Method to compute probability. Default is "analytical".
    rng : numpy.random.Generator, int or None, optional
        Random generator (or seed) used by the ``"montecarlo"`` method. Default is None
        (fresh, non reproducible generator).

    Returns
    -------
    NDArray
        Array of shape (N, 2) containing the star index and its membership
        probability.

    Raises
    ------
    ValueError
        If ``method`` is not ``"analytical"`` or ``"montecarlo"``.
    """
    if method not in ["analytical", "montecarlo"]:
        raise ValueError("method must be 'analytical' or 'montecarlo'")

    cell_counts_dict = dict(cell_counts)
    cell_points_dict = dict(cell_points)

    pts_all = []
    target_counts = []
    field_counts_rescaled = []

    for rid in common_regions:
        if rid not in cell_points_dict:
            continue
        pts = cell_points_dict[rid]
        target_counts.append(len(pts))
        field_counts_rescaled.append(cell_counts_dict.get(rid, 0) * fov_ratio)
        pts_all.extend(pts)

    if len(pts_all) == 0:
        return np.empty((0, 2), dtype=float)

    pts_all_arr = np.array(pts_all)
    target_counts_arr = np.array(target_counts)
    field_counts_rescaled_arr = np.array(field_counts_rescaled)

    if method == "analytical":
        membership_probs = np.zeros(len(pts_all_arr))

        idx_offset = 0
        for i in range(len(target_counts_arr)):
            tc = target_counts_arr[i]
            if tc > 0:
                prob = max(0.0, 1.0 - field_counts_rescaled_arr[i] / tc)
                membership_probs[idx_offset : idx_offset + tc] = prob
            idx_offset += tc

        return np.column_stack((pts_all_arr, membership_probs))

    # montecarlo method
    membership_probs = _montecarlo_retention(
        target_counts_arr, field_counts_rescaled_arr, iter, np.random.default_rng(rng)
    )
    return np.column_stack((pts_all_arr, membership_probs))


def _decontaminate_group(
    cluster_pts: NDArray,
    field_pts: NDArray,
    fov_ratio: float,
    min_star_per_cell: int,
    which_voronoi: str,
    do_dilation: bool,
    membership_iter: int,
    membership_method: str,
    max_merge_area_ratio: float | None,
    rng: np.random.Generator,
) -> tuple[NDArray, GroupGrid]:
    """Statistical decontamination of one spatial group on its Voronoi CMD grid.

    Parameters
    ----------
    cluster_pts : NDArray
        (colour, magnitude) of the target stars of the group, shape (N, 2).
    field_pts : NDArray
        (colour, magnitude) of the parallel field stars, shape (M, 2).
    fov_ratio : float
        Area of the group region divided by the area of the parallel field.
    min_star_per_cell, which_voronoi, do_dilation, membership_iter, membership_method
        See :func:`compute_statistical_membership`.
    max_merge_area_ratio : float or None
        See :func:`compute_statistical_membership`.
    rng : numpy.random.Generator
        Random generator of the Monte Carlo membership.

    Returns
    -------
    membership : NDArray
        (K, 2) array of positional star indices (within the group) and memberships.
    grid : GroupGrid
        Cells, their target stars and expected field counts.
    """
    dilate = do_dilation and min_star_per_cell <= len(cluster_pts)
    if do_dilation and not dilate:
        logger.info(
            f"\tNot enough stars in this region ({len(cluster_pts)}, requested {min_star_per_cell})"
        )

    cvt_grid = cvtGrid(
        cluster_pts,
        iter=1,
        dilate=dilate,
        which=which_voronoi,
        target_median=min_star_per_cell,
        max_merge_area_ratio=max_merge_area_ratio,
    )
    regions = (
        cvt_grid.dilated_grid if (dilate and cvt_grid.dilated_grid is not None) else cvt_grid.grid
    )

    cell_field_counts = get_regions_count(regions, field_pts)
    points_in_regions = get_pts_in_regions(regions, cluster_pts)
    active_regions = [el[0] for el in points_in_regions]

    membership = get_membership(
        cell_field_counts,
        points_in_regions,
        active_regions,
        membership_iter,
        fov_ratio,
        method=membership_method,
        rng=rng,
    )
    field_counts = {int(cell): count * fov_ratio for cell, count in cell_field_counts}
    grid = GroupGrid(regions, points_in_regions, field_counts, np.asarray(cluster_pts))
    return membership, grid


def _decontaminate_group_averaged(
    band1: NDArray,
    band2: NDArray,
    errors: tuple[NDArray, NDArray],
    field_pts: NDArray,
    fov_ratio: float,
    grid_args: tuple[int, str, bool, int, str, float | None],
    n_realizations: int,
    rng: np.random.Generator,
) -> tuple[NDArray, GroupGrid]:
    """Decontaminate a group, averaging the membership over jittered Voronoi grids.

    With ``n_realizations == 1`` the grid is built on the observed CMD positions (original
    algorithm). Otherwise each realization perturbs the band 1 and band 2 magnitudes of
    the target stars with their photometric errors before building the grid, and the
    membership of each star is the mean over the realizations. This makes the result
    independent of the particular noise realization that shaped the grid.

    Parameters
    ----------
    band1, band2 : NDArray
        Target magnitudes of the group.
    errors : tuple of NDArray
        Photometric errors of band 1 and band 2.
    field_pts : NDArray
        (colour, magnitude) of the parallel field stars.
    fov_ratio : float
        Area of the group region divided by the area of the parallel field.
    grid_args : tuple
        ``(min_star_per_cell, which_voronoi, do_dilation, membership_iter,
        membership_method, max_merge_area_ratio)``.
    n_realizations : int
        Number of grid realizations.
    rng : numpy.random.Generator
        Random generator.

    Returns
    -------
    membership : NDArray
        (K, 2) array of positional star indices (within the group) and memberships.
    grid : GroupGrid
        Grid of the last realization.
    """
    if n_realizations <= 1:
        return _decontaminate_group(
            np.column_stack((band1 - band2, band1)), field_pts, fov_ratio, *grid_args, rng
        )

    total = np.zeros(len(band1))
    counts = np.zeros(len(band1))
    for _ in range(n_realizations):
        b1 = band1 + rng.normal(0.0, errors[0])
        b2 = band2 + rng.normal(0.0, errors[1])
        membership, grid = _decontaminate_group(
            np.column_stack((b1 - b2, b1)), field_pts, fov_ratio, *grid_args, rng
        )
        if len(membership) > 0:
            idx = membership[:, 0].astype(int)
            total[idx] += membership[:, 1]
            counts[idx] += 1
    seen = counts > 0
    averaged = np.column_stack((np.flatnonzero(seen), total[seen] / counts[seen]))
    return averaged, grid


def _residual_color_shift(delta_ebv: NDArray, dr_params: dict[str, Any]) -> float:
    """Typical color shift [mag] of a reddening correction: median |dE(B-V)| (A1 - A2)."""
    color_per_ebv = R_V * (dr_params["rband1"] - dr_params["rband2"])
    return float(np.nanmedian(np.abs(delta_ebv))) * color_per_ebv


def _photometric_error(df: DataFrame, error_cols: list[str]) -> float:
    """Median color error ``sqrt(err1^2 + err2^2)`` of the two bands."""
    return float(np.median((df[error_cols[0]] ** 2 + df[error_cols[1]] ** 2) ** 0.5))


def _plot_reddening_step(
    df_cluster: DataFrame,
    band_cols: tuple[str, str],
    coord_cols: tuple[str, str],
    center: tuple[float, float],
    ebv: NDArray,
) -> None:
    """Legacy interactive plots of the reddening step (``plot_dred=True``)."""
    from mgcs_pytools import plotting

    plotting.plot_cmd(df_cluster[band_cols[0]], df_cluster[band_cols[1]])
    plotting.plot_reddening_map(
        df_cluster[coord_cols[0]], df_cluster[coord_cols[1]], center[0], center[1], ebv
    )
    plt.draw()
    plt.pause(1.0)


def compute_statistical_membership(
    df_cluster: DataFrame,
    df_field: DataFrame,
    target_mag_col: list[str],
    target_mag_col_error: list[str],
    field_mag_col: list[str],
    dr_params: dict[str, Any],
    parallel_fov: float,
    member_threshold: float = 0.6,
    minstars: int = 200,
    racol: str = "RA",
    deccol: str = "DEC",
    min_star_per_cell: int = 3,
    membership_iter: int = 100,
    roi: Any = None,
    plot_dred: bool = False,
    plot_voronoi: bool = False,
    which_voronoi: str = "dilation",
    do_dilation: bool = True,
    membership_method: str = "montecarlo",
    max_iter: int = 20,
    rng: np.random.Generator | int | None = None,
    coordinate_frame: str = "sky",
    coordinate_scale: float = 1.0,
    grid_realizations: int = 1,
    max_merge_area_ratio: float | None = 10.0,
    center: tuple[float, float] | None = None,
    progress_callback: ProgressCallback | None = None,
    should_stop: StopCallback | None = None,
    field_racol: str | None = None,
    field_deccol: str | None = None,
    field_coordinate_frame: str | None = None,
    field_coordinate_scale: float = 1.0,
) -> DataFrame:
    """Compute the statistical membership of stars in a cluster field.

    The input dataframes are not modified. The procedure iterates differential reddening
    correction and CMD decontamination until the typical residual reddening correction,
    expressed as a color shift (median of ``|dE(B-V)| * (A1 - A2) / E(B-V)`` over all the
    stars, before the correction threshold), falls below the median color error
    ``sqrt(err1^2 + err2^2)``; one more iteration is then performed.

    Parameters
    ----------
    df_cluster : DataFrame
        DataFrame containing the cluster stars.
    df_field : DataFrame
        DataFrame containing the field stars.
    target_mag_col : list of str
        List containing the names of the columns with the magnitudes
        to use for the target CMD (band1, band2).
    target_mag_col_error : list of str
        List containing the names of the columns with the magnitude errors
        to use for the target CMD (band1, band2).
    field_mag_col : list of str
        List containing the names of the columns with the magnitudes
        to use for the field CMD (band1, band2).
    dr_params : dict
        Dictionary containing input parameters for the differential reddening
        correction. It must contain the following keys:

        - ``'rband1'``: the A(lambda)/A(V) extinction ratio of band1,
        - ``'rband2'``: the A(lambda)/A(V) extinction ratio of band2,
        - ``'TO_mag'``: the magnitude of the Turn-off,
        - ``'TO_color'``: the color of the Turn-off.

        Optional keys are ``'nref'`` (or ``'n_reference_stars'``), the number of
        reference stars (default 50), and ``'ord_step'``, the bin size in the
        'ordinate' to calculate the ridge line (default 0.1).

        The keys ``'band1'``, ``'band2'``, ``'xcol'`` and ``'ycol'`` are set by this
        function on an internal copy (the input dictionary is not modified).
    parallel_fov : float
        Sky area of the parallel (field) FoV in deg^2.
    member_threshold : float, optional
        Membership threshold to consider a star as a reference member of the cluster.
        Default is 0.6.
    minstars : int, optional
        Target number of field stars in each spatial region (see
        :func:`spatial_groupby`). Default is 200.
    racol : str, optional
        Name of the column containing the RA of the stars. Default is ``"RA"``.
    deccol : str, optional
        Name of the column containing the DEC of the stars. Default is ``"DEC"``.
    min_star_per_cell : int, optional
        Target median number of stars per Voronoi cell (``target_median`` of
        :class:`CVTGrid`). Default is 3.
    membership_iter : int, optional
        Number of iterations to perform for the membership calculation
        (used by the ``"montecarlo"`` method). Default is 100.
    roi : list of tuple of float or shapely.Polygon or None, optional
        Region of interest for the differential reddening correction, given as the
        polygon vertices (or the polygon) in the rotated (abscissa, ordinate) CMD plane.
        If None, an interactive selection window is opened. Default is None.
    plot_dred : bool, optional
        Deprecated, use ``progress_callback``. If True, plot the differential
        reddening correction results.
        Default is False.
    plot_voronoi : bool, optional
        Deprecated, use ``progress_callback``. If True, plot the Voronoi grid used
        for the membership calculation.
        Default is False.
    which_voronoi : {"dilation", "wkmeans"}, optional
        Type of Voronoi grid to use: ``"dilation"`` (Lloyd-relaxed CVT, optionally
        dilated) or ``"wkmeans"`` (CVT seeded with weighted k-means).
        Default is ``"dilation"``.
    do_dilation : bool, optional
        If True, merge neighbouring Voronoi cells until the median number of stars per
        cell reaches ``min_star_per_cell`` (only for ``which_voronoi="dilation"``).
        Default is True.
    membership_method : {"analytical", "montecarlo"}, optional
        Method to compute the membership probability. Default is ``"montecarlo"``.
    max_iter : int, optional
        Maximum number of differential reddening and decontamination iterations.
        Default is 20.
    rng : numpy.random.Generator, int or None, optional
        Random generator (or seed) of the ``"montecarlo"`` membership. Pass an integer
        for reproducible results. Default is None.
    coordinate_frame : {"sky", "tangent", "detector"}, optional
        Frame of the ``racol``/``deccol`` coordinates: RA/Dec in degrees, coordinates
        already projected on a tangent plane, or detector pixels. All areas and
        distances are computed on a tangent plane in arcsec. Default is ``"sky"``.
    coordinate_scale : float, optional
        Arcseconds per coordinate unit for the ``"tangent"`` and ``"detector"``
        frames (e.g. the pixel scale in arcsec/pixel). Default is 1.
    grid_realizations : int, optional
        Number of Voronoi grid realizations per spatial group. With values above 1, the
        target magnitudes are perturbed with their photometric errors before building
        each grid and the membership is averaged over the realizations, which reduces
        the sensitivity of the result to the exact grid. The run time grows linearly.
        Default is 1 (single grid on the observed positions).
    max_merge_area_ratio : float or None, optional
        During the dilation, a cell absorbs only the neighbors whose area is at most
        this many times its own, so that the small cells of dense sequences are not
        merged with the large, almost empty cells at their edges. None removes the limit.
        Default is 10.
    center : tuple of float or None, optional
        Cluster center, in the units of ``racol``/``deccol``, used as the center of the
        concentric spatial regions. Default is None (center of the bounding box of the
        target catalog).
    progress_callback : callable or None, optional
        Called with a :class:`ProgressReport` after the reddening correction of every
        iteration, after every spatial group and at the end of every iteration.
        Default is None.
    should_stop : callable or None, optional
        Called before every iteration and group; if it returns True the computation
        stops with :class:`PipelineCancelled`. Default is None.
    field_racol, field_deccol : str or None, optional
        Position columns of ``df_field``. Default is None (the same names as in
        ``df_cluster``).
    field_coordinate_frame : {"sky", "tangent", "detector"} or None, optional
        Frame of the positions of ``df_field``. Default is None (frame and scale of
        ``df_cluster``).
    field_coordinate_scale : float, optional
        Arcseconds per coordinate unit of ``df_field``, used with ``field_coordinate_frame``.
        Default is 1.

    Returns
    -------
    DataFrame
        Copy of ``df_cluster`` with the columns ``membership``, ``delta_ebv`` and the
        differential-reddening corrected magnitudes (``<band>_drcorr``) added.

    Raises
    ------
    PipelineCancelled
        If ``should_stop`` returns True.
    """
    rng = np.random.default_rng(rng)
    dr_params = dict(dr_params)

    # make a copy to preserve the original dataframe
    df_cluster = df_cluster.copy()
    df_field = df_field.copy()

    groups, subfovs, instrument_fov = spatial_groupby(
        df_cluster,
        df_field,
        racol=racol,
        deccol=deccol,
        minstars=minstars,
        coordinate_frame=coordinate_frame,
        coordinate_scale=coordinate_scale,
        parallel_fov=parallel_fov,
        center=center,
        field_racol=field_racol,
        field_deccol=field_deccol,
        field_coordinate_frame=field_coordinate_frame,
        field_coordinate_scale=field_coordinate_scale,
    )

    # center used by the legacy reddening map plot (plot_dred)
    ra_center, dec_center = (
        center
        if center is not None
        else frame_center(df_cluster[racol], df_cluster[deccol], coordinate_frame)
    )

    # sub-FoV areas are in arcsec^2, parallel_fov in deg^2
    fov_ratio = [subfov.area / (parallel_fov * 3600.0**2) for subfov in subfovs]

    field_pts = np.column_stack(
        (
            df_field[field_mag_col[0]].values - df_field[field_mag_col[1]].values,
            df_field[field_mag_col[0]].values,
        )
    )

    # initialize the cluster columns for membership and differential reddening
    dr_band1_corr = target_mag_col[0] + "_drcorr"
    dr_band2_corr = target_mag_col[1] + "_drcorr"
    df_cluster[dr_band1_corr] = df_cluster[target_mag_col[0]]
    df_cluster[dr_band2_corr] = df_cluster[target_mag_col[1]]

    dr_params["band1"] = dr_band1_corr
    dr_params["band2"] = dr_band2_corr

    # nearest reference stars are searched on the tangent plane (true angular distances)
    xi, eta = project_catalog(df_cluster, racol, deccol, coordinate_frame, coordinate_scale, center)
    df_cluster[_XI_COL] = xi
    df_cluster[_ETA_COL] = eta
    dr_params["xcol"] = _XI_COL
    dr_params["ycol"] = _ETA_COL

    df_cluster["delta_ebv"] = 0.0
    df_cluster["membership"] = 1.0

    if plot_dred or plot_voronoi:
        warnings.warn(
            "plot_dred and plot_voronoi are deprecated; use progress_callback to receive "
            "the intermediate results and plot them.",
            DeprecationWarning,
            stacklevel=2,
        )

    n_groups = len(groups)
    grid_args = (
        min_star_per_cell,
        which_voronoi,
        do_dilation,
        membership_iter,
        membership_method,
        max_merge_area_ratio,
    )
    it = 0
    it_stop = None
    while True:
        _check_stop(should_stop)
        logger.info(f"ITERATION {it + 1}")

        # reddening differential correction (no correction threshold at the first iteration)
        logger.info("Compute differential reddening..")
        calc_correction_threshold = it > 0
        dr = differential_reddening(
            df_cluster,
            params=dr_params,
            member_threshold=member_threshold,
            calc_correction_threshold=calc_correction_threshold,
            roi=roi,
            plot=plot_dred,
        )
        EBV = dr.delta_ebv

        roi = dr.roi
        df_cluster[dr_band1_corr] = dr.band1
        df_cluster[dr_band2_corr] = dr.band2
        df_cluster["delta_ebv"] += EBV

        if plot_dred:
            _plot_reddening_step(
                df_cluster,
                (dr_band1_corr, dr_band2_corr),
                (racol, deccol),
                (ra_center, dec_center),
                EBV,
            )

        logger.info("...differential reddening completed")
        logger.info(
            f"EBV stat (mean, min, max): {np.median(EBV):.6f}, {EBV.min():.6f}, {EBV.max():.6f}"
        )
        logger.info(
            f"Number of stars with null ebv: {np.sum(EBV == 0.0) / EBV.shape[0] * 100:.2f}%"
            f" ({np.sum(EBV == 0.0)} over {EBV.shape[0]})"
        )
        photometric_error = _photometric_error(df_cluster, target_mag_col_error)
        logger.info(f"Mean photometric error: {photometric_error:.6f}")
        _notify(
            progress_callback,
            ProgressReport(
                stage="reddening",
                iteration=it + 1,
                max_iter=max_iter,
                n_groups=n_groups,
                message=f"Iteration {it + 1}: differential reddening corrected",
                delta_ebv=np.asarray(EBV).copy(),
                delta_ebv_estimated=np.asarray(dr.delta_ebv_estimated).copy(),
                spatial_regions=list(subfovs),
                reddening=dr,
            ),
        )

        logger.info("Start decontamination process..")
        for i, (group, fovr) in enumerate(zip(groups, fov_ratio)):
            _check_stop(should_stop)
            logger.info(f"\t#### GROUP N.{i + 1} ####")

            b1 = df_cluster.loc[group.index, dr_band1_corr].to_numpy()
            b2 = df_cluster.loc[group.index, dr_band2_corr].to_numpy()
            errors = (
                df_cluster.loc[group.index, target_mag_col_error[0]].to_numpy(),
                df_cluster.loc[group.index, target_mag_col_error[1]].to_numpy(),
            )
            membership, grid = _decontaminate_group_averaged(
                b1, b2, errors, field_pts, fovr, grid_args, grid_realizations, rng
            )

            if plot_voronoi:
                from mgcs_pytools import plotting

                plotting.plot_cmd_and_vorgrid(b1, b2, grid.regions, grid.points_in_regions)
                plt.draw()
                plt.pause(1.0)

            if len(membership) > 0:
                logger.info(
                    f"\tMembership (mean, min, max): "
                    f"({membership[:, 1].mean():.4f},"
                    f" {membership[:, 1].min():.4f},"
                    f" {membership[:, 1].max():.4f})\n\n"
                )
                cluster_ids = group.index.values
                df_cluster.loc[cluster_ids[membership[:, 0].astype(int)], "membership"] = (
                    membership[:, 1]
                )

            _notify(
                progress_callback,
                ProgressReport(
                    stage="group",
                    iteration=it + 1,
                    max_iter=max_iter,
                    n_groups=n_groups,
                    group=i + 1,
                    message=f"Iteration {it + 1}: group {i + 1}/{n_groups} decontaminated",
                    regions=grid.regions,
                    grid=grid,
                    group_index=group.index.to_numpy(),
                ),
            )

        last_iteration = it == it_stop or it + 1 >= max_iter
        residual = _residual_color_shift(dr.delta_ebv_estimated, dr_params)
        logger.info(
            f"Typical residual color correction: {residual:.5f} mag "
            f"(median color error {photometric_error:.5f} mag)"
        )
        if not last_iteration and residual < photometric_error:
            logger.info("Differential reddening converged, stopping iterations.")
            logger.info("Next iteration will be the last one.")
            it_stop = it + 1

        _notify(
            progress_callback,
            ProgressReport(
                stage="iteration",
                iteration=it + 1,
                max_iter=max_iter,
                n_groups=n_groups,
                message=f"Iteration {it + 1} completed",
                membership=df_cluster["membership"].to_numpy().copy(),
                converged=it_stop is not None,
                residual=residual,
                color_error=photometric_error,
            ),
        )

        if last_iteration:
            break
        it += 1

    return df_cluster.drop(columns=[_XI_COL, _ETA_COL])


# Backward compatibility alias
do_statistical_membership = compute_statistical_membership
