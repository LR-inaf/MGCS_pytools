"""Differential reddening correction of a cluster colour-magnitude diagram (CMD).

The CMD is translated to the main-sequence turn-off and rotated so that the reddening
vector is parallel to the abscissa. A fiducial line is fitted on the reference main-sequence
stars, and the median abscissa offset of the nearest reference stars gives the differential
reddening of each star.
"""

import logging
import warnings
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from scipy.stats import binned_statistic
from shapely import (
    Polygon,
    plotting,
)

logger = logging.getLogger(__name__)


class ROISelector:
    """Interactive polygon selector (region of interest) on a 2D scatter plot.

    The instance is registered as the callback of the matplotlib mouse and keyboard
    events: left click adds a vertex, spacebar closes the polygon, ``c`` cancels it and
    ``q`` ends the interactive session.

    Parameters
    ----------
    points : NDArray
        Array with shape (N, 2) of the points to select from.
    vertices : list of tuple of float, optional
        Initial polygon vertices. If at least three vertices are given, the polygon is
        built immediately and no interaction is required. Default is None.

    Attributes
    ----------
    points : NDArray
        Array of 2D input points.
    coords : list of tuple of float
        Current polygon vertices.
    polygon : shapely.Polygon or None
        Selected polygon, None until it has been closed.
    points_in : NDArray or None
        Boolean mask of ``points`` lying inside ``polygon``, None until the polygon is closed.
    ax : matplotlib.axes.Axes or None
        Matplotlib axes for the selection figure.
    fig : matplotlib.figure.Figure or None
        Matplotlib figure for interactive selection.
    patch : matplotlib.patches.Polygon or None
        Drawn polygon patch.
    cid_MOUSE : int or None
        Event callback connection ID for mouse button events.
    cid_KEYBOARD : int or None
        Event callback connection ID for key press events.
    """

    def __init__(self, points: np.ndarray, vertices: Optional[List[Tuple[float, float]]] = None):
        self.points = points

        self.ax = None
        self.fig = None
        self.cid_MOUSE = None
        self.cid_KEYBOARD = None
        self.coords = vertices if vertices is not None else []
        self.polygon = None
        self.points_in = None
        self.patch = None

        if len(self.coords) >= 3:
            self.polygon = Polygon(self.coords)
            self.points_in = shapely.contains_xy(self.polygon, self.points[:, 0], self.points[:, 1])

    def start_selection(self):
        """Open the interactive figure and start the polygon selection.

        The figure shows ``points`` together with the available key bindings and blocks
        until the window is closed.
        """
        # generate fig
        self.generate_fig()

        # make plot
        self.ax.scatter(self.points[:, 0], self.points[:, 1], marker=".", s=0.5, lw=0.1)
        self.ax.set(
            xlabel="abscissa",
            ylabel="ordinate",
            title="CMD in the abscissa-ordinate plane",
        )
        self.ax.text(
            0.05,
            0.95,
            "Left click: add vertex\nSpacebar: close polygon\nC: cancel polygon\nQ: quit",
            transform=self.ax.transAxes,
            fontsize=8,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )
        self.fig.canvas.draw()
        plt.show()

    def __call__(self, event):
        """Handle a matplotlib mouse or keyboard event.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent or matplotlib.backend_bases.KeyEvent
            ``button_press_event`` (left click adds a vertex) or ``key_press_event``
            (space closes the polygon, ``c`` cancels it, ``q`` quits).
        """
        # left click add vertices
        if event.name == "button_press_event" and event.button == 1:
            self.coords.append((event.xdata, event.ydata))
            self.ax.scatter(self.coords[-1][0], self.coords[-1][1], marker="o", c="blue", zorder=3)

            self.fig.canvas.draw()
            self.fig.canvas.flush_events()

        # spacebar create polygon
        elif event.name == "key_press_event" and event.key == " ":
            self.coords.append(self.coords[0])  # close polygon
            self.polygon = Polygon(self.coords)  # close polygon
            self.points_in = shapely.contains_xy(self.polygon, self.points[:, 0], self.points[:, 1])
            self.ax.scatter(
                self.points[self.points_in, 0],
                self.points[self.points_in, 1],
                marker=".",
                s=0.5,
                lw=0.5,
                c="red",
                zorder=3,
            )
            self.patch = plotting.patch_from_polygon(self.polygon, color="gray", alpha=0.5)

            self.ax.add_patch(self.patch)
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()

        # c cancel the polygon
        elif event.name == "key_press_event" and event.key == "c":
            self.coords = []
            self.polygon = None
            self.patch = None
            self.ax.clear()
            self.ax.scatter(
                self.points[:, 0],
                self.points[:, 1],
                marker=".",
                s=0.5,
                lw=0.5,
                zorder=3,
            )

            self.ax.set(
                xlabel="abscissa",
                ylabel="ordinate",
                title="CMD in the abscissa-ordinate plane",
            )
            self.ax.text(
                0.05,
                0.95,
                "Left click: add vertex\nSpacebar: close polygon\nC: cancel polygon\nQ: quit",
                transform=self.ax.transAxes,
                fontsize=8,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
            )

            self.fig.canvas.draw()
            self.fig.canvas.flush_events()

        # q close the intercative session
        elif event.name == "key_press_event" and event.key == "q":
            for c in [self.cid_KEYBOARD, self.cid_MOUSE]:
                self.fig.canvas.mpl_disconnect(c)
            plt.close(self.fig)
            return

    def generate_fig(self):
        """Create the figure and connect the mouse and keyboard event callbacks."""
        self.fig, self.ax = plt.subplots(layout="constrained")
        self.cid_MOUSE = self.ax.figure.canvas.mpl_connect("button_press_event", self)
        self.cid_KEYBOARD = self.ax.figure.canvas.mpl_connect("key_press_event", self)


R_V = 3.1
"""Total-to-selective extinction ratio used to convert A(lambda)/A(V) into A(lambda)/E(B-V)."""


def reddening_angle(rband1: float, rband2: float) -> float:
    """Angle of the reddening vector in the (colour, magnitude) plane.

    Parameters
    ----------
    rband1 : float
        A(lambda)/A(V) extinction ratio of band 1 (the magnitude axis of the CMD).
    rband2 : float
        A(lambda)/A(V) extinction ratio of band 2.

    Returns
    -------
    float
        Angle [rad] between the colour axis and the reddening vector
        (``arctan2(A1, A1 - A2)``).
    """
    a_band1 = R_V * rband1
    a_band2 = R_V * rband2
    return float(np.arctan2(a_band1, a_band1 - a_band2))


def rotate_cmd(
    band1: NDArray,
    band2: NDArray,
    rband1: float,
    rband2: float,
    to_mag: float,
    to_color: float,
) -> Tuple[NDArray, NDArray]:
    """Move the CMD to the turn-off and rotate it along the reddening vector.

    In the returned (abscissa, ordinate) frame the origin is the main-sequence turn-off
    and the reddening vector is parallel to the abscissa, so differential reddening
    shifts stars only along the abscissa.

    Parameters
    ----------
    band1, band2 : NDArray
        Magnitudes in band 1 and band 2 (the CMD is ``band1`` vs ``band1 - band2``).
    rband1, rband2 : float
        A(lambda)/A(V) extinction ratios of band 1 and band 2.
    to_mag, to_color : float
        Turn-off magnitude (band 1) and colour.

    Returns
    -------
    abscissa, ordinate : NDArray
        Coordinates of the stars in the rotated frame.
    """
    theta = reddening_angle(rband1, rband2)
    band1_t = band1 - to_mag
    color_t = (band1 - band2) - to_color
    abscissa = color_t * np.cos(theta) + band1_t * np.sin(theta)
    ordinate = -color_t * np.sin(theta) + band1_t * np.cos(theta)
    return abscissa, ordinate


def unrotate_cmd(
    abscissa: NDArray,
    ordinate: NDArray,
    rband1: float,
    rband2: float,
    to_mag: float,
    to_color: float,
) -> Tuple[NDArray, NDArray]:
    """Inverse of :func:`rotate_cmd`: go back from (abscissa, ordinate) to magnitudes.

    Parameters
    ----------
    abscissa, ordinate : NDArray
        Coordinates in the rotated frame.
    rband1, rband2 : float
        A(lambda)/A(V) extinction ratios of band 1 and band 2.
    to_mag, to_color : float
        Turn-off magnitude (band 1) and colour.

    Returns
    -------
    band1, band2 : NDArray
        Magnitudes in band 1 and band 2.
    """
    theta = reddening_angle(rband1, rband2)
    color_t = abscissa * np.cos(theta) - ordinate * np.sin(theta)
    band1_t = abscissa * np.sin(theta) + ordinate * np.cos(theta)
    color = color_t + to_color
    band1 = band1_t + to_mag
    return band1, band1 - color


@dataclass(frozen=True)
class FiducialLine:
    """Fiducial ridge line of the reference main sequence in the rotated CMD.

    Attributes
    ----------
    median_ordinate : NDArray
        Median ordinate of the reference stars in each non-empty bin (spline knots).
    median_abscissa : NDArray
        Median abscissa of the reference stars in each non-empty bin.
    n_bins : int
        Number of ordinate bins used (including empty ones).
    spline : scipy.interpolate.CubicSpline
        Cubic spline giving the fiducial abscissa as a function of the ordinate.
    """

    median_ordinate: NDArray
    median_abscissa: NDArray
    n_bins: int
    spline: CubicSpline

    def __call__(self, ordinate: NDArray) -> NDArray:
        """Evaluate the fiducial abscissa at the given ordinates."""
        return self.spline(ordinate)


def fit_fiducial_line(ordinate: NDArray, abscissa: NDArray, ord_step: float) -> FiducialLine:
    """Fit the fiducial line of the reference stars with running medians and a cubic spline.

    Parameters
    ----------
    ordinate, abscissa : NDArray
        Rotated-frame coordinates of the reference main-sequence stars (non empty).
    ord_step : float
        Bin size along the ordinate.

    Returns
    -------
    FiducialLine
        The fitted fiducial line. With fewer than two populated bins, the line is
        constant at the median abscissa.
    """
    ord_max = float(ordinate.max())
    ord_min = float(ordinate.min())
    if ord_max <= ord_min:
        bins = np.array([ord_min - 0.5 * ord_step, ord_min + 0.5 * ord_step])
    else:
        n_step = max(1, int(round((ord_max - ord_min) / ord_step)))
        bins = np.linspace(ord_min, max(ord_max, ord_min + ord_step * n_step), n_step + 1)

    median_abs, _, _ = binned_statistic(ordinate, abscissa, statistic="median", bins=bins)
    median_ord, _, _ = binned_statistic(ordinate, ordinate, statistic="median", bins=bins)

    # Filter out empty bins (where binned_statistic returns NaN)
    valid_bins = ~np.isnan(median_abs) & ~np.isnan(median_ord)
    median_abs = median_abs[valid_bins]
    median_ord = median_ord[valid_bins]

    # Ensure strictly increasing points for CubicSpline
    if len(median_ord) >= 2:
        median_ord, unique_indices = np.unique(median_ord, return_index=True)
        median_abs = median_abs[unique_indices]

    if len(median_ord) < 2:
        median_ord = np.array([ord_min - 0.1, ord_max + 0.1])
        default_val = float(np.median(abscissa)) if len(abscissa) > 0 else 0.0
        median_abs = np.array([default_val, default_val])

    return FiducialLine(
        median_ordinate=median_ord,
        median_abscissa=median_abs,
        n_bins=len(bins) - 1,
        spline=CubicSpline(median_ord, median_abs),
    )


THRESHOLD_MODES = ("per_star", "global")


def _median_standard_error(values: NDArray, medians: NDArray) -> NDArray:
    """Standard error of the median of each row of ``values`` (NaN entries are ignored).

    The scatter is estimated with the median absolute deviation (MAD x 1.4826) and the
    standard error of the median is ``sqrt(pi / 2) * sigma / sqrt(n)``.
    """
    n_valid = np.sum(~np.isnan(values), axis=1)
    mad = np.nanmedian(np.abs(values - medians[:, None]), axis=1)
    sigma = 1.4826 * mad
    return np.sqrt(np.pi / 2) * sigma / np.sqrt(np.maximum(n_valid, 1))


def _significant_corrections(
    estimate: NDArray, sigma: NDArray, mode: str, n_sigma: float
) -> NDArray:
    """Mask of the corrections that are applied after the first iteration.

    Parameters
    ----------
    estimate : NDArray
        Estimated reddening correction of each star.
    sigma : NDArray
        Uncertainty of each estimate.
    mode : {"per_star", "global"}
        ``"per_star"``: apply the corrections larger than ``n_sigma`` times their own
        uncertainty (photometric-noise filter). ``"global"``: apply the corrections larger
        than ``n_sigma`` times the standard deviation of all the corrections (original
        algorithm, used for the published NGC 6749 run).
    n_sigma : float
        Threshold in units of sigma.

    Returns
    -------
    NDArray
        Boolean mask.

    Raises
    ------
    ValueError
        If ``mode`` is unknown.
    """
    if mode == "global":
        threshold = n_sigma * np.std(estimate)
        logger.info(f"correction threshold at: {threshold:.3f}")
        return np.abs(estimate) > threshold
    if mode == "per_star":
        significant = np.abs(estimate) > n_sigma * sigma
        logger.info(f"significant corrections: {significant.mean() * 100:.1f}% of the stars")
        return significant
    raise ValueError(f"Unknown threshold_mode {mode!r}; use one of {THRESHOLD_MODES}.")


@dataclass(frozen=True)
class DifferentialReddeningResult:
    """Detailed output of :func:`differential_reddening`.

    Attributes
    ----------
    band1, band2 : NDArray
        Corrected magnitudes.
    delta_ebv : NDArray
        Differential reddening applied to each star [mag] (zero where the correction
        threshold kept the star unchanged).
    delta_ebv_estimated : NDArray
        Differential reddening estimated for each star before the correction threshold.
    delta_ebv_sigma : NDArray
        Uncertainty of ``delta_ebv_estimated``: standard error of the median offset of the
        nearest reference stars.
    roi : shapely.Polygon
        Region of interest used to select the reference main-sequence stars.
    fiducial : FiducialLine
        Fiducial line of the reference stars in the rotated CMD.
    n_reference : int
        Number of reference stars inside the ROI.
    abscissa, ordinate : NDArray
        Rotated CMD of all the stars (before the correction), where the ROI is drawn.
    reference_index : NDArray
        Positions (rows of the input DataFrame) of the reference stars.
    """

    band1: NDArray
    band2: NDArray
    delta_ebv: NDArray
    delta_ebv_estimated: NDArray
    delta_ebv_sigma: NDArray
    roi: Polygon
    fiducial: FiducialLine
    n_reference: int
    abscissa: NDArray = field(default_factory=lambda: np.empty(0))
    ordinate: NDArray = field(default_factory=lambda: np.empty(0))
    reference_index: NDArray = field(default_factory=lambda: np.empty(0, dtype=int))


def _nearest_reference_stars(points: NDArray, ref_index: NDArray, n_ref: int) -> NDArray:
    """Indices (into the reference set) of the ``n_ref`` nearest reference stars of each star.

    A star that belongs to the reference set is not counted among its own neighbors;
    all the other stars use their ``n_ref`` nearest reference stars.

    Parameters
    ----------
    points : NDArray
        (N, 2) spatial coordinates of all the stars.
    ref_index : NDArray
        Positions, in ``points``, of the reference stars.
    n_ref : int
        Number of neighbors.

    Returns
    -------
    NDArray
        (N, k) indices into ``ref_index``, with ``k = min(n_ref, len(ref_index) - 1)``
        (at least 1).
    """
    n_ref_stars = len(ref_index)
    k_query = min(n_ref + 1, n_ref_stars)
    _, indices = cKDTree(points[ref_index]).query(points, k=k_query)
    indices = np.asarray(indices).reshape(len(points), k_query)
    if k_query == 1:
        return indices

    # position of each star inside the reference set (-1 if it is not a reference star)
    self_pos = np.full(len(points), -1)
    self_pos[ref_index] = np.arange(n_ref_stars)
    drop = indices == self_pos[:, None]
    # stars not found among their own neighbors drop the farthest neighbor instead
    not_found = ~drop.any(axis=1)
    drop[not_found, -1] = True
    # duplicated positions could match twice: keep only the first match per row
    first = drop.argmax(axis=1)
    drop[:] = False
    drop[np.arange(len(points)), first] = True
    return indices[~drop].reshape(len(points), k_query - 1)


def differential_reddening(
    df: pd.DataFrame,
    params: dict,
    member_threshold: float = 0.9,
    calc_correction_threshold: bool = True,
    roi: Optional[List[Tuple[float, float]] | Polygon] = None,
    plot: bool = False,
) -> DifferentialReddeningResult:
    """Compute the differential reddening correction for a cluster (detailed result).

    Each star is corrected by the median offset from the fiducial line of its nearest
    reference stars. With ``calc_correction_threshold``, only significant corrections are
    applied, so that photometric noise is not "corrected": by default (``threshold_mode``
    ``"per_star"``) those larger than ``threshold_sigma`` (2) times their own uncertainty,
    estimated from the scatter of the neighbors; with ``"global"`` those larger than
    ``threshold_sigma`` times the standard deviation of all the corrections.

    Parameters
    ----------
    df : DataFrame
        DataFrame containing the photometric data. It must contain the columns named in
        ``params`` plus ``membership`` (membership probability) and ``delta_ebv``
        (initial differential reddening).
    params : dict
        Dictionary of parameters. Required keys: ``xcol`` and ``ycol`` (spatial coordinate
        columns), ``band1`` and ``band2`` (magnitude columns), ``rband1`` and ``rband2``
        (A(lambda)/A(V) extinction ratios of band1 and band2, multiplied internally by
        R_V = 3.1 to obtain A(lambda)/E(B-V)),
        ``TO_mag`` and ``TO_color`` (main-sequence turn-off magnitude and colour).
        Optional keys: ``n_reference_stars`` (alias ``nref``, number of nearest reference
        stars, default 50), ``ord_step`` (bin size along the ordinate, default 0.1),
        ``threshold_mode`` (``"per_star"`` or ``"global"``, default ``"per_star"``) and
        ``threshold_sigma`` (default 2).
    member_threshold : float, optional
        Membership probability threshold to select reference stars. Default is 0.9.
    calc_correction_threshold : bool, optional
        If True, applies a 2-sigma threshold to the evaluated differential reddening. Default is True.
    roi : list of tuples or Polygon, optional
        Region of interest in the transformed CMD defining the main sequence. Default is None.
        If None, triggers an interactive GUI selection (requires a display).
    plot : bool, optional
        If True, plots the fiducial line fit. Default is False.

    Returns
    -------
    DifferentialReddeningResult
        Corrected magnitudes, applied and estimated reddening, ROI and fiducial line.

    Raises
    ------
    ValueError
        If the region of interest contains no reference stars.
    """
    # A(lambda)/E(B-V) of the two bands
    rband1 = R_V * params["rband1"]
    rband2 = R_V * params["rband2"]

    # number of nearest reference stars used for the correction
    n_ref = params.get("n_reference_stars", params.get("nref", 50))
    rotation = (params["rband1"], params["rband2"], params["TO_mag"], params["TO_color"])

    is_ref = (df["membership"] > member_threshold).to_numpy()
    x = df[params["xcol"]].values
    y = df[params["ycol"]].values
    band1 = df[params["band1"]].values  # calibrated magnitude in band 1 [mag]
    band2 = df[params["band2"]].values  # calibrated magnitude in band 2 [mag]

    delta_E_B_V_init = df["delta_ebv"].values

    band1_ini = band1.copy()
    band2_ini = band2.copy()

    # translate the CMD to the turn-off and rotate it so that the reddening vector is
    # parallel to the abscissa
    abscissa, ordinate = rotate_cmd(band1, band2, *rotation)
    abscissa_ref = abscissa[is_ref]
    ordinate_ref = ordinate[is_ref]

    if roi is None:
        # spawn cmd widget to choose box
        myROI = ROISelector(np.vstack((abscissa_ref, ordinate_ref)).T)
        myROI.start_selection()  # blocks until selection window is closed
        if myROI.points_in is None or myROI.polygon is None:
            raise ValueError(
                "No region of interest (ROI) polygon was selected before closing the window."
            )
        poli = myROI.polygon
        filter = myROI.points_in
    else:
        poli = Polygon(roi) if not isinstance(roi, Polygon) else roi
        filter = shapely.contains_xy(poli, abscissa_ref, ordinate_ref)

    # Define MS stars
    ms_ord = ordinate_ref[filter]
    ms_abs = abscissa_ref[filter]

    if len(ms_ord) == 0:
        raise ValueError(
            "ROI filter selected 0 reference stars in rotated abscissa, ordinate space. "
            "Ensure the ROI polygon overlaps with the rotated star coordinates."
        )

    ord_step = float(params["ord_step"]) if "ord_step" in params else 0.1
    fiducial = fit_fiducial_line(ms_ord, ms_abs, ord_step)
    fiducial_line_ord_all = fiducial(ms_ord)
    # interp_abs = CubicSpline(median_abs, median_ord)
    # fiducial_line_abs_all = interp_abs(ms_abs)

    if plot:
        _, ax = plt.subplots(layout="constrained")
        ax.scatter(
            ms_abs,
            ms_ord,
            marker="x",
            s=2,
            lw=0.5,
            color="orange",
            label="reference stars",
            zorder=3,
        )
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        ax.scatter(
            abscissa_ref[filter],
            ordinate_ref[filter],
            marker=".",
            s=2,
            lw=1,
            color="black",
            label="all stars",
            zorder=2,
        )
        ax.plot(
            fiducial_line_ord_all[np.argsort(ms_ord)],
            np.sort(ms_ord),
            color="red",
            lw=1,
            label="Fiducial line",
            zorder=3,
        )
        ax.set(xlim=xlim, ylim=ylim, xlabel="abscissa", ylabel="ordinate")
        # ax.set(ylim=(-3, 1))
        ax.invert_xaxis()
        ax.legend()
        # plt.show(block=False)
        plt.draw()
        plt.pause(1.0)

    ########## STEP 5: search for nearest neighbours ##############
    ref_index = np.flatnonzero(is_ref)[filter]  # row of each reference MS star in df
    neighbor_indices = _nearest_reference_stars(np.column_stack((x, y)), ref_index, n_ref)

    ########## STEP 6: obtain median delta abscissa in the reference stars ##############
    delta_abscissa = ms_abs - fiducial_line_ord_all
    delta_abs_all = delta_abscissa[neighbor_indices]

    # Implement efficient NumPy-vectorized sigma-clipping & median
    medians = np.median(delta_abs_all, axis=1, keepdims=True)
    stds = np.std(delta_abs_all, axis=1, keepdims=True)

    # Create mask for valid elements (include boundary when std == 0)
    mask = (delta_abs_all >= (medians - 2 * stds)) & (delta_abs_all <= (medians + 2 * stds))

    # Use np.where to replace invalid elements with NaN, then compute nanmedian
    clipped = np.where(mask, delta_abs_all, np.nan)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        median_delta_abs = np.nanmedian(clipped, axis=1)
        sigma_delta_abs = _median_standard_error(clipped, median_delta_abs)

    ########## STEP 8: compute new magnitudes ##############
    # abscissa = abscissa - median_delta_abs
    abscissa_eval = abscissa - median_delta_abs

    band1_eval, band2_eval = unrotate_cmd(abscissa_eval, ordinate, *rotation)

    ########## STEP 9: evaluation of the differential reddening ##############
    # reddening estimated for every star, before the correction threshold
    delta_ebv_raw = ((band1_ini - band1_eval) - (band2_ini - band2_eval)) / (rband1 - rband2)
    # uncertainty of the estimate: standard error of the median offset of the neighbors
    delta_ebv_sigma = sigma_delta_abs / np.hypot(rband1, rband1 - rband2)
    if calc_correction_threshold:
        significant = _significant_corrections(
            delta_ebv_raw,
            delta_ebv_sigma,
            mode=params.get("threshold_mode", "per_star"),
            n_sigma=float(params.get("threshold_sigma", 2.0)),
        )
        apply = np.logical_and(significant, delta_E_B_V_init != 0)
        band1 = np.where(apply, band1_eval, band1)
        band2 = np.where(apply, band2_eval, band2)
    else:
        band1 = band1_eval
        band2 = band2_eval

    ########## STEP 10: compute differential reddening ##############
    A_band1_star = band1_ini - band1
    A_band2_star = band2_ini - band2
    delta_e_v_band = A_band1_star - A_band2_star
    delta_E_B_V = delta_e_v_band / (rband1 - rband2)

    return DifferentialReddeningResult(
        band1=band1,
        band2=band2,
        delta_ebv=delta_E_B_V,
        delta_ebv_estimated=delta_ebv_raw,
        delta_ebv_sigma=delta_ebv_sigma,
        roi=poli,
        fiducial=fiducial,
        n_reference=len(ms_ord),
        abscissa=abscissa,
        ordinate=ordinate,
        reference_index=ref_index,
    )


def compute_differential_reddening(
    df: pd.DataFrame,
    params: dict,
    member_threshold: float = 0.9,
    calc_correction_threshold: bool = True,
    roi: Optional[List[Tuple[float, float]] | Polygon] = None,
    plot: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[Polygon]]:
    """Compute the differential reddening correction for a cluster.

    Thin wrapper of :func:`differential_reddening` kept for backward compatibility; see it
    for the description of the parameters.

    Returns
    -------
    band1 : NDArray
        Corrected magnitudes for band 1.
    band2 : NDArray
        Corrected magnitudes for band 2.
    delta_E_B_V : NDArray
        Evaluated differential reddening for each star [mag].
    poli : shapely.Polygon or None
        The selected region of interest (Polygon) used for defining MS reference stars.
    """
    res = differential_reddening(df, params, member_threshold, calc_correction_threshold, roi, plot)
    return res.band1, res.band2, res.delta_ebv, res.roi
