"""Diagnostics of the photometric (statistical) membership."""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from numpy.typing import ArrayLike

from ._figure import (
    DEFAULT_BAND1_LABEL,
    DEFAULT_BAND2_LABEL,
    as_array,
    cmd_labels,
    foreground,
    new_figure,
)
from .cmd import plot_cmd
from .spatial import sky_offsets


def plot_membership_histogram(membership: ArrayLike, ax: Axes) -> None:
    """Histogram of the membership with its 16th, 50th and 84th percentiles."""
    p = as_array(membership)
    ax.hist(p, bins=30, range=(0, 1), density=True, color="0.6")
    for q, color in zip(np.percentile(p, [16, 50, 84]), ("tab:red", "tab:green", "tab:blue")):
        ax.axvline(q, color=color, ls="--", label=f"{q:.2f}")
    ax.set(title="Membership distribution", xlabel="Membership", ylabel="Density")
    ax.legend(title="16th / 50th / 84th pct")


def plot_membership_overview(
    btarget: ArrayLike,
    vtarget: ArrayLike,
    bfield: ArrayLike,
    vfield: ArrayLike,
    membership: ArrayLike,
    blabel: str = DEFAULT_BAND1_LABEL,
    vlabel: str = DEFAULT_BAND2_LABEL,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    cmd_cmap: str = "coolwarm",
    fig: Figure | None = None,
) -> Figure:
    """Four-panel overview: target CMD, field CMD, target colored by membership, histogram.

    Parameters
    ----------
    btarget, vtarget : array-like
        Target magnitudes in band 1 and band 2.
    bfield, vfield : array-like
        Parallel-field magnitudes in band 1 and band 2.
    membership : array-like
        Membership probability of the target stars.
    blabel, vlabel : str, optional
        Labels of band 1 and band 2.
    xlim, ylim : tuple of float, optional
        Limits of the CMD panels. Default is None (automatic, shared by all panels).
    cmd_cmap : str, optional
        Colormap of the membership. Default is ``"coolwarm"``.
    fig : matplotlib.figure.Figure, optional
        Empty figure to draw on. Default is None (new figure).

    Returns
    -------
    matplotlib.figure.Figure
        The overview figure.
    """
    fig = new_figure(fig, figsize=(12, 12))
    (ax_tg, ax_fl), (ax_memb, ax_hist) = fig.subplots(2, 2)
    labels = cmd_labels(blabel, vlabel)

    plot_cmd(btarget, vtarget, ax_tg, title="Target", **labels)
    ax_tg.set(**_limits(xlim, ylim))
    plot_cmd(bfield, vfield, ax_fl, title="Field", **labels)
    plot_cmd(btarget, vtarget, ax_memb, color=as_array(membership), cmap=cmd_cmap, alpha=0.6)
    ax_memb.set(title="Target with membership", **labels)
    for ax in (ax_fl, ax_memb):
        ax.set(xlim=ax_tg.get_xlim(), ylim=ax_tg.get_ylim())
    fig.colorbar(ScalarMappable(Normalize(0, 1), cmap=cmd_cmap), ax=ax_memb, label="Membership")
    plot_membership_histogram(membership, ax_hist)
    return fig


def plot_decontamination_snapshot(
    btarget: ArrayLike,
    vtarget: ArrayLike,
    bfield: ArrayLike,
    vfield: ArrayLike,
    membership: ArrayLike,
    member_threshold: float,
    blabel: str = DEFAULT_BAND1_LABEL,
    vlabel: str = DEFAULT_BAND2_LABEL,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    fig: Figure | None = None,
) -> Figure:
    """CMD decontamination at a membership threshold: target, members, rejected, field.

    Parameters
    ----------
    btarget, vtarget : array-like
        Target magnitudes in band 1 and band 2.
    bfield, vfield : array-like
        Parallel-field magnitudes in band 1 and band 2.
    membership : array-like
        Membership probability of the target stars.
    member_threshold : float
        Stars above the threshold are members, the others are rejected.
    blabel, vlabel : str, optional
        Labels of band 1 and band 2.
    xlim, ylim : tuple of float, optional
        Limits of the panels. Default is None (automatic, shared by all panels).
    fig : matplotlib.figure.Figure, optional
        Empty figure to draw on. Default is None (new figure).

    Returns
    -------
    matplotlib.figure.Figure
        The snapshot figure.
    """
    fig = new_figure(fig, figsize=(12, 12))
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    fig.suptitle(f"Decontamination at {member_threshold * 100:.0f}% membership")
    b, v, p = as_array(btarget), as_array(vtarget), as_array(membership)
    members = p > member_threshold
    panels = (
        (axes[0, 0], b, v, f"Target ({len(b)})"),
        (axes[0, 1], b[members], v[members], f"Members ({members.sum()})"),
        (axes[1, 0], b[~members], v[~members], f"Rejected ({(~members).sum()})"),
        (
            axes[1, 1],
            as_array(bfield),
            as_array(vfield),
            f"Parallel field ({len(as_array(bfield))})",
        ),
    )
    labels = cmd_labels(blabel, vlabel)
    for ax, bb, vv, title in panels:
        plot_cmd(bb, vv, ax, inverty=False, title=title, **labels)
    axes[0, 0].set(**_limits(xlim, ylim))
    if not axes[0, 0].yaxis_inverted():
        axes[0, 0].invert_yaxis()  # shared: inverts every panel once
    return fig


def plot_spatial_membership(
    ra: ArrayLike,
    dec: ArrayLike,
    membership: ArrayLike,
    member_threshold: float,
    frame: str = "sky",
    center: tuple[float, float] | None = None,
    fig: Figure | None = None,
) -> Figure:
    """Positions of the rejected and member stars, side by side.

    Parameters
    ----------
    ra, dec : array-like
        Coordinates of the stars (RA/Dec in degrees for ``frame="sky"``).
    membership : array-like
        Membership probability of each star.
    member_threshold : float
        Stars above the threshold are members, the others are rejected.
    frame : {"sky", "tangent", "detector"}, optional
        Coordinate frame. Sky coordinates are shown as offsets in arcsec from ``center``
        (East to the left). Default is ``"sky"``.
    center : tuple of float, optional
        Reference position of the offsets. Default is the center of the footprint.
    fig : matplotlib.figure.Figure, optional
        Empty figure to draw on. Default is None (new figure).

    Returns
    -------
    matplotlib.figure.Figure
        Figure with the "Rejected stars" and "Member stars" panels.
    """
    fig = new_figure(fig, figsize=(12, 6))
    ax_rej, ax_memb = fig.subplots(1, 2, sharex=True, sharey=True)
    x, y, labels, invert_x = sky_offsets(ra, dec, frame, center)
    members = as_array(membership) > member_threshold
    for ax, mask, title in (
        (ax_rej, ~members, "Rejected stars"),
        (ax_memb, members, "Member stars"),
    ):
        ax.scatter(x[mask], y[mask], s=1, lw=0, c=foreground(), alpha=0.5)
        ax.set(title=f"{title} ({mask.sum()})", aspect="equal", **labels)
    if invert_x:
        ax_rej.invert_xaxis()  # shared x axis
    return fig


def _limits(xlim: tuple[float, float] | None, ylim: tuple[float, float] | None) -> dict:
    """Axes.set keyword arguments for optional limits."""
    limits: dict = {}
    if xlim is not None:
        limits["xlim"] = xlim
    if ylim is not None:
        limits["ylim"] = ylim
    return limits
