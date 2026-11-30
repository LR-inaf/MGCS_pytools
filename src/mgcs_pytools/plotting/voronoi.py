"""Voronoi grids of the CMD decontamination."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import Voronoi, voronoi_plot_2d
from shapely import Polygon

from ._figure import (
    DEFAULT_BAND1_LABEL,
    DEFAULT_BAND2_LABEL,
    axes_or_new,
    cmd_labels,
    foreground,
)
from .cmd import plot_cmd


def plot_voronoi_grid(
    regions: Sequence[Polygon] | NDArray,
    pts_in_regions: Sequence[tuple[int, Sequence[int]]],
    ax: Axes | None = None,
    cmap: str = "viridis",
) -> Figure:
    """Draw Voronoi cells colored by the number of stars they contain.

    Parameters
    ----------
    regions : sequence of shapely.Polygon
        Cells (merged cells may be MultiPolygons).
    pts_in_regions : sequence of (int, sequence of int)
        ``(region_index, star_indices)`` pairs, as returned by
        :func:`mgcs_pytools.statistical_membership.get_pts_in_regions`.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, a new figure is created.
    cmap : str, optional
        Colormap of the star counts. Default is ``"viridis"``.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the grid.
    """
    fig, ax = axes_or_new(ax)
    counts = np.zeros(len(regions))
    for rid, pts in pts_in_regions:
        counts[int(rid)] = len(pts)
    polygons, values = [], []
    for region, count in zip(regions, counts):
        for part in getattr(region, "geoms", [region]):
            polygons.append(np.asarray(part.exterior.coords))
            values.append(count)
    norm = Normalize(0, max(float(np.max(counts, initial=0.0)), 1.0))
    cells = PolyCollection(polygons, array=np.asarray(values), cmap=cmap, norm=norm)
    cells.set(edgecolor=foreground(), linewidth=0.3)
    ax.add_collection(cells)
    ax.autoscale_view()
    fig.colorbar(cells, ax=ax, label="Stars per cell")
    return fig


def plot_cmd_and_vorgrid(
    b: ArrayLike,
    v: ArrayLike,
    regions: Sequence[Polygon] | NDArray,
    pts_in_regions: Sequence[tuple[int, Sequence[int]]],
    cmap: str = "viridis",
    ax: Axes | None = None,
    blabel: str = DEFAULT_BAND1_LABEL,
    vlabel: str = DEFAULT_BAND2_LABEL,
) -> Figure:
    """Plot a CMD on top of its Voronoi grid colored by the number of stars per cell.

    Parameters
    ----------
    b, v : array-like
        Magnitudes in band 1 and band 2.
    regions : sequence of shapely.Polygon
        Cells of the grid.
    pts_in_regions : sequence of (int, sequence of int)
        Stars in each cell (see :func:`plot_voronoi_grid`).
    cmap : str, optional
        Colormap of the star counts. Default is ``"viridis"``.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, a new figure is created.
    blabel, vlabel : str, optional
        Labels of band 1 and band 2.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the CMD and the grid.
    """
    fig, ax = axes_or_new(ax)
    plot_voronoi_grid(regions, pts_in_regions, ax=ax, cmap=cmap)
    plot_cmd(b, v, ax=ax, color="red", ms=1, alpha=0.6, **cmd_labels(blabel, vlabel))
    return fig


def show_cmds_with_voronoi(
    cvor: Voronoi,
    cpoints: NDArray,
    b: ArrayLike,
    v: ArrayLike,
    padx: float = 0.05,
    pady: float = 0.05,
    ax: Axes | None = None,
) -> Figure:
    """Show a CMD over the raw Voronoi tessellation of its stars.

    Parameters
    ----------
    cvor : scipy.spatial.Voronoi
        Voronoi diagram to plot.
    cpoints : NDArray
        Generators of the diagram; they define the plot limits.
    b, v : array-like
        Magnitudes in band 1 and band 2.
    padx, pady : float, optional
        Padding of the limits. Default is 0.05.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, a new figure is created.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the CMD and the tessellation.
    """
    fig, ax = axes_or_new(ax)
    voronoi_plot_2d(
        cvor, ax=ax, show_vertices=False, show_points=False,
        line_colors="orange", line_alpha=0.5, line_width=0.5,
    )  # fmt: skip
    plot_cmd(b, v, ax=ax, inverty=False)
    ax.set(
        xlim=(cpoints[:, 0].min() - padx, cpoints[:, 0].max() + padx),
        ylim=(cpoints[:, 1].max() + pady, cpoints[:, 1].min() - pady),
    )
    return fig
