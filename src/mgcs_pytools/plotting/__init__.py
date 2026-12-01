"""Diagnostic plots of MGCS_pytools.

Every function returns a :class:`matplotlib.figure.Figure` and accepts an optional
``ax`` (single panel) or ``fig`` (multi-panel) to draw on an existing figure, e.g. one
embedded in a GUI. Without them a new pyplot figure is created.

Modules
-------
- :mod:`~mgcs_pytools.plotting.cmd`: observed and rotated color-magnitude diagrams.
- :mod:`~mgcs_pytools.plotting.membership`: photometric membership diagnostics.
- :mod:`~mgcs_pytools.plotting.spatial`: differential reddening and spatial maps.
- :mod:`~mgcs_pytools.plotting.voronoi`: Voronoi grids of the decontamination.
- :mod:`~mgcs_pytools.plotting.mcmc`: MCMC traces, corner plots and vector point diagrams.
"""

from .cmd import plot_cmd, plot_reddening_correction, plot_rotated_cmd
from .mcmc import plot_corner, plot_vpd_and_mdist_component, traceplots, univar_norm_pdf
from .membership import (
    plot_decontamination_snapshot,
    plot_membership_histogram,
    plot_membership_overview,
    plot_spatial_membership,
)
from .spatial import plot_reddening_map, plot_spatial_regions, sky_offsets
from .voronoi import (
    plot_cmd_and_vorgrid,
    plot_region_grid,
    plot_voronoi_grid,
    show_cmds_with_voronoi,
)

# Backward-compatible alias
plot_differential_reddening_map = plot_reddening_map

__all__ = [
    "plot_cmd",
    "plot_rotated_cmd",
    "plot_reddening_correction",
    "plot_membership_overview",
    "plot_membership_histogram",
    "plot_decontamination_snapshot",
    "plot_spatial_membership",
    "plot_reddening_map",
    "plot_differential_reddening_map",
    "sky_offsets",
    "plot_spatial_regions",
    "plot_region_grid",
    "plot_voronoi_grid",
    "plot_cmd_and_vorgrid",
    "show_cmds_with_voronoi",
    "traceplots",
    "plot_corner",
    "plot_vpd_and_mdist_component",
    "univar_norm_pdf",
]
