"""Statistical membership: CMD decontamination and differential reddening correction.

The decontamination relies on an adaptive Voronoi (CVT) grid in the colour-magnitude
diagram, combined with a differential reddening correction.
"""

from .config import (
    ColumnMapping,
    FieldSelection,
    PhotometricConfig,
    ReddeningParams,
    ValidationIssue,
)
from .cvt_grid import CVTGrid, cvtGrid
from .dr_correction import (
    DifferentialReddeningResult,
    FiducialLine,
    ROISelector,
    compute_differential_reddening,
    differential_reddening,
    fit_fiducial_line,
    reddening_angle,
    rotate_cmd,
    unrotate_cmd,
)
from .dust import (
    ForegroundExtinction,
    add_dereddened_magnitudes,
    query_irsa,
    query_ned,
    read_extinction_map,
)
from .extinction import NED_PRESETS as NED_EXTINCTION_PRESETS
from .extinction import PRESETS as EXTINCTION_PRESETS
from .extinction import ExtinctionPreset, find_preset
from .field_selection import CatalogSplit, split_catalog
from .membership import (
    GroupGrid,
    PipelineCancelled,
    ProgressReport,
    compute_statistical_membership,
    get_membership,
    spatial_groupby,
)
from .region_tools import get_pts_in_regions, get_regions_count

__all__ = [
    "PhotometricConfig",
    "ColumnMapping",
    "ReddeningParams",
    "FieldSelection",
    "CatalogSplit",
    "split_catalog",
    "ValidationIssue",
    "EXTINCTION_PRESETS",
    "NED_EXTINCTION_PRESETS",
    "ExtinctionPreset",
    "find_preset",
    "ForegroundExtinction",
    "query_irsa",
    "query_ned",
    "read_extinction_map",
    "add_dereddened_magnitudes",
    "compute_statistical_membership",
    "ProgressReport",
    "GroupGrid",
    "PipelineCancelled",
    "spatial_groupby",
    "get_membership",
    "compute_differential_reddening",
    "differential_reddening",
    "DifferentialReddeningResult",
    "ROISelector",
    "rotate_cmd",
    "unrotate_cmd",
    "reddening_angle",
    "fit_fiducial_line",
    "FiducialLine",
    "CVTGrid",
    "cvtGrid",
    "get_regions_count",
    "get_pts_in_regions",
]
