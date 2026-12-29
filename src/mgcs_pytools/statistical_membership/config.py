"""Configuration of the photometric membership pipeline.

The dataclasses of this module are the single source of truth for the pipeline settings:
every field carries metadata (label, help text, unit, valid range, documentation anchor)
used to build GUI forms and tooltips, to validate the input and to generate the parameter
reference of the documentation.

Example
-------
>>> config = PhotometricConfig(
...     reddening=ReddeningParams(to_mag=22.0, to_color=1.75, roi=[(1, 0.4), (2, 0.4), (0, 0)]),
...     parallel_fov=0.00205,
... )
>>> [issue.message for issue in config.validate() if issue.severity == "error"]
[]
"""

from __future__ import annotations

import json
from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

from pandas import DataFrame
from shapely import Polygon

Severity = Literal["error", "warning"]

RECOMMENDED_GRID_REALIZATIONS = 10
"""Number of grid realizations of :meth:`PhotometricConfig.recommended`."""

MIN_FIDUCIAL_BINS = 3
"""Below this number of ordinate bins the fiducial line degenerates (warning)."""


def param(
    default: Any = MISSING,
    *,
    label: str,
    help: str,
    unit: str = "",
    minimum: float | None = None,
    maximum: float | None = None,
    choices: tuple[str, ...] | None = None,
    anchor: str = "",
    default_factory: Any = MISSING,
) -> Any:
    """Declare a configuration field with its user-facing metadata.

    Parameters
    ----------
    default : Any, optional
        Default value.
    label : str
        Short label shown in forms.
    help : str
        One or two sentences shown as tooltip and in the parameter reference.
    unit : str, optional
        Physical unit of the value.
    minimum, maximum : float or None, optional
        Inclusive valid range of numeric values.
    choices : tuple of str or None, optional
        Allowed values of a string field.
    anchor : str, optional
        Anchor of the documentation section describing the parameter.
    default_factory : callable, optional
        Factory of the default value (for mutable defaults).

    Returns
    -------
    dataclasses.Field
        The dataclass field.
    """
    metadata = {
        "label": label,
        "help": help,
        "unit": unit,
        "minimum": minimum,
        "maximum": maximum,
        "choices": choices,
        "anchor": anchor,
    }
    if default_factory is not MISSING:
        return field(default_factory=default_factory, metadata=metadata)
    return field(default=default, metadata=metadata)


@dataclass(frozen=True)
class ValidationIssue:
    """A problem found while validating a configuration.

    Attributes
    ----------
    field : str
        Dotted path of the offending field (e.g. ``"reddening.ord_step"``).
    message : str
        Explanation for the user.
    severity : {"error", "warning"}
        Errors prevent running the pipeline, warnings do not.
    """

    field: str
    message: str
    severity: Severity = "error"


@dataclass
class ColumnMapping:
    """Names of the catalog columns used by the pipeline."""

    ra: str = param(
        "RA",
        label="Target X / RA column",
        help="Target column with the first spatial coordinate of the stars (RA in degrees for "
        "sky coordinates).",
        anchor="param-columns",
    )
    dec: str = param(
        "DEC",
        label="Target Y / Dec column",
        help="Target column with the second spatial coordinate of the stars (Dec in degrees "
        "for sky coordinates).",
        anchor="param-columns",
    )
    target_band1: str = param(
        "mag1",
        label="Target band 1",
        help="Target magnitude in band 1 (the bluer band). The CMD shows band 1 against "
        "band 1 - band 2.",
        anchor="param-columns",
    )
    target_band2: str = param(
        "mag2",
        label="Target band 2",
        help="Target magnitude in band 2 (the redder band).",
        anchor="param-columns",
    )
    target_err1: str = param(
        "mag1_err",
        label="Target error band 1",
        help="Photometric error of the target band 1 magnitude. Used by the convergence "
        "criterion of the reddening iterations.",
        anchor="param-columns",
    )
    target_err2: str = param(
        "mag2_err",
        label="Target error band 2",
        help="Photometric error of the target band 2 magnitude.",
        anchor="param-columns",
    )
    field_band1: str = param(
        "mag1",
        label="Field band 1",
        help="Parallel field magnitude in band 1 (same filter as the target band 1).",
        anchor="param-columns",
    )
    field_band2: str = param(
        "mag2",
        label="Field band 2",
        help="Parallel field magnitude in band 2 (same filter as the target band 2).",
        anchor="param-columns",
    )
    field_ra: str = param(
        "",
        label="Field X / RA column",
        help="Parallel field column with the first spatial coordinate of the stars. Empty: the "
        "same name as in the target.",
        anchor="param-columns",
    )
    field_dec: str = param(
        "",
        label="Field Y / Dec column",
        help="Parallel field column with the second spatial coordinate of the stars. Empty: "
        "the same name as in the target.",
        anchor="param-columns",
    )

    def target_columns(self) -> list[str]:
        """Columns required in the target catalog."""
        return [
            self.ra,
            self.dec,
            self.target_band1,
            self.target_band2,
            self.target_err1,
            self.target_err2,
        ]

    def field_columns(self) -> list[str]:
        """Columns required in the parallel field catalog."""
        return [
            self.field_ra or self.ra,
            self.field_dec or self.dec,
            self.field_band1,
            self.field_band2,
        ]


@dataclass
class ReddeningParams:
    """Settings of the differential reddening correction."""

    rband1: float = param(
        0.928,
        label="A(band 1)/A(V)",
        help="Extinction ratio of band 1. The default is ACS/WFC F606W (Casagrande & "
        "VandenBerg 2014, R_V = 3.1); pick a filter preset or type your own value.",
        minimum=0.0,
        maximum=10.0,
        anchor="param-extinction",
    )
    rband2: float = param(
        0.608,
        label="A(band 2)/A(V)",
        help="Extinction ratio of band 2. The default is ACS/WFC F814W (Casagrande & "
        "VandenBerg 2014, R_V = 3.1). Must be smaller than A(band 1)/A(V).",
        minimum=0.0,
        maximum=10.0,
        anchor="param-extinction",
    )
    to_mag: float | None = param(
        None,
        label="Turn-off magnitude",
        help="Band 1 magnitude of the main-sequence turn-off: origin of the rotated CMD.",
        unit="mag",
        anchor="param-turnoff",
    )
    to_color: float | None = param(
        None,
        label="Turn-off color",
        help="Band 1 - band 2 color of the main-sequence turn-off.",
        unit="mag",
        anchor="param-turnoff",
    )
    nref: int = param(
        50,
        label="Reference neighbors",
        help="Number of spatially nearest reference stars whose median offset from the "
        "fiducial line gives the reddening correction of each star (30-100 is typical).",
        minimum=1,
        anchor="param-nref",
    )
    ord_step: float = param(
        0.1,
        label="Fiducial bin size",
        help="Bin size along the rotated ordinate used to compute the running median of "
        "the fiducial line. Use at least 3 bins across the ROI ordinate range.",
        unit="mag",
        minimum=1e-3,
        anchor="param-ord-step",
    )
    threshold_mode: str = param(
        "per_star",
        label="Correction threshold",
        help="From the second iteration only significant corrections are applied. "
        "'per_star': correction larger than N sigma of its own uncertainty (scatter of the "
        "reference neighbors); 'global': larger than N times the spread of all corrections "
        "(original algorithm of the published NGC 6749 run).",
        choices=("per_star", "global"),
        anchor="param-threshold",
    )
    threshold_sigma: float = param(
        2.0,
        label="Threshold (sigma)",
        help="Significance N of the correction threshold.",
        minimum=0.0,
        anchor="param-threshold",
    )
    roi: list[tuple[float, float]] | None = param(
        None,
        label="Region of interest",
        help="Polygon, in the rotated (abscissa, ordinate) CMD, selecting the main-sequence "
        "reference stars. Draw it on the rotated CMD.",
        anchor="param-roi",
    )
    ebv_foreground: float | None = param(
        None,
        label="Foreground E(B-V)",
        help="Mean reddening toward the cluster, from a dust map or from the literature "
        "(optional). It gives the dereddened magnitudes; the membership does not depend on it.",
        unit="mag",
        minimum=0.0,
        maximum=100.0,
        anchor="param-foreground",
    )
    ebv_source: str = param(
        "",
        label="E(B-V) source",
        help="Where the foreground E(B-V) comes from (map, file or reference), kept in the session.",
        anchor="param-foreground",
    )

    def to_dr_params(self) -> dict[str, Any]:
        """Return the ``dr_params`` dictionary expected by the pipeline."""
        return {
            "rband1": self.rband1,
            "rband2": self.rband2,
            "TO_mag": self.to_mag,
            "TO_color": self.to_color,
            "nref": self.nref,
            "ord_step": self.ord_step,
            "threshold_mode": self.threshold_mode,
            "threshold_sigma": self.threshold_sigma,
        }


@dataclass
class FieldSelection:
    """Where the field stars come from.

    With ``mode="parallel"`` they are a separate catalog; otherwise target and field are
    separated by position in the same catalog by
    :func:`~mgcs_pytools.statistical_membership.split_catalog`.
    """

    mode: str = param(
        "parallel",
        label="Field stars",
        help="'parallel': a separate catalog; 'radius': stars of the target catalog in a "
        "ring around the cluster; 'polygon': stars of the target catalog in a polygon.",
        choices=("parallel", "radius", "polygon"),
        anchor="param-field-selection",
    )
    target_radius: float | None = param(
        None,
        label="Target radius",
        help="Stars within this distance from the cluster center are the target ('radius' mode).",
        unit="arcsec",
        minimum=0.0,
        anchor="param-field-selection",
    )
    field_inner: float | None = param(
        None,
        label="Field inner radius",
        help="Inner radius of the field ring ('radius' mode). The stars between the target "
        "radius and this one are not used; a wide gap leaves fewer cluster stars in the field.",
        unit="arcsec",
        minimum=0.0,
        anchor="param-field-selection",
    )
    field_outer: float | None = param(
        None,
        label="Field outer radius",
        help="Outer radius of the field ring ('radius' mode). Leave empty to reach the "
        "edge of the catalog.",
        unit="arcsec",
        minimum=0.0,
        anchor="param-field-selection",
    )
    target_polygon: list[tuple[float, float]] | None = param(
        None,
        label="Target polygon",
        help="Vertices of the target region ('polygon' mode), in the units of the "
        "coordinate columns. It should be convex.",
        anchor="param-field-selection",
    )
    field_polygon: list[tuple[float, float]] | None = param(
        None,
        label="Field polygon",
        help="Vertices of the field region ('polygon' mode), in the units of the "
        "coordinate columns. Any part inside the target polygon is excluded.",
        anchor="param-field-selection",
    )
    tidal_radius: float | None = param(
        None,
        label="Tidal radius",
        help="Tidal radius of the cluster from the literature (optional). It is only used "
        "to warn when the field region is close enough to contain cluster stars.",
        unit="arcsec",
        minimum=0.0,
        anchor="param-field-selection",
    )

    @property
    def is_spatial(self) -> bool:
        """True if the field stars are selected by position in the target catalog."""
        return self.mode != "parallel"

    def validate(self) -> list[ValidationIssue]:
        """Check the selection and return the problems found (empty if valid)."""
        issues = _check_ranges(self, "field_selection.")
        if self.mode == "radius":
            issues += _check_radii(self)
        elif self.mode == "polygon":
            for name in ("target_polygon", "field_polygon"):
                issues += _check_polygon(name, getattr(self, name))
        return issues


@dataclass
class PhotometricConfig:
    """Complete configuration of :func:`compute_statistical_membership`."""

    columns: ColumnMapping = field(default_factory=ColumnMapping)
    reddening: ReddeningParams = field(default_factory=ReddeningParams)
    field_selection: FieldSelection = field(default_factory=FieldSelection)
    parallel_fov: float | None = param(
        None,
        label="Parallel field area",
        help="Sky area covered by the parallel (field) catalog, used to rescale the field "
        "star counts to the area of each target region. It is computed when the field stars "
        "are selected in the target catalog.",
        unit="deg^2",
        minimum=0.0,
        anchor="param-parallel-fov",
    )
    coordinate_frame: str = param(
        "sky",
        label="Coordinate frame",
        help="'sky': RA/Dec in degrees; 'tangent': coordinates already projected on a "
        "tangent plane; 'detector': pixel coordinates. Areas and distances are always "
        "computed on a tangent plane in arcsec.",
        choices=("sky", "tangent", "detector"),
        anchor="param-coordinates",
    )
    coordinate_scale: float = param(
        1.0,
        label="Coordinate scale",
        help="Arcseconds per coordinate unit for the 'tangent' and 'detector' frames "
        "(e.g. 0.04 arcsec/pixel, 60 for arcmin). Ignored for 'sky'.",
        unit="arcsec/unit",
        minimum=1e-9,
        anchor="param-coordinates",
    )
    field_coordinate_frame: str | None = param(
        None,
        label="Field coordinate frame",
        help="Coordinate frame of the parallel field catalog, when it is not that of the "
        "target. Leave empty to use the frame and the scale of the target.",
        choices=("sky", "tangent", "detector"),
        anchor="param-coordinates",
    )
    field_coordinate_scale: float | None = param(
        None,
        label="Field coordinate scale",
        help="Arcseconds per coordinate unit of the parallel field catalog, used with a field "
        "coordinate frame of its own (1 if empty).",
        unit="arcsec/unit",
        minimum=1e-9,
        anchor="param-coordinates",
    )
    center: tuple[float, float] | None = param(
        None,
        label="Cluster center",
        help="Center of the concentric spatial regions, in the units of the coordinate "
        "columns (e.g. RA/Dec of the cluster center from the literature). Leave empty to "
        "use the center of the target catalog footprint.",
        anchor="param-center",
    )
    member_threshold: float = param(
        0.6,
        label="Reference membership threshold",
        help="Only stars with membership above this value are used as reference stars of "
        "the differential reddening correction.",
        minimum=0.0,
        maximum=1.0,
        anchor="param-member-threshold",
    )
    minstars: int = param(
        200,
        label="Field stars per region",
        help="Expected number of parallel-field stars in each concentric spatial region of "
        "the target; sets the size of the regions.",
        minimum=1,
        anchor="param-minstars",
    )
    min_star_per_cell: int = param(
        3,
        label="Stars per Voronoi cell",
        help="Voronoi cells are merged until the median number of target stars per cell "
        "reaches this value (cluster dependent; 3 was used for NGC 6749).",
        minimum=1,
        anchor="param-stars-per-cell",
    )
    membership_method: str = param(
        "montecarlo",
        label="Membership method",
        help="'montecarlo' repeats the random subtraction of field stars and counts how "
        "often each star survives; 'analytical' uses its expected value (no noise).",
        choices=("montecarlo", "analytical"),
        anchor="param-method",
    )
    membership_iter: int = param(
        100,
        label="Monte Carlo realizations",
        help="Number of random subtractions of the Monte Carlo method.",
        minimum=1,
        anchor="param-method",
    )
    which_voronoi: str = param(
        "dilation",
        label="Voronoi grid",
        help="'dilation': one cell per star, merged until the target median is reached; "
        "'wkmeans': cells seeded with weighted k-means.",
        choices=("dilation", "wkmeans"),
        anchor="param-grid",
    )
    do_dilation: bool = param(
        True,
        label="Merge cells",
        help="Merge neighboring Voronoi cells to reach the target stars per cell "
        "(only for the 'dilation' grid).",
        anchor="param-grid",
    )
    max_merge_area_ratio: float | None = param(
        10.0,
        label="Max merge area ratio",
        help="During the cell merging, a cell absorbs only neighbors at most this many "
        "times larger, so that dense sequences are not eroded by the large, almost empty "
        "cells at their edges. It matters more with many stars per cell; values below 10 "
        "degraded NGC 6749 slightly. Leave empty for no limit.",
        minimum=1.0,
        anchor="param-grid",
    )
    grid_realizations: int = param(
        1,
        label="Grid realizations",
        help="Number of Voronoi grids per region, each built after perturbing the target "
        "magnitudes with their errors; the membership is averaged over them. Values "
        "above 1 make the result more stable at a proportional run-time cost.",
        minimum=1,
        anchor="param-grid",
    )
    max_iter: int = param(
        20,
        label="Maximum iterations",
        help="Maximum number of reddening + decontamination iterations. The pipeline "
        "stops earlier when the median correction falls below the photometric error.",
        minimum=1,
        anchor="param-iterations",
    )
    seed: int | None = param(
        None,
        label="Random seed",
        help="Seed of the Monte Carlo random generator. Set it for reproducible results.",
        anchor="param-method",
    )

    @classmethod
    def recommended(cls, **overrides: Any) -> PhotometricConfig:
        """Configuration recommended for interactive use (the GUI defaults).

        Compared with the library defaults it averages the membership over
        ``RECOMMENDED_GRID_REALIZATIONS`` jittered Voronoi grids with the noise-free
        ``"analytical"`` method: more robust per-star memberships, at a run time about
        ten times longer.

        Parameters
        ----------
        **overrides
            Field values that replace the recommended ones.

        Returns
        -------
        PhotometricConfig
            The configuration.
        """
        values: dict[str, Any] = {
            "grid_realizations": RECOMMENDED_GRID_REALIZATIONS,
            "membership_method": "analytical",
        }
        values.update(overrides)
        return cls(**values)

    # ------------------------------------------------------------------ validation
    def validate(self) -> list[ValidationIssue]:
        """Check the configuration and return the problems found (empty if valid)."""
        issues = _check_ranges(self, "")
        issues += _check_ranges(self.reddening, "reddening.")
        issues += self.field_selection.validate()
        issues += _check_required(self)
        issues += _check_reddening(self.reddening)
        return issues

    def validate_catalogs(self, df_target: DataFrame, df_field: DataFrame) -> list[ValidationIssue]:
        """Check that the catalogs contain the configured columns."""
        issues = []
        ra, dec, *_ = self.field_coordinates()
        field_columns = [ra, dec, *self.field_bands()]
        for name, df, cols in (
            ("target", df_target, self.columns.target_columns()),
            ("field", df_field, field_columns),
        ):
            for col in cols:
                if col not in df.columns:
                    issues.append(
                        ValidationIssue(
                            "columns", f"Column '{col}' missing from the {name} catalog."
                        )
                    )
        return issues

    def is_valid(self) -> bool:
        """True if :meth:`validate` reports no errors."""
        return not any(issue.severity == "error" for issue in self.validate())

    def field_bands(self) -> list[str]:
        """Magnitude columns of the field stars (those of the target in the same catalog)."""
        c = self.columns
        if self.field_selection.is_spatial:
            return [c.target_band1, c.target_band2]
        return [c.field_band1, c.field_band2]

    def field_coordinates(self) -> tuple[str, str, str, float]:
        """Position columns, coordinate frame and scale of the field stars.

        They are those of the target when not set, or when the field stars are selected in
        the target catalog.
        """
        c = self.columns
        frame, scale = self.coordinate_frame, self.coordinate_scale
        if self.field_selection.is_spatial:
            return c.ra, c.dec, frame, scale
        if self.field_coordinate_frame is not None:
            frame = self.field_coordinate_frame
            scale = 1.0 if self.field_coordinate_scale is None else self.field_coordinate_scale
        return c.field_ra or c.ra, c.field_dec or c.dec, frame, scale

    # ------------------------------------------------------------------ conversion
    def pipeline_kwargs(self) -> dict[str, Any]:
        """Keyword arguments of :func:`compute_statistical_membership` (without catalogs).

        With a field selected in the target catalog, use the configuration returned by
        :func:`~mgcs_pytools.statistical_membership.split_catalog`, which has its area.

        Raises
        ------
        ValueError
            If the configuration has validation errors.
        """
        errors = [i for i in self.validate() if i.severity == "error"]
        if errors:
            raise ValueError("; ".join(f"{i.field}: {i.message}" for i in errors))
        if self.parallel_fov is None:
            raise ValueError("parallel_fov: run split_catalog to compute the field area.")
        c = self.columns
        field_ra, field_dec, field_frame, field_scale = self.field_coordinates()
        return {
            "target_mag_col": [c.target_band1, c.target_band2],
            "target_mag_col_error": [c.target_err1, c.target_err2],
            "field_mag_col": self.field_bands(),
            "dr_params": self.reddening.to_dr_params(),
            "parallel_fov": self.parallel_fov,
            "member_threshold": self.member_threshold,
            "minstars": self.minstars,
            "racol": c.ra,
            "deccol": c.dec,
            "min_star_per_cell": self.min_star_per_cell,
            "membership_iter": self.membership_iter,
            "roi": self.reddening.roi,
            "which_voronoi": self.which_voronoi,
            "do_dilation": self.do_dilation,
            "membership_method": self.membership_method,
            "max_iter": self.max_iter,
            "rng": self.seed,
            "coordinate_frame": self.coordinate_frame,
            "coordinate_scale": self.coordinate_scale,
            "field_racol": field_ra,
            "field_deccol": field_dec,
            "field_coordinate_frame": field_frame,
            "field_coordinate_scale": field_scale,
            "grid_realizations": self.grid_realizations,
            "max_merge_area_ratio": self.max_merge_area_ratio,
            "center": self.center,
        }

    def to_dict(self) -> dict[str, Any]:
        """Plain (JSON serializable) dictionary of the configuration."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PhotometricConfig:
        """Build a configuration from :meth:`to_dict` output (unknown keys are rejected)."""
        data = dict(data)
        columns = ColumnMapping(**data.pop("columns", {}))
        reddening = dict(data.pop("reddening", {}))
        if reddening.get("roi") is not None:
            reddening["roi"] = _vertices(reddening["roi"])
        selection = dict(data.pop("field_selection", {}))
        for name in ("target_polygon", "field_polygon"):
            if selection.get(name) is not None:
                selection[name] = _vertices(selection[name])
        if data.get("center") is not None:
            data["center"] = (float(data["center"][0]), float(data["center"][1]))
        return cls(
            columns=columns,
            reddening=ReddeningParams(**reddening),
            field_selection=FieldSelection(**selection),
            **data,
        )

    def to_json(self, path: str | Path | None = None) -> str:
        """Serialize to JSON, optionally writing it to ``path``."""
        text = json.dumps(self.to_dict(), indent=2)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_json(cls, source: str | Path) -> PhotometricConfig:
        """Load a configuration from a JSON string or a JSON file path."""
        text = str(source)
        if not text.lstrip().startswith("{"):
            text = Path(source).read_text(encoding="utf-8")
        return cls.from_dict(json.loads(text))


def _vertices(polygon: Any) -> list[tuple[float, float]]:
    """Polygon vertices as tuples of floats (JSON has only lists)."""
    return [(float(x), float(y)) for x, y in polygon]


def _check_radii(selection: FieldSelection) -> list[ValidationIssue]:
    """Radii of the target disc and of the field ring, from the inside out."""
    target, inner, outer = selection.target_radius, selection.field_inner, selection.field_outer
    problems = []
    if target is None or target == 0:
        problems.append(("target_radius", "Target radius is required and must be positive."))
    if inner is None:
        problems.append(("field_inner", "Field inner radius is required."))
    elif target is not None and inner < target:
        problems.append(("field_inner", "The field must start outside the target radius."))
    if inner is not None and outer is not None and outer <= inner:
        problems.append(("field_outer", "Field outer radius must be larger than the inner one."))
    return [ValidationIssue(f"field_selection.{name}", message) for name, message in problems]


def _check_polygon(name: str, vertices: list[tuple[float, float]] | None) -> list[ValidationIssue]:
    """Problems of one polygon of the field selection."""
    label = name.replace("_", " ").capitalize()
    if vertices is None or len(vertices) < 3:
        message = f"{label} needs at least 3 vertices."
    elif not (polygon := Polygon(vertices)).is_valid or polygon.area == 0:
        message = f"{label} is not a valid polygon (self-intersecting or flat)."
    else:
        return []
    return [ValidationIssue(f"field_selection.{name}", message)]


def _check_ranges(obj: Any, prefix: str) -> list[ValidationIssue]:
    """Range and choice checks driven by the field metadata."""
    issues = []
    for f in fields(obj):
        meta, value = f.metadata, getattr(obj, f.name)
        if not meta or value is None or isinstance(value, (bool, list, tuple)):
            continue
        label = meta["label"]
        if meta["choices"] and value not in meta["choices"]:
            allowed = ", ".join(meta["choices"])
            issues.append(ValidationIssue(prefix + f.name, f"{label} must be one of: {allowed}."))
        if isinstance(value, (int, float)):
            if meta["minimum"] is not None and value < meta["minimum"]:
                issues.append(
                    ValidationIssue(prefix + f.name, f"{label} must be >= {meta['minimum']}.")
                )
            if meta["maximum"] is not None and value > meta["maximum"]:
                issues.append(
                    ValidationIssue(prefix + f.name, f"{label} must be <= {meta['maximum']}.")
                )
    return issues


def _check_required(config: PhotometricConfig) -> list[ValidationIssue]:
    """Values without a sensible default that the user must provide."""
    required = [
        ("parallel_fov", config.parallel_fov, "Parallel field area"),
        ("reddening.to_mag", config.reddening.to_mag, "Turn-off magnitude"),
        ("reddening.to_color", config.reddening.to_color, "Turn-off color"),
        ("reddening.roi", config.reddening.roi, "Region of interest"),
    ]
    issues = [
        ValidationIssue(name, f"{label} is required.")
        for name, value, label in required
        if value is None and not (name == "parallel_fov" and config.field_selection.is_spatial)
    ]
    if config.parallel_fov == 0:
        issues.append(ValidationIssue("parallel_fov", "Parallel field area must be positive."))
    return issues


def _check_reddening(params: ReddeningParams) -> list[ValidationIssue]:
    """Scientific consistency of the reddening settings."""
    issues = []
    if params.rband1 <= params.rband2:
        issues.append(
            ValidationIssue(
                "reddening.rband2",
                "A(band 1)/A(V) must be larger than A(band 2)/A(V): band 1 must be the bluer band.",
            )
        )
    if params.roi is None:
        return issues
    if len(params.roi) < 3:
        return issues + [
            ValidationIssue("reddening.roi", "The region of interest needs at least 3 vertices.")
        ]
    polygon = Polygon(params.roi)
    if not polygon.is_valid or polygon.area == 0:
        return issues + [
            ValidationIssue(
                "reddening.roi",
                "The region of interest is not a valid polygon (self-intersecting or flat).",
            )
        ]
    _, ymin, _, ymax = polygon.bounds
    span = ymax - ymin
    # same rounding as fit_fiducial_line (the ROI span is an upper limit of the star span)
    n_bins = max(1, int(round(span / params.ord_step))) if params.ord_step > 0 else 0
    if n_bins < MIN_FIDUCIAL_BINS:
        issues.append(
            ValidationIssue(
                "reddening.ord_step",
                f"Only {n_bins} fiducial bin(s) fit in the ROI ordinate range ({span:.2f} mag): "
                "the fiducial line becomes almost straight and the reddening correction "
                f"degrades. Use ord_step <= {span / MIN_FIDUCIAL_BINS:.3f}.",
                severity="warning",
            )
        )
    return issues


# ---------------------------------------------------------------------- documentation
PARAMETER_SECTIONS: dict[str, tuple[str, str]] = {
    "param-columns": (
        "Catalog columns",
        "Which catalog columns hold positions, magnitudes and errors.",
    ),
    "param-coordinates": (
        "Coordinate frame",
        "How the position columns are interpreted. Areas and distances are always computed "
        "on a tangent plane in arcseconds.",
    ),
    "param-extinction": (
        "Extinction ratios",
        "A(band)/A(V) of the two filters, for R_V = 3.1. They set the direction of the "
        "reddening vector; their ratio matters most. The GUI offers presets for the HST "
        "filters, from Casagrande & VandenBerg (2014) and Sirianni et al. (2005) or, as in "
        "NED, from Schlafly & Finkbeiner (2011): take both bands from the same set.",
    ),
    "param-foreground": (
        "Foreground extinction",
        "Total E(B-V) toward the cluster, used with R_V = 3.1 to compute the dereddened "
        "magnitudes. The pipeline itself needs only the differential reddening.",
    ),
    "param-turnoff": (
        "Turn-off",
        "Origin of the rotated CMD in which the reddening vector is horizontal.",
    ),
    "param-roi": (
        "Region of interest",
        "Main-sequence region of the rotated CMD whose likely members are the reference "
        "stars of the differential reddening correction.",
    ),
    "param-nref": (
        "Reference neighbors",
        "Each star is corrected with the median offset, from the fiducial line, of its "
        "nearest reference stars on the sky.",
    ),
    "param-ord-step": (
        "Fiducial line",
        "The fiducial line is the running median of the reference stars along the rotated "
        "ordinate, interpolated with a cubic spline.",
    ),
    "param-threshold": (
        "Correction threshold",
        "From the second iteration on, only significant corrections are applied, so that "
        "photometric noise is not 'corrected'.",
    ),
    "param-member-threshold": (
        "Reference membership threshold",
        "Only likely members are used as reference stars of the reddening correction.",
    ),
    "param-field-selection": (
        "Field stars",
        "Where the field stars come from: a parallel catalog, or a region of the target "
        "catalog far from the cluster. In the second case the area of the field is computed "
        "from the region and the catalog footprint.",
    ),
    "param-parallel-fov": (
        "Parallel field area",
        "Used to rescale the parallel-field star counts to the area of each target region.",
    ),
    "param-minstars": (
        "Spatial regions",
        "The target is divided into concentric regions, each expected to contain this many "
        "parallel-field stars.",
    ),
    "param-center": (
        "Cluster center",
        "Center of the concentric regions.",
    ),
    "param-stars-per-cell": (
        "Voronoi cells",
        "Size of the CMD cells in which the field stars are subtracted.",
    ),
    "param-grid": (
        "Voronoi grid",
        "How the CMD cells are built and merged.",
    ),
    "param-method": (
        "Membership method",
        "How the membership probability is computed from the cell counts.",
    ),
    "param-iterations": (
        "Iterations",
        "Reddening correction and decontamination are repeated until the reddening converges.",
    ),
}
"""Documentation sections of the parameters, by anchor: (title, introduction)."""


def _config_fields() -> list[tuple[str, Any, Any]]:
    """``(dotted name, field, library default)`` of every documented field."""
    out = []
    for prefix, cls in (
        ("columns.", ColumnMapping),
        ("reddening.", ReddeningParams),
        ("field_selection.", FieldSelection),
        ("", PhotometricConfig),
    ):
        for f in fields(cls):
            if f.metadata:
                default = f.default if f.default is not MISSING else None
                out.append((prefix + f.name, f, default))
    return out


def _format_value(value: Any) -> str:
    return "not set" if value is None else f"``{value!r}``"


def parameter_reference_rst() -> str:
    """reStructuredText reference of every parameter, grouped by documentation anchor.

    The same help texts are used by the GUI tooltips; each section has the anchor of the
    "?" buttons of the GUI.
    """
    recommended = PhotometricConfig.recommended()
    lines: list[str] = []
    entries = _config_fields()
    for anchor, (title, intro) in PARAMETER_SECTIONS.items():
        lines += [f".. _{anchor}:", "", title, "-" * len(title), "", intro, ""]
        for name, f, default in entries:
            meta = f.metadata
            if meta["anchor"] != anchor:
                continue
            gui_default = recommended
            for part in name.split("."):
                gui_default = getattr(gui_default, part)
            details = [f"Default: {_format_value(default)}"]
            if gui_default != default:
                details.append(f"GUI default: {_format_value(gui_default)}")
            if meta["unit"]:
                details.append(f"unit: {meta['unit']}")
            if meta["choices"]:
                details.append("choices: " + ", ".join(f"``{c}``" for c in meta["choices"]))
            limits = [meta["minimum"], meta["maximum"]]
            if any(v is not None for v in limits):
                lo = "" if limits[0] is None else f"{limits[0]:g} <= "
                hi = "" if limits[1] is None else f" <= {limits[1]:g}"
                details.append(f"range: ``{lo}value{hi}``")
            lines += [
                f"**{meta['label']}** (``{name}``)",
                f"   {meta['help']}",
                "",
                f"   {'; '.join(details)}.",
                "",
            ]
    return "\n".join(lines)
