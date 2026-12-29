"""Target and field stars selected by position in a single catalog."""

import numpy as np
import pandas as pd
import pytest
from golden_scenarios import (
    DEC0,
    PARALLEL_SIDE_DEG,
    RA0,
    RBAND1,
    RBAND2,
    ROI,
    TO_COLOR,
    TO_MAG,
    make_catalogs,
)

from mgcs_pytools.statistical_membership import (
    CatalogSplit,
    ColumnMapping,
    FieldSelection,
    PhotometricConfig,
    ReddeningParams,
    compute_statistical_membership,
    split_catalog,
)

ARCSEC2_PER_DEG2 = 3600.0**2


def _config(selection: FieldSelection, **overrides) -> PhotometricConfig:
    values = {
        "columns": ColumnMapping(ra="x", dec="y"),
        "coordinate_frame": "tangent",
        "center": (0.0, 0.0),
        "minstars": 1,
        "field_selection": selection,
    }
    return PhotometricConfig(**{**values, **overrides})


def _stars(x, y) -> pd.DataFrame:
    return pd.DataFrame({"x": np.asarray(x, dtype=float), "y": np.asarray(y, dtype=float)})


def _lattice(half: float = 100.0, step: float = 2.0) -> pd.DataFrame:
    """Evenly spaced stars covering a square of side ``2 * half`` arcsec."""
    side = np.arange(-half, half + step / 2, step)
    x, y = np.meshgrid(side, side)
    return _stars(x.ravel(), y.ravel())


def _area(split: CatalogSplit) -> float:
    return split.field_area * ARCSEC2_PER_DEG2


def test_radius_mode_assigns_each_star_by_its_distance() -> None:
    # three target stars, one in the guard ring, three in the field ring, one beyond it
    stars = _stars([0, 9, 0, 15, 25, -25, 0, 45], [0, 0, -9, 0, 0, 0, 25, 0])
    selection = FieldSelection("radius", target_radius=10, field_inner=20, field_outer=40)
    split = split_catalog(stars, _config(selection))
    assert split.target.index.tolist() == [0, 1, 2]
    assert split.field.index.tolist() == [4, 5, 6]


def test_field_area_excludes_the_target_hole() -> None:
    selection = FieldSelection("radius", target_radius=40, field_inner=50)
    split = split_catalog(_lattice(), _config(selection))
    assert _area(split) == pytest.approx(200**2 - np.pi * 50**2, rel=0.01)


def test_field_area_is_clipped_to_the_catalog_footprint() -> None:
    selection = FieldSelection("radius", target_radius=40, field_inner=90, field_outer=120)
    split = split_catalog(_lattice(), _config(selection))
    # part of the disc of radius 120 outside a side of the square: circular segment
    segment = 120**2 * np.arccos(100 / 120) - 100 * np.sqrt(120**2 - 100**2)
    expected = np.pi * 120**2 - 4 * segment - np.pi * 90**2
    assert _area(split) == pytest.approx(expected, rel=0.01)


def test_field_area_excludes_a_gap_without_stars() -> None:
    stars = _lattice()
    stars = stars[(stars.x <= 60) | (stars.x >= 90)]  # 30 x 200 arcsec without data
    selection = FieldSelection("radius", target_radius=40, field_inner=50)
    split = split_catalog(stars, _config(selection))
    assert _area(split) == pytest.approx(200**2 - np.pi * 50**2 - 30 * 200, rel=0.02)


@pytest.mark.parametrize("n_stars", [150, 3000])
def test_random_voids_are_not_taken_for_gaps(n_stars: int) -> None:
    rng = np.random.default_rng(3)
    corners = _stars([-100, -100, 100, 100], [-100, 100, -100, 100])
    stars = _stars(rng.uniform(-100, 100, n_stars), rng.uniform(-100, 100, n_stars))
    stars = pd.concat([stars, corners], ignore_index=True)
    selection = FieldSelection("radius", target_radius=40, field_inner=50)
    split = split_catalog(stars, _config(selection))
    assert _area(split) == pytest.approx(200**2 - np.pi * 50**2, rel=0.01)


def test_polygon_mode_uses_catalog_coordinates_on_the_sky() -> None:
    """At Dec = 60 deg and across RA = 0, the area includes cos(Dec) = 0.5."""
    ra, dec = np.meshgrid(np.linspace(-0.1, 0.1, 101), np.linspace(59.95, 60.05, 101))
    stars = _stars(ra.ravel() % 360, dec.ravel())
    selection = FieldSelection(
        "polygon",
        target_polygon=[(359.901, 59.951), (359.979, 59.951), (359.979, 60.049), (359.901, 60.049)],
        field_polygon=[(0.021, 59.951), (0.079, 59.951), (0.079, 60.049), (0.021, 60.049)],
    )
    split = split_catalog(stars, _config(selection, coordinate_frame="sky", center=None))
    assert split.target.x.between(359.9, 359.98).all()
    assert split.field.x.between(0.02, 0.08).all()
    assert split.field_area == pytest.approx(0.058 * 0.098 * 0.5, rel=0.01)


def test_stars_in_both_polygons_belong_to_the_target_only() -> None:
    selection = FieldSelection(
        "polygon",
        target_polygon=[(-51, -51), (1, -51), (1, 51), (-51, 51)],
        field_polygon=[(-31, -51), (51, -51), (51, 51), (-31, 51)],
    )
    split = split_catalog(_lattice(), _config(selection))
    assert not set(split.target.index) & set(split.field.index)
    assert split.field.x.min() > 1
    assert _area(split) == pytest.approx(50 * 102, rel=0.01)


def test_stars_without_position_are_in_neither_catalog() -> None:
    stars = _lattice()
    stars.loc[len(stars)] = [np.nan, 0.0]
    selection = FieldSelection("radius", target_radius=40, field_inner=50)
    split = split_catalog(stars, _config(selection, center=None))
    assert split.target.x.notna().all() and split.field.x.notna().all()
    assert len(split.field) > 0


def test_split_needs_stars_in_both_regions() -> None:
    with pytest.raises(ValueError, match="field"):
        selection = FieldSelection("radius", target_radius=40, field_inner=500)
        split_catalog(_lattice(), _config(selection))
    with pytest.raises(ValueError, match="target"):
        selection = FieldSelection("radius", target_radius=5, field_inner=500)
        split_catalog(_lattice(), _config(selection, center=(300.0, 0.0)))


def test_split_is_not_available_with_a_parallel_catalog() -> None:
    with pytest.raises(ValueError, match="parallel"):
        split_catalog(_lattice(), _config(FieldSelection()))


SQUARE = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
BOW_TIE = [(0.0, 0.0), (1.0, 1.0), (1.0, 0.0), (0.0, 1.0)]


@pytest.mark.parametrize(
    ("selection", "bad_field"),
    [
        (FieldSelection("annulus"), "mode"),
        (FieldSelection("radius", field_inner=50), "target_radius"),
        (FieldSelection("radius", target_radius=50), "field_inner"),
        (FieldSelection("radius", target_radius=50, field_inner=40), "field_inner"),
        (
            FieldSelection("radius", target_radius=50, field_inner=60, field_outer=60),
            "field_outer",
        ),
        (FieldSelection("polygon", target_polygon=SQUARE), "field_polygon"),
        (
            FieldSelection("polygon", target_polygon=SQUARE[:2], field_polygon=SQUARE),
            "target_polygon",
        ),
        (FieldSelection("polygon", target_polygon=SQUARE, field_polygon=BOW_TIE), "field_polygon"),
    ],
)
def test_inconsistent_selections_are_errors(selection: FieldSelection, bad_field: str) -> None:
    config = _config(selection)
    errors = {i.field for i in config.validate() if i.severity == "error"}
    assert f"field_selection.{bad_field}" in errors
    with pytest.raises(ValueError, match=bad_field):
        split_catalog(_lattice(), config)


def _warnings(split: CatalogSplit) -> set[str]:
    assert all(i.severity == "warning" for i in split.issues)
    return {i.field for i in split.issues}


def test_warning_when_the_field_has_too_few_stars() -> None:
    selection = FieldSelection("radius", target_radius=40, field_inner=95, field_outer=99)
    assert _warnings(split_catalog(_lattice(), _config(selection))) == set()
    split = split_catalog(_lattice(), _config(selection, minstars=100_000))
    assert _warnings(split) == {"minstars"}


def test_warning_when_the_field_is_inside_the_tidal_radius() -> None:
    outside = FieldSelection("radius", target_radius=40, field_inner=50, tidal_radius=45)
    assert _warnings(split_catalog(_lattice(), _config(outside))) == set()
    inside = FieldSelection("radius", target_radius=40, field_inner=50, tidal_radius=70)
    assert _warnings(split_catalog(_lattice(), _config(inside))) == {"field_selection.tidal_radius"}


def test_warning_for_a_concave_target_polygon() -> None:
    """The pipeline takes the convex hull of the target stars as the target area."""
    notched = [(-90.0, -90.0), (-10.0, -90.0), (-50.0, 0.0), (-10.0, 90.0), (-90.0, 90.0)]
    field = [(10.0, -90.0), (90.0, -90.0), (90.0, 90.0), (10.0, 90.0)]
    selection = FieldSelection("polygon", target_polygon=notched, field_polygon=field)
    split = split_catalog(_lattice(), _config(selection))
    assert _warnings(split) == {"field_selection.target_polygon"}


def _pipeline_config(selection: FieldSelection) -> PhotometricConfig:
    return PhotometricConfig(
        # field_band* are left at names that do not exist in the catalog
        columns=ColumnMapping(ra="ra", dec="dec", field_band1="none", field_band2="none"),
        reddening=ReddeningParams(
            rband1=RBAND1,
            rband2=RBAND2,
            to_mag=TO_MAG,
            to_color=TO_COLOR,
            nref=20,
            roi=[(float(x), float(y)) for x, y in ROI],
        ),
        membership_method="analytical",
        max_iter=6,
        field_selection=selection,
    )


def test_spatial_config_is_valid_without_a_field_area_but_needs_the_split() -> None:
    config = _pipeline_config(FieldSelection("radius", target_radius=60, field_inner=80))
    assert config.is_valid()
    with pytest.raises(ValueError, match="split_catalog"):
        config.pipeline_kwargs()


def _compact_cluster() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic catalogs with all the members within 80 arcsec from the center."""
    stars, parallel = make_catalogs(12345)
    for col, center in (("ra", RA0), ("dec", DEC0)):
        member = stars["is_member"]
        stars.loc[member, col] = center + 0.5 * (stars.loc[member, col] - center)
    return stars, parallel


def test_field_from_the_same_catalog_matches_a_parallel_field() -> None:
    stars, parallel = _compact_cluster()
    config = _pipeline_config(FieldSelection("radius", target_radius=80, field_inner=85))
    config.center = (RA0, DEC0)
    split = split_catalog(stars, config)
    target = split.target.drop(columns="is_member")
    result = compute_statistical_membership(target, split.field, **split.config.pipeline_kwargs())

    reference = _pipeline_config(FieldSelection())
    reference.columns.field_band1, reference.columns.field_band2 = "mag1", "mag2"
    reference.parallel_fov, reference.center = PARALLEL_SIDE_DEG**2, (RA0, DEC0)
    expected = compute_statistical_membership(target, parallel, **reference.pipeline_kwargs())

    is_member = split.target["is_member"]
    for stars_of_a_kind in (is_member, ~is_member):
        assert result.loc[stars_of_a_kind, "membership"].mean() == pytest.approx(
            expected.loc[stars_of_a_kind, "membership"].mean(), abs=0.05
        )
    # as many stars are subtracted as there are contaminants
    assert (1 - result["membership"]).sum() == pytest.approx((~is_member).sum(), rel=0.15)


def test_split_does_not_change_its_input() -> None:
    stars = _lattice()
    config = _config(FieldSelection("radius", target_radius=40, field_inner=50), center=None)
    split = split_catalog(stars, config)
    assert config.parallel_fov is None and config.center is None
    assert split.config.parallel_fov == split.field_area
    assert split.config.center == pytest.approx((0.0, 0.0))  # regions concentric with the split
    split.target["x"] = -1.0
    assert stars.equals(_lattice())


def test_selection_survives_the_json_roundtrip() -> None:
    selection = FieldSelection(
        "polygon", target_polygon=SQUARE, field_polygon=[(x + 2, y) for x, y in SQUARE]
    )
    config = _config(selection)
    assert PhotometricConfig.from_json(config.to_json()) == config
    old = config.to_dict()
    del old["field_selection"]  # configurations saved by 0.4.0b1
    assert PhotometricConfig.from_dict(old).field_selection == FieldSelection()
