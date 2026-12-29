"""Field catalogs with their own position columns, coordinate frame and scale."""

import json

import numpy as np
import pandas as pd
import pytest
from golden_scenarios import PARALLEL_SIDE_DEG, ROI, TO_COLOR, TO_MAG, make_catalogs

from mgcs_pytools.statistical_membership import (
    ColumnMapping,
    FieldSelection,
    PhotometricConfig,
    ReddeningParams,
    compute_statistical_membership,
    spatial_groupby,
)
from mgcs_pytools.statistical_membership.membership import project_catalog

COLUMNS = ColumnMapping(
    ra="ra", dec="dec", target_band1="mag1", target_band2="mag2",
    target_err1="mag1_err", target_err2="mag2_err", field_band1="mag1", field_band2="mag2",
)  # fmt: skip


def _config(**overrides: object) -> PhotometricConfig:
    config = PhotometricConfig(
        parallel_fov=PARALLEL_SIDE_DEG**2, max_iter=2, seed=1, membership_method="analytical",
        reddening=ReddeningParams(
            to_mag=TO_MAG, to_color=TO_COLOR, nref=20, roi=[tuple(v) for v in ROI.tolist()]
        ),
    )  # fmt: skip
    config.columns = COLUMNS
    for name, value in overrides.items():
        setattr(config, name, value)
    return config


def _in_pixels(field: pd.DataFrame) -> pd.DataFrame:
    """The same field stars with positions in pixels of 0.05 arcsec."""
    xi, eta = project_catalog(field, "ra", "dec", "sky", 1.0)
    return field.drop(columns=["ra", "dec"]).assign(XPIX=xi / 0.05 + 2000, YPIX=eta / 0.05 + 2000)


def _pixel_config() -> PhotometricConfig:
    columns = ColumnMapping(**{**vars(COLUMNS), "field_ra": "XPIX", "field_dec": "YPIX"})
    return _config(columns=columns, field_coordinate_frame="detector", field_coordinate_scale=0.05)


def test_field_density_uses_the_coordinates_of_the_field() -> None:
    target, field = make_catalogs(12345)
    groups, _, _ = spatial_groupby(target, field, "ra", "dec", minstars=100)
    same, _, _ = spatial_groupby(
        target, _in_pixels(field), "ra", "dec", minstars=100,
        field_racol="XPIX", field_deccol="YPIX",
        field_coordinate_frame="detector", field_coordinate_scale=0.05,
    )  # fmt: skip
    assert len(groups) > 1
    assert [len(g) for g in same] == [len(g) for g in groups]


def test_pipeline_accepts_a_field_with_other_columns() -> None:
    target, field = make_catalogs(12345)
    pixels, config = _in_pixels(field), _pixel_config()
    assert config.validate_catalogs(target, pixels) == []
    expected = compute_statistical_membership(target, field, **_config().pipeline_kwargs())
    result = compute_statistical_membership(target, pixels, **config.pipeline_kwargs())
    np.testing.assert_array_equal(result["membership"], expected["membership"])


def test_field_uses_the_settings_of_the_target_by_default() -> None:
    config = _config(coordinate_frame="detector", coordinate_scale=0.04)
    assert config.field_coordinates() == ("ra", "dec", "detector", 0.04)
    assert COLUMNS.field_columns() == ["ra", "dec", "mag1", "mag2"]
    config = _pixel_config()
    assert config.field_coordinates() == ("XPIX", "YPIX", "detector", 0.05)
    # a frame of its own does not take the scale of the target
    config = _config(coordinate_scale=0.04, field_coordinate_frame="tangent")
    assert config.field_coordinates() == ("ra", "dec", "tangent", 1.0)
    # field stars of the target catalog have its coordinates
    config = _pixel_config()
    config.field_selection = FieldSelection("radius", target_radius=60, field_inner=90)
    assert config.field_coordinates() == ("ra", "dec", "sky", 1.0)


def test_missing_field_columns_are_reported() -> None:
    target, field = make_catalogs(12345)
    (first, second) = _pixel_config().validate_catalogs(target, field)
    assert "'XPIX' missing from the field catalog" in first.message
    assert "'YPIX' missing from the field catalog" in second.message
    config = _config(field_coordinate_frame="galactic")
    assert [i.field for i in config.validate()] == ["field_coordinate_frame"]


def test_configurations_without_field_coordinates_still_load() -> None:
    data = json.loads(_config().to_json())
    del data["field_coordinate_frame"], data["field_coordinate_scale"]
    del data["columns"]["field_ra"], data["columns"]["field_dec"]
    assert PhotometricConfig.from_dict(data) == _config()
    assert PhotometricConfig.from_json(_pixel_config().to_json()) == _pixel_config()


@pytest.mark.parametrize("scale", [0.0, -1.0])
def test_field_scale_must_be_positive(scale: float) -> None:
    config = _config(field_coordinate_frame="detector", field_coordinate_scale=scale)
    assert [i.field for i in config.validate()] == ["field_coordinate_scale"]
