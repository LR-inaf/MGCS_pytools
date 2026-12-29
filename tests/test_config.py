from dataclasses import fields

import numpy as np
import pytest
from golden_scenarios import (
    PARALLEL_SIDE_DEG,
    RBAND1,
    RBAND2,
    ROI,
    SCENARIOS,
    TO_COLOR,
    TO_MAG,
    make_catalogs,
    run_scenario,
)

from mgcs_pytools.statistical_membership import (
    ColumnMapping,
    FieldSelection,
    PhotometricConfig,
    ReddeningParams,
    compute_statistical_membership,
)


def _valid_config() -> PhotometricConfig:
    return PhotometricConfig(
        columns=ColumnMapping(ra="ra", dec="dec"),
        reddening=ReddeningParams(
            rband1=RBAND1,
            rband2=RBAND2,
            to_mag=TO_MAG,
            to_color=TO_COLOR,
            nref=20,
            ord_step=0.1,
            roi=[tuple(v) for v in ROI],
        ),
        parallel_fov=PARALLEL_SIDE_DEG**2,
    )


def test_defaults_match_the_paper_run() -> None:
    config = PhotometricConfig()
    assert config.min_star_per_cell == 3
    assert config.membership_iter == 100
    assert config.member_threshold == 0.6
    assert config.membership_method == "montecarlo"


def test_every_field_has_label_and_help() -> None:
    for obj in (PhotometricConfig(), ColumnMapping(), ReddeningParams(), FieldSelection()):
        for f in fields(obj):
            if f.name in ("columns", "reddening", "field_selection"):
                continue
            assert f.metadata["label"], f.name
            assert len(f.metadata["help"]) > 20, f.name


def test_default_config_reports_missing_required_values() -> None:
    errors = {i.field for i in PhotometricConfig().validate() if i.severity == "error"}
    assert errors == {"parallel_fov", "reddening.to_mag", "reddening.to_color", "reddening.roi"}


def test_valid_config_has_no_errors() -> None:
    config = _valid_config()
    assert config.is_valid()
    assert config.validate() == []


@pytest.mark.parametrize(
    ("change", "bad_field"),
    [
        ({"member_threshold": 1.5}, "member_threshold"),
        ({"membership_method": "bayesian"}, "membership_method"),
        ({"membership_iter": 0}, "membership_iter"),
        ({"parallel_fov": -1.0}, "parallel_fov"),
        ({"coordinate_frame": "galactic"}, "coordinate_frame"),
        ({"coordinate_scale": 0.0}, "coordinate_scale"),
        ({"max_merge_area_ratio": 0.5}, "max_merge_area_ratio"),
    ],
)
def test_out_of_range_values_are_errors(change: dict, bad_field: str) -> None:
    config = _valid_config()
    for key, value in change.items():
        setattr(config, key, value)
    assert bad_field in {i.field for i in config.validate() if i.severity == "error"}


def test_reddening_consistency_checks() -> None:
    config = _valid_config()
    config.reddening.rband2 = config.reddening.rband1
    assert "reddening.rband2" in {i.field for i in config.validate()}

    config = _valid_config()
    config.reddening.roi = [(0, 0), (1, 1), (0, 1), (1, 0)]  # self-intersecting
    assert "reddening.roi" in {i.field for i in config.validate()}


def test_coarse_fiducial_bins_give_a_warning() -> None:
    config = _valid_config()
    config.reddening.ord_step = 0.2  # ROI ordinate span is 0.37 mag -> 2 bins
    issues = [i for i in config.validate() if i.field == "reddening.ord_step"]
    assert len(issues) == 1 and issues[0].severity == "warning"
    assert config.is_valid()


def test_json_roundtrip(tmp_path) -> None:
    config = _valid_config()
    config.seed = 7
    config.center = (150.001, 2.0005)
    path = tmp_path / "config.json"
    config.to_json(path)
    assert PhotometricConfig.from_json(path) == config
    assert PhotometricConfig.from_json(config.to_json()) == config


def test_invalid_config_cannot_produce_pipeline_kwargs() -> None:
    with pytest.raises(ValueError, match="parallel_fov"):
        PhotometricConfig().pipeline_kwargs()


def test_validate_catalogs_reports_missing_columns() -> None:
    df_target, df_field = make_catalogs(1)
    config = _valid_config()
    assert config.validate_catalogs(df_target, df_field) == []
    config.columns.field_band1 = "F606W"
    issues = config.validate_catalogs(df_target, df_field)
    assert [i.message for i in issues] == ["Column 'F606W' missing from the field catalog."]


def test_pipeline_kwargs_reproduce_the_golden_scenario() -> None:
    scenario = SCENARIOS[0]  # analytical, deterministic
    config = _valid_config()
    config.membership_method = scenario.method
    config.membership_iter = scenario.membership_iter
    config.max_iter = scenario.max_iter
    df_target, df_field = make_catalogs(scenario.seed)

    out = compute_statistical_membership(
        df_target.drop(columns="is_member"), df_field, **config.pipeline_kwargs()
    )
    expected = run_scenario(scenario)
    np.testing.assert_array_equal(out["membership"].to_numpy(), expected["membership"].to_numpy())


def test_recommended_config_for_the_gui() -> None:
    config = PhotometricConfig.recommended(parallel_fov=0.01)
    assert config.grid_realizations == 10
    assert config.membership_method == "analytical"
    assert config.parallel_fov == 0.01
    # library defaults are untouched
    assert PhotometricConfig().grid_realizations == 1
    assert PhotometricConfig().membership_method == "montecarlo"


def test_threshold_settings_reach_dr_params() -> None:
    config = _valid_config()
    assert config.reddening.threshold_mode == "per_star"
    config.reddening.threshold_mode = "global"
    config.reddening.threshold_sigma = 3.0
    dr = config.pipeline_kwargs()["dr_params"]
    assert dr["threshold_mode"] == "global" and dr["threshold_sigma"] == 3.0
    config.reddening.threshold_mode = "median"
    assert "reddening.threshold_mode" in {i.field for i in config.validate()}
