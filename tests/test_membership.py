from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from mgcs_pytools.statistical_membership import (
    compute_statistical_membership,
    spatial_groupby,
)
from mgcs_pytools.statistical_membership.membership import get_membership


def test_spatial_groupby():
    np.random.seed(42)
    # mock cluster tight distribution
    df_cluster = pd.DataFrame(
        {"RA": np.random.normal(0, 0.05, 1000), "DEC": np.random.normal(0, 0.05, 1000)}
    )
    # mock field spread
    df_field = pd.DataFrame(
        {
            "RA": np.random.uniform(-0.5, 0.5, 5000),
            "DEC": np.random.uniform(-0.5, 0.5, 5000),
        }
    )

    groups, subfovs, fov = spatial_groupby(
        df_cluster, df_field, racol="RA", deccol="DEC", minstars=100
    )

    assert len(groups) > 0
    assert len(groups) == len(subfovs)
    total_stars = sum([len(g) for g in groups])
    assert total_stars == 1000


def test_get_membership_analytical_and_montecarlo():
    cell_counts = [(1, 10), (2, 5)]
    cell_points = [(1, list(range(10))), (2, list(range(10, 20)))]
    common_regions = [1, 2]

    mem_ana = get_membership(
        cell_counts, cell_points, common_regions, fov_ratio=0.5, method="analytical"
    )
    assert mem_ana.shape == (20, 2)
    # 10 field stars * 0.5 / 10 target stars = 0.5 field equivalent
    # prob = 1.0 - 0.5 = 0.5
    assert np.isclose(mem_ana[0, 1], 0.5)

    mem_mc = get_membership(
        cell_counts,
        cell_points,
        common_regions,
        iter=100,
        fov_ratio=0.5,
        method="montecarlo",
    )
    assert mem_mc.shape == (20, 2)
    assert np.all((mem_mc[:, 1] >= 0.0) & (mem_mc[:, 1] <= 1.0))
    # MC should be roughly around the analytical value
    assert np.abs(np.mean(mem_mc[:10, 1]) - 0.5) < 0.2


def test_compute_statistical_membership():
    np.random.seed(42)
    df_cluster = pd.DataFrame(
        {
            "RA": np.random.normal(0, 0.05, 200),
            "DEC": np.random.normal(0, 0.05, 200),
            "mag1": np.random.uniform(15, 20, 200),
            "mag2": np.random.uniform(14, 19, 200),
            "mag1_err": np.random.uniform(0.01, 0.05, 200),
            "mag2_err": np.random.uniform(0.01, 0.05, 200),
        }
    )
    df_field = pd.DataFrame(
        {
            "RA": np.random.uniform(-0.5, 0.5, 500),
            "DEC": np.random.uniform(-0.5, 0.5, 500),
            "mag1": np.random.uniform(15, 20, 500),
            "mag2": np.random.uniform(14, 19, 500),
        }
    )

    dr_params = {
        "rband1": 3.1,
        "rband2": 2.5,
        "TO_mag": 17.0,
        "TO_color": 1.0,
        "nref": 20,
        "ord_step": 0.5,
    }

    # We patch the dr correction so it converges immediately
    with (
        patch("mgcs_pytools.statistical_membership.membership.differential_reddening") as mock_dr,
        patch("matplotlib.pyplot.pause"),
    ):
        mock_dr.return_value = SimpleNamespace(
            band1=df_cluster["mag1"],
            band2=df_cluster["mag2"],
            delta_ebv=np.zeros(200),
            delta_ebv_estimated=np.zeros(200),
            roi=None,
        )

        try:
            with pytest.warns(DeprecationWarning, match="plot_dred and plot_voronoi"):
                res = compute_statistical_membership(
                    df_cluster,
                    df_field,
                    target_mag_col=["mag1", "mag2"],
                    target_mag_col_error=["mag1_err", "mag2_err"],
                    field_mag_col=["mag1", "mag2"],
                    dr_params=dr_params,
                    parallel_fov=1.0,
                    minstars=50,
                    min_star_per_cell=2,
                    membership_iter=10,
                    plot_voronoi=True,
                )
            assert "membership" in res.columns
            assert "delta_ebv" in res.columns
        except Exception as e:
            pytest.fail(f"compute_statistical_membership raised an exception: {e}")


def test_get_membership_zero_field_stars_in_cell():
    # Region 1 has field stars, Region 2 has 0 field stars (absent from cell_counts)
    cell_counts = [(1, 4)]
    cell_points = [(1, [0, 1, 2, 3]), (2, [4, 5, 6])]
    active_regions = [1, 2]

    mem_ana = get_membership(
        cell_counts, cell_points, active_regions, fov_ratio=0.5, method="analytical"
    )
    assert mem_ana.shape == (7, 2)
    # Stars in region 2 (indices 4, 5, 6) have 0 field stars -> membership must be 1.0
    np.testing.assert_allclose(mem_ana[4:, 1], 1.0)


def test_montecarlo_retention_matches_expected_value():
    from mgcs_pytools.statistical_membership.membership import _montecarlo_retention

    target_counts = np.array([10, 4, 6, 3])
    field_counts = np.array([2.5, 0.3, 7.0, 0.0])
    surv = _montecarlo_retention(target_counts, field_counts, 20000, np.random.default_rng(1))

    # expected survival fraction per cell: 1 - E[min(n', tc)] / tc
    expected = np.array([1 - 2.5 / 10, 1 - 0.3 / 4, 0.0, 1.0])
    cells = np.repeat(np.arange(4), target_counts)
    for c, exp in enumerate(expected):
        np.testing.assert_allclose(surv[cells == c].mean(), exp, atol=0.01)
    # stars within a cell are exchangeable: every star has the same survival rate
    np.testing.assert_allclose(surv[cells == 0], 0.75, atol=0.03)


def test_montecarlo_retention_is_reproducible_and_chunk_independent():
    from mgcs_pytools.statistical_membership.membership import _montecarlo_retention

    tc = np.array([5, 8])
    fc = np.array([1.7, 3.2])
    a = _montecarlo_retention(tc, fc, 300, np.random.default_rng(7))
    b = _montecarlo_retention(tc, fc, 300, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)
    # the number of removed stars per realization never depends on the chunking
    c = _montecarlo_retention(tc, fc, 300, np.random.default_rng(3), max_chunk_elements=13)
    assert np.all((c >= 0) & (c <= 1))
    np.testing.assert_allclose(c[:5].mean(), 1 - 1.7 / 5, atol=0.08)


def test_get_membership_montecarlo_seed_reproducible():
    cell_counts = [(1, 10), (2, 5)]
    cell_points = [(1, list(range(10))), (2, list(range(10, 20)))]
    kwargs = dict(iter=50, fov_ratio=0.5, method="montecarlo")
    a = get_membership(cell_counts, cell_points, [1, 2], rng=42, **kwargs)
    b = get_membership(cell_counts, cell_points, [1, 2], rng=42, **kwargs)
    np.testing.assert_array_equal(a, b)


def test_progress_callback_reports_every_step() -> None:
    from golden_scenarios import SCENARIOS, run_scenario

    from mgcs_pytools.statistical_membership import ProgressReport

    reports: list[ProgressReport] = []
    run_scenario(SCENARIOS[0], progress_callback=reports.append)

    stages = [r.stage for r in reports]
    n_iter = stages.count("iteration")
    n_groups = reports[0].n_groups
    assert n_iter >= 1
    assert stages.count("reddening") == n_iter
    assert stages.count("group") == n_iter * n_groups
    assert reports[-1].stage == "iteration"
    assert reports[-1].membership is not None
    assert reports[0].delta_ebv is not None
    group_ids = [r.group for r in reports if r.stage == "group"][:n_groups]
    assert group_ids == list(range(1, n_groups + 1))

    # internals for the diagnostics: regions, grids and reference stars
    first = reports[0]
    assert first.spatial_regions is not None and len(first.spatial_regions) == n_groups
    assert first.reddening is not None and len(first.reddening.reference_index) > 0
    assert len(first.reddening.abscissa) == 2700
    groups = [r for r in reports if r.stage == "group"][:n_groups]
    assert sum(len(r.group_index) for r in groups if r.group_index is not None) == 2700
    grid, index = groups[0].grid, groups[0].group_index
    assert grid is not None and index is not None and len(grid.cmd_points) == len(index)
    in_cells = sum(len(stars) for _, stars in grid.points_in_regions)
    assert in_cells == len(grid.cmd_points)  # every star of the group is in one cell
    assert all(count >= 0 for count in grid.field_counts.values())
    last = reports[-1]
    assert last.residual is not None and last.color_error is not None and last.color_error > 0


def test_should_stop_cancels_the_pipeline() -> None:
    from golden_scenarios import SCENARIOS, run_scenario

    from mgcs_pytools.statistical_membership import PipelineCancelled

    calls = {"n": 0}

    def stop_after_two_checks() -> bool:
        calls["n"] += 1
        return calls["n"] > 2

    with pytest.raises(PipelineCancelled):
        run_scenario(SCENARIOS[0], should_stop=stop_after_two_checks)
    assert calls["n"] == 3


def test_grid_realizations_average_is_reproducible_and_valid() -> None:
    from golden_scenarios import SCENARIOS, run_scenario

    scenario = SCENARIOS[0]
    a = run_scenario(scenario, grid_realizations=3)
    b = run_scenario(scenario, grid_realizations=3)
    single = run_scenario(scenario)
    p = a["membership"].to_numpy()
    np.testing.assert_array_equal(p, b["membership"].to_numpy())
    assert np.all((p >= 0.0) & (p <= 1.0))
    # averaging over jittered grids changes the per-star values but not the global picture
    assert not np.array_equal(p, single["membership"].to_numpy())
    assert abs(p.mean() - single["membership"].mean()) < 0.05


def test_convergence_uses_estimated_residual_color_shift() -> None:
    from mgcs_pytools.statistical_membership.membership import _residual_color_shift

    params = {"rband1": 0.9, "rband2": 0.6}
    ebv = np.array([0.01, -0.02, 0.03, np.nan])
    # median |dE| = 0.02, color per unit E(B-V) = 3.1 * 0.3
    assert _residual_color_shift(ebv, params) == pytest.approx(0.02 * 3.1 * 0.3)
