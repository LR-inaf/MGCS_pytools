import importlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure
from shapely import MultiPolygon, Polygon

from mgcs_pytools import plotting
from mgcs_pytools.plotting import (
    plot_cmd,
    plot_cmd_and_vorgrid,
    plot_corner,
    plot_decontamination_snapshot,
    plot_membership_overview,
    plot_reddening_map,
    plot_rotated_cmd,
    plot_spatial_membership,
    plot_voronoi_grid,
    plot_vpd_and_mdist_component,
    traceplots,
    univar_norm_pdf,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def cmd_data():
    rng = np.random.default_rng(42)
    return {
        "bt": rng.uniform(15, 22, 200),
        "vt": rng.uniform(14, 21, 200),
        "bf": rng.uniform(15, 22, 80),
        "vf": rng.uniform(14, 21, 80),
        "p": rng.uniform(0, 1, 200),
        "ra": 150.0 + rng.uniform(-0.02, 0.02, 200),
        "dec": -60.0 + rng.uniform(-0.01, 0.01, 200),
    }


def _two_component_chain(n: int = 50) -> np.ndarray:
    rng = np.random.default_rng(0)
    chain = np.zeros((n, 11))
    chain[:, [0, 1]] = rng.normal(0, 0.1, (n, 2))
    chain[:, [2, 3]] = rng.uniform(0.5, 1.0, (n, 2))
    chain[:, [5, 6]] = rng.normal(2, 0.1, (n, 2))
    chain[:, [7, 8]] = rng.uniform(1.0, 1.5, (n, 2))
    chain[:, 10] = rng.uniform(0.4, 0.6, n)
    return chain


def test_plot_cmd_new_figure_and_given_axes(cmd_data):
    fig = plot_cmd(cmd_data["bt"], cmd_data["vt"])
    assert isinstance(fig, Figure)
    assert fig.axes[0].yaxis_inverted()

    fig2, ax = plt.subplots()
    assert plot_cmd(cmd_data["bt"], cmd_data["vt"], ax=ax, xlabel="c") is fig2
    assert ax.get_xlabel() == "c"


def test_functions_draw_on_a_given_figure_without_creating_pyplot_figures(cmd_data):
    """A GUI owns its figure: nothing must be created through pyplot."""
    plt.close("all")
    d = cmd_data
    draws = [
        lambda f: plot_membership_overview(d["bt"], d["vt"], d["bf"], d["vf"], d["p"], fig=f),
        lambda f: plot_decontamination_snapshot(
            d["bt"], d["vt"], d["bf"], d["vf"], d["p"], 0.5, fig=f
        ),
        lambda f: plot_spatial_membership(d["ra"], d["dec"], d["p"], 0.5, fig=f),
        lambda f: plot_reddening_map(d["ra"], d["dec"], delta_E_B_V=d["p"] - 0.5, ax=f.subplots()),
        lambda f: traceplots(np.random.randn(20, 4, 2), fig=f),
        lambda f: plot_corner(np.random.randn(200, 2), fig=f),
        lambda f: plot_vpd_and_mdist_component(
            d["bt"] - 18, d["vt"] - 17, _two_component_chain(), ncomp=2, fig=f
        ),
    ]
    for draw in draws:
        fig = Figure()
        assert draw(fig) is fig
        assert fig.axes
    assert plt.get_fignums() == []


def test_membership_overview_and_snapshot_share_limits(cmd_data):
    d = cmd_data
    fig = plot_membership_overview(d["bt"], d["vt"], d["bf"], d["vf"], d["p"], xlim=(0, 2))
    cmd_axes = fig.axes[:3]
    assert all(ax.get_xlim() == (0, 2) for ax in cmd_axes)
    fig = plot_decontamination_snapshot(d["bt"], d["vt"], d["bf"], d["vf"], d["p"], 0.5)
    titles = [ax.get_title() for ax in fig.axes]
    n_members = int((d["p"] > 0.5).sum())
    assert f"Members ({n_members})" in titles
    assert all(ax.yaxis_inverted() for ax in fig.axes)


def test_spatial_plots_use_arcsec_offsets_with_east_left(cmd_data):
    d = cmd_data
    fig = plot_reddening_map(d["ra"], d["dec"], delta_E_B_V=d["p"] - 0.3)
    ax = fig.axes[0]
    assert ax.xaxis_inverted()
    assert "arcsec" in ax.get_xlabel()
    # 0.04 deg of RA at Dec = -60 deg span 72 arcsec
    assert 60 < abs(np.diff(ax.get_xlim())[0]) < 90
    # symmetric color scale around zero
    vmin, vmax = ax.collections[0].get_clim()
    assert vmin == pytest.approx(-vmax)
    assert vmax == pytest.approx(np.abs(d["p"] - 0.3).max())

    fig = plot_spatial_membership(d["ra"], d["dec"], d["p"], 0.5, frame="detector")
    assert not fig.axes[0].xaxis_inverted()
    assert "pixel" in fig.axes[0].get_xlabel()


def test_reddening_map_requires_values(cmd_data):
    with pytest.raises(ValueError, match="delta_E_B_V"):
        plot_reddening_map(cmd_data["ra"], cmd_data["dec"])


def test_voronoi_grid_handles_multipolygons():
    square = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    split = MultiPolygon([Polygon([(2, 0), (3, 0), (3, 1)]), Polygon([(4, 0), (5, 0), (5, 1)])])
    fig = plot_voronoi_grid([square, split], [(0, [0, 1, 2]), (1, [3])])
    collection = fig.axes[0].collections[0]
    np.testing.assert_array_equal(collection.get_array(), [3, 1, 1])
    fig = plot_cmd_and_vorgrid(np.array([0.5]), np.array([0.0]), [square], [(0, [0])])
    assert fig.axes[0].yaxis_inverted()


def test_rotated_cmd_with_roi_and_fiducial():
    rng = np.random.default_rng(1)
    abscissa, ordinate = rng.normal(0, 0.1, 300), rng.uniform(0, 1, 300)
    roi = [(-0.3, 0.1), (0.3, 0.1), (0.3, 0.9), (-0.3, 0.9)]
    fig = plot_rotated_cmd(
        abscissa, ordinate, roi=roi, fiducial=lambda y: 0 * y, reference=ordinate > 0.5
    )
    ax = fig.axes[0]
    assert len(ax.patches) == 1
    line = ax.lines[0]
    assert line.get_ydata().min() == pytest.approx(0.1)
    assert line.get_ydata().max() == pytest.approx(0.9)


def test_traceplots_single_parameter_and_validation():
    chain = np.random.randn(30, 5, 3)
    fig = traceplots(chain, useparams=[1], burnin=5)
    assert len(fig.axes) == 1
    with pytest.raises(ValueError, match="labels"):
        traceplots(chain, labels=["a"])
    with pytest.raises(ValueError, match="axes"):
        traceplots(chain, naxes=(1, 1))


def test_univar_norm_pdf():
    x = np.linspace(-3, 3, 101)
    pdf = univar_norm_pdf(x, 0.0, 1.0)
    assert pdf.shape == (101,)
    assert np.isclose(pdf[50], 1.0 / np.sqrt(2 * np.pi))
    assert univar_norm_pdf(x, [0.0, 1.0], 1.0, w=[0.5, 0.5]).shape == (2, 101)
    with pytest.raises(ValueError):
        univar_norm_pdf(x, [0.0, 1.0], [1.0, 1.0, 1.0])


def test_vpd_weights_default_to_the_chain_columns():
    rng = np.random.default_rng(2)
    chain = _two_component_chain()
    x, y = rng.normal(0, 1, 100), rng.normal(0, 1, 100)
    explicit = plot_vpd_and_mdist_component(x, y, chain, ncomp=2, w=chain[:, -1:].T)
    implicit = plot_vpd_and_mdist_component(x, y, chain, ncomp=2)

    def band(fig):
        return fig.axes[1].collections[0].get_paths()[0].vertices

    np.testing.assert_allclose(band(explicit), band(implicit))
    with pytest.raises(ValueError, match="one entry per component"):
        plot_vpd_and_mdist_component(x, y, chain, ncomp=2, component_labels=["a"])


def test_deprecated_utils_plotting_still_works():
    sys.modules.pop("mgcs_pytools.utils.plotting", None)
    with pytest.warns(DeprecationWarning, match="mgcs_pytools.plotting"):
        legacy = importlib.import_module("mgcs_pytools.utils.plotting")
    for name in plotting.__all__:
        assert getattr(legacy, name) is getattr(plotting, name)
    assert legacy.plot_differential_reddening_map is plot_reddening_map


def test_vpd_marginal_limits_and_colorbar_position():
    rng = np.random.default_rng(1)
    x, y = rng.normal(0, 1, 300), rng.normal(0, 1, 300)
    fig = plot_vpd_and_mdist_component(
        x, y, _two_component_chain(), membership=rng.uniform(0, 1, 300), ncomp=2
    )
    ax_vpd, ax_hx, ax_hy = fig.axes[:3]
    low, high = ax_hx.get_ylim()
    assert 1e-3 < high < 1e2 and high / low == pytest.approx(3e4)  # 4 decades above peak/3
    assert ax_hy.get_xlim() == (low, high)
    fig.canvas.draw()
    vpd = ax_vpd.get_window_extent()
    # marginals locked to the diagram: same length as the axes they refer to
    assert ax_hx.get_window_extent().width == pytest.approx(vpd.width, rel=0.01)
    assert ax_hy.get_window_extent().height == pytest.approx(vpd.height, rel=0.01)
    assert ax_vpd.get_aspect() == 1.0
    # small color bar inside the diagram
    colorbar = fig.axes[-1].get_window_extent()
    assert vpd.contains(colorbar.x0, colorbar.y0) and vpd.contains(colorbar.x1, colorbar.y1)
    assert colorbar.width < 0.4 * vpd.width


def test_reddening_correction_shares_the_cmd_axes(cmd_data):
    from mgcs_pytools.plotting import plot_reddening_correction

    d = cmd_data
    fig = plot_reddening_correction(d["bt"], d["vt"], d["bt"] - 0.1, d["vt"] - 0.05, xlim=(0, 2))
    observed, corrected = fig.axes
    assert observed.get_title() == "Observed" and "Corrected" in corrected.get_title()
    assert corrected.get_xlim() == (0, 2) and corrected.yaxis_inverted()
    figure = Figure()
    axes = figure.subplots(1, 3)
    plot_reddening_correction(d["bt"], d["vt"], d["bt"], d["vt"], axes=(axes[1], axes[2]))
    assert axes[0].get_title() == "" and axes[2].get_shared_y_axes().joined(axes[1], axes[2])


def test_vpd_layers_can_be_switched_off():
    from matplotlib.collections import PathCollection
    from matplotlib.patches import Ellipse

    rng = np.random.default_rng(2)
    x, y, p = rng.normal(0, 1, 200), rng.normal(0, 1, 200), rng.uniform(0, 1, 200)
    chain = _two_component_chain()
    fig = plot_vpd_and_mdist_component(x, y, chain, membership=p, ncomp=2, show_contours=True)
    vpd = fig.axes[0]
    assert sum(isinstance(a, Ellipse) for a in vpd.patches) == 6  # 3 levels x 2 components
    only_contours = plot_vpd_and_mdist_component(
        x, y, chain, membership=p, ncomp=2, show_points=False, show_marginals=False,
        show_contours=True,
    )  # fmt: skip
    assert len(only_contours.axes) == 1
    assert not any(isinstance(c, PathCollection) for c in only_contours.axes[0].collections)
    plain = plot_vpd_and_mdist_component(x, y, chain, membership=p, ncomp=2, show_membership=False)
    assert len(plain.axes) == 3  # diagram and marginals, no color bar


def test_spatial_regions_and_region_grid():
    from shapely import Point

    from mgcs_pytools.plotting import plot_region_grid, plot_spatial_regions
    from mgcs_pytools.statistical_membership import GroupGrid

    rng = np.random.default_rng(3)
    inner = Point(0, 0).buffer(10)
    regions = [inner, Point(0, 0).buffer(20).difference(inner)]
    fig = plot_spatial_regions(
        rng.uniform(-20, 20, 300), rng.uniform(-20, 20, 300), regions, highlight=1
    )
    ax = fig.axes[0]
    assert ax.xaxis_inverted() and [t.get_text() for t in ax.texts] == ["1", "2"]
    assert len(ax.patches) == 1  # the highlighted ring, hole included

    cells = [Point(0, 20).buffer(1), Point(1, 20).buffer(1), Point(5, 5).buffer(1)]
    grid = GroupGrid(
        regions=np.array(cells, dtype=object),
        points_in_regions=[(0, [0, 1]), (1, [2])],
        field_counts={0: 1.0, 1: 2.0},
        cmd_points=np.array([[0.0, 20.0], [0.1, 20.1], [1.0, 20.0]]),
    )
    fig = plot_region_grid(grid, field_points=np.array([[0.5, 20.0]]))
    values = fig.axes[0].collections[0].get_array()
    assert values[0] == pytest.approx(0.5) and values[1] == pytest.approx(2.0)
    assert np.ma.getmaskarray(values)[2]  # no target stars: NaN, transparent cell
    assert fig.axes[0].yaxis_inverted()
