import numpy as np

from mgcs_pytools.statistical_membership.cvt_grid import (
    CVTGrid,
    _centroid_region,
    generate_centroids,
    generate_weights,
)


def test_centroid_region_square():
    # Square [0, 2] x [0, 2]
    vertices = np.array(
        [
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 2.0],
            [0.0, 2.0],
            [0.0, 0.0],
        ]
    )
    c = _centroid_region(vertices)
    np.testing.assert_allclose(c, [[1.0, 1.0]], atol=1e-6)


def test_centroid_region_triangle():
    # Triangle (0,0), (3,0), (0,3) -> centroid should be (1, 1)
    vertices = np.array(
        [
            [0.0, 0.0],
            [3.0, 0.0],
            [0.0, 3.0],
            [0.0, 0.0],
        ]
    )
    c = _centroid_region(vertices)
    np.testing.assert_allclose(c, [[1.0, 1.0]], atol=1e-6)


def test_cvt_grid_dilation():
    np.random.seed(42)
    points = np.random.uniform(0, 10, size=(50, 2))

    grid_obj = CVTGrid(points, which="dilation", iter=2, dilate=False)
    assert len(grid_obj.grid) > 0
    assert grid_obj.dilated_grid is None

    # Test with dilation
    grid_dilated = CVTGrid(points, which="dilation", iter=2, dilate=True, target_median=3)
    assert grid_dilated.dilated_grid is not None
    assert len(grid_dilated.dilated_grid) > 0


def test_cvt_grid_wkmeans():
    np.random.seed(42)
    points = np.random.uniform(0, 10, size=(60, 2))

    weights = generate_weights(points)
    assert len(weights) == 60
    assert not np.isnan(weights).any()

    centroids = generate_centroids(points, points_per_bin=10)
    assert centroids.shape == (6, 2)

    grid_wkmeans = CVTGrid(points, which="wkmeans", iter=2, target_median=10)
    assert len(grid_wkmeans.grid) > 0


def test_bounded_vor_regions_lie_inside_bbox():
    from mgcs_pytools.statistical_membership.cvt_grid import _bounded_vor

    rng = np.random.default_rng(0)
    pts = rng.uniform(0, 1, (300, 2))
    bbox = [-0.01, 1.01, -0.01, 1.01]
    vor = _bounded_vor(pts, bbox)
    # one bounded cell per input point, every vertex inside the box
    assert len(vor.filtered_regions) == len(pts)
    for region in vor.filtered_regions:
        v = vor.vertices[region]
        assert np.all((v[:, 0] >= bbox[0] - 1e-9) & (v[:, 0] <= bbox[1] + 1e-9))
        assert np.all((v[:, 1] >= bbox[2] - 1e-9) & (v[:, 1] <= bbox[3] + 1e-9))


def _small_and_big_cells():
    from shapely import Polygon

    small = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])  # area 1
    big = Polygon([(1, 0), (21, 0), (21, 1), (1, 1)])  # area 20, shares an edge
    return np.array([small, big])


def test_aggregate_regions_respects_max_area_ratio():
    from mgcs_pytools.statistical_membership.cvt_grid import _aggregate_regions

    cells = _small_and_big_cells()
    assert len(_aggregate_regions(cells, max_area_ratio=10.0)) == 2  # 20x larger: not merged
    assert len(_aggregate_regions(cells, max_area_ratio=None)) == 1
    assert len(_aggregate_regions(cells, max_area_ratio=25.0)) == 1


def test_dilate_grid_stops_when_no_merge_is_possible():
    from mgcs_pytools.statistical_membership.cvt_grid import _dilate_grid

    cells = _small_and_big_cells()
    points = np.array([[0.5, 0.5], [10.0, 0.5]])
    # the median target can never be reached without merging: the loop must end
    out = _dilate_grid(cells, points, target_median=5, max_area_ratio=10.0)
    assert len(out) == 2
