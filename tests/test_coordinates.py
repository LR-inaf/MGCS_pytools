import numpy as np
import pandas as pd
import pytest

from mgcs_pytools.statistical_membership.coordinates import (
    footprint_area,
    frame_center,
    from_tangent_arcsec,
    to_tangent_arcsec,
)
from mgcs_pytools.statistical_membership.membership import spatial_groupby


def test_gnomonic_projection_includes_cos_dec() -> None:
    # 0.01 deg in RA at Dec = 60 deg is 0.005 deg = 18 arcsec on the sky
    xi, eta = to_tangent_arcsec(np.array([100.01]), np.array([60.0]), (100.0, 60.0))
    assert xi[0] == pytest.approx(18.0, rel=1e-4)
    assert eta[0] == pytest.approx(0.0, abs=1e-2)


def test_tangent_and_detector_frames_use_scale() -> None:
    x = np.array([10.0, 20.0])
    y = np.array([5.0, 5.0])
    xi, eta = to_tangent_arcsec(x, y, (10.0, 5.0), frame="detector", scale=0.04)
    np.testing.assert_allclose(xi, [0.0, 0.4])
    np.testing.assert_allclose(eta, [0.0, 0.0])
    xi, _ = to_tangent_arcsec(x, y, (10.0, 5.0), frame="tangent", scale=60.0)
    np.testing.assert_allclose(xi, [0.0, 600.0])


def test_invalid_frame_or_scale() -> None:
    with pytest.raises(ValueError, match="frame"):
        to_tangent_arcsec(np.zeros(1), np.zeros(1), (0, 0), frame="galactic")
    with pytest.raises(ValueError, match="positive"):
        to_tangent_arcsec(np.zeros(1), np.zeros(1), (0, 0), frame="detector", scale=0)


def test_frame_center_handles_ra_wrap() -> None:
    ra = np.array([359.9, 0.1])
    x0, _ = frame_center(ra, np.array([0.0, 0.0]), "sky")
    assert x0 == pytest.approx(0.0, abs=1e-9) or x0 == pytest.approx(360.0, abs=1e-9)


def _catalogs_at(dec0: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(3)
    half = 0.02
    cos = np.cos(np.deg2rad(dec0))
    cluster = pd.DataFrame(
        {
            "ra": 150.0 + rng.uniform(-half, half, 3000) / cos,
            "dec": dec0 + rng.uniform(-half, half, 3000),
        }
    )
    field = pd.DataFrame(
        {
            "ra": 151.0 + rng.uniform(-half, half, 800) / cos,
            "dec": dec0 + rng.uniform(-half, half, 800),
        }
    )
    return cluster, field


def test_spatial_groupby_is_invariant_with_declination() -> None:
    """The same sky field must give the same regions at any declination."""
    groups_eq, subfovs_eq, fov_eq = spatial_groupby(*_catalogs_at(0.0), "ra", "dec", 200)
    groups_60, subfovs_60, fov_60 = spatial_groupby(*_catalogs_at(-60.0), "ra", "dec", 200)
    assert [len(g) for g in groups_eq] == [len(g) for g in groups_60]
    assert fov_60.area == pytest.approx(fov_eq.area, rel=1e-3)
    # 0.04 deg x 0.04 deg = 144 x 144 arcsec
    assert fov_eq.area == pytest.approx(144.0**2, rel=0.02)


def test_spatial_groupby_detector_frame_matches_sky() -> None:
    cluster, field = _catalogs_at(0.0)
    groups_sky, _, fov_sky = spatial_groupby(cluster, field, "ra", "dec", 200)
    scale = 0.05  # arcsec / pixel
    to_pix = 3600.0 / scale
    cluster_pix = pd.DataFrame({"x": cluster["ra"] * to_pix, "y": cluster["dec"] * to_pix})
    field_pix = pd.DataFrame({"x": field["ra"] * to_pix, "y": field["dec"] * to_pix})
    groups_pix, _, fov_pix = spatial_groupby(
        cluster_pix, field_pix, "x", "y", 200, coordinate_frame="detector", coordinate_scale=scale
    )
    assert [len(g) for g in groups_pix] == [len(g) for g in groups_sky]
    assert fov_pix.area == pytest.approx(fov_sky.area, rel=1e-3)


def test_spatial_groupby_explicit_center() -> None:
    cluster, field = _catalogs_at(0.0)
    default_groups, _, _ = spatial_groupby(cluster, field, "ra", "dec", 200)
    # an explicit center equal to the footprint center gives the same regions
    x0, y0 = frame_center(cluster["ra"].to_numpy(), cluster["dec"].to_numpy())
    same_groups, _, _ = spatial_groupby(cluster, field, "ra", "dec", 200, center=(x0, y0))
    assert [len(g) for g in same_groups] == [len(g) for g in default_groups]
    # an off-center cluster position moves the central region and its stars
    off_groups, subfovs, fov = spatial_groupby(
        cluster, field, "ra", "dec", 200, center=(x0 + 0.01, y0)
    )
    central = off_groups[0]
    assert np.median(central["ra"]) > x0 + 0.005
    # regions are expressed around the given center: the footprint is shifted by -36"
    assert abs(subfovs[0].centroid.x) < 5.0
    assert fov.centroid.x == pytest.approx(-36.0, abs=2.0)


def test_footprint_area_of_a_square_field() -> None:
    rng = np.random.default_rng(0)
    side = 0.04
    ra = 150 + rng.uniform(-side / 2, side / 2, 5000)
    dec = 2 + rng.uniform(-side / 2, side / 2, 5000)
    expected = side**2 * np.cos(np.deg2rad(2.0))
    assert footprint_area(ra, dec) == pytest.approx(expected, rel=0.01)
    pix = 0.05
    x, y = rng.uniform(0, 1000, 5000), rng.uniform(0, 1000, 5000)
    assert footprint_area(x, y, "detector", pix) == pytest.approx(
        (1000 * pix / 3600) ** 2, rel=0.01
    )
    assert footprint_area([1.0, 2.0], [1.0, 2.0]) == 0.0


@pytest.mark.parametrize(
    ("frame", "scale", "center", "x", "y"),
    [
        ("sky", 1.0, (0.001, 60.0), [359.95, 0.05], [59.98, 60.03]),
        ("sky", 1.0, (150.0, -89.9), [150.2, 20.0], [-89.95, -89.99]),
        ("detector", 0.05, (2048.0, 1024.0), [0.0, 4096.0], [10.0, 2000.0]),
    ],
)
def test_tangent_plane_can_be_inverted(frame, scale, center, x, y) -> None:
    xi, eta = to_tangent_arcsec(np.array(x), np.array(y), center, frame, scale)
    x_back, y_back = from_tangent_arcsec(xi, eta, center, frame, scale)
    np.testing.assert_allclose(x_back, x, atol=1e-9)
    np.testing.assert_allclose(y_back, y, atol=1e-9)
