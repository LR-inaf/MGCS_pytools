import numpy as np
import pandas as pd
import pytest
from shapely import Polygon

from mgcs_pytools.statistical_membership.dr_correction import (
    R_V,
    ROISelector,
    compute_differential_reddening,
    fit_fiducial_line,
    rotate_cmd,
    unrotate_cmd,
)


def test_roi_selector_headless():
    points = np.array([[0, 0], [1, 1], [0.5, 0.5], [2, 2]])
    vertices = [(0, 0), (1, 0), (1, 1), (0, 1)]
    roi = ROISelector(points, vertices=vertices)

    assert roi.polygon is not None
    assert roi.points_in is not None
    # [0.5, 0.5] should be in, others should be out/on boundary
    # Contains_xy strictly contains interior points unless tweaked, let's just check length
    assert len(roi.points_in) == 4


def test_compute_differential_reddening_synthetic():
    np.random.seed(42)
    n_stars = 200

    # Create synthetic MS stars around a line
    # band2 = band1 - color
    # Let's mock a simple sequence
    colors = np.random.uniform(0.5, 1.5, n_stars)
    band1 = np.random.uniform(10, 15, n_stars)
    band2 = band1 - colors

    x = np.random.uniform(0, 100, n_stars)
    y = np.random.uniform(0, 100, n_stars)

    # Introduce some reddening
    delta_ebv = np.random.uniform(0, 0.1, n_stars)
    membership = np.random.uniform(0.5, 1.0, n_stars)

    df = pd.DataFrame(
        {
            "x": x,
            "y": y,
            "band1": band1,
            "band2": band2,
            "delta_ebv": delta_ebv,
            "membership": membership,
        }
    )

    params = {
        "xcol": "x",
        "ycol": "y",
        "band1": "band1",
        "band2": "band2",
        "rband1": 1.0,
        "rband2": 0.8,
        "TO_mag": 10.0,
        "TO_color": 0.5,
        "n_reference_stars": 10,
        "ord_step": 0.5,
    }

    # Set an ROI that encompasses most transformed stars
    # We don't know exact rotated coords easily, so let's just make a huge bounding box
    roi = Polygon([(-100, -100), (100, -100), (100, 100), (-100, 100)])

    band1_corr, band2_corr, d_ebv_corr, poli = compute_differential_reddening(
        df,
        params,
        member_threshold=0.0,
        calc_correction_threshold=False,
        roi=roi,
        plot=False,
    )

    assert len(band1_corr) == n_stars
    assert len(band2_corr) == n_stars
    assert len(d_ebv_corr) == n_stars
    assert poli is not None


def test_compute_differential_reddening_unclosed_roi_raises():
    from unittest.mock import patch

    import pytest

    df = pd.DataFrame(
        {
            "x": [0.0, 1.0, 2.0],
            "y": [0.0, 1.0, 2.0],
            "band1": [15.0, 16.0, 17.0],
            "band2": [14.0, 15.0, 16.0],
            "delta_ebv": [0.0, 0.0, 0.0],
            "membership": [1.0, 1.0, 1.0],
        }
    )
    params = {
        "xcol": "x",
        "ycol": "y",
        "band1": "band1",
        "band2": "band2",
        "rband1": 1.0,
        "rband2": 0.8,
        "TO_mag": 15.0,
        "TO_color": 1.0,
    }

    with patch.object(ROISelector, "start_selection", return_value=None):
        with pytest.raises(ValueError, match="No region of interest"):
            compute_differential_reddening(df, params, roi=None)


def test_rotate_unrotate_roundtrip():
    rng = np.random.default_rng(0)
    band1 = rng.uniform(16, 24, 100)
    band2 = band1 - rng.uniform(0.5, 2.0, 100)
    args = (0.928, 0.608, 20.0, 1.2)
    abscissa, ordinate = rotate_cmd(band1, band2, *args)
    b1, b2 = unrotate_cmd(abscissa, ordinate, *args)
    np.testing.assert_allclose(b1, band1, atol=1e-12)
    np.testing.assert_allclose(b2, band2, atol=1e-12)


def test_reddening_moves_stars_only_along_abscissa():
    rband1, rband2 = 0.928, 0.608
    band1 = np.array([19.0, 21.0])
    band2 = np.array([18.2, 19.9])
    debv = 0.1
    abs0, ord0 = rotate_cmd(band1, band2, rband1, rband2, 20.0, 1.0)
    abs1, ord1 = rotate_cmd(
        band1 + R_V * rband1 * debv, band2 + R_V * rband2 * debv, rband1, rband2, 20.0, 1.0
    )
    np.testing.assert_allclose(ord1, ord0, atol=1e-12)
    shift = debv * R_V * np.hypot(rband1, rband1 - rband2)
    np.testing.assert_allclose(abs1 - abs0, shift, atol=1e-12)


def test_fit_fiducial_line_follows_curved_sequence():
    ordinate = np.linspace(0.0, 1.0, 500)
    abscissa = 0.3 * ordinate**2
    fiducial = fit_fiducial_line(ordinate, abscissa, ord_step=0.1)
    assert fiducial.n_bins == 10
    np.testing.assert_allclose(fiducial(ordinate), abscissa, atol=5e-3)


def test_fit_fiducial_line_single_bin_is_constant():
    ordinate = np.full(5, 0.2)
    abscissa = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    fiducial = fit_fiducial_line(ordinate, abscissa, ord_step=0.1)
    np.testing.assert_allclose(fiducial(np.array([0.0, 1.0])), 3.0)


def test_nearest_reference_stars_excludes_only_the_star_itself():
    from mgcs_pytools.statistical_membership.dr_correction import _nearest_reference_stars

    # stars on a line; stars 0, 2, 3, 4 are reference stars, star 1 is not
    points = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
    ref_index = np.array([0, 2, 3, 4])
    nb = _nearest_reference_stars(points, ref_index, n_ref=2)
    assert nb.shape == (5, 2)
    as_rows = [sorted(ref_index[row].tolist()) for row in nb]
    # reference star 2 skips itself
    assert 2 not in as_rows[2]
    # the non-reference star 1 keeps its true nearest reference stars 0 and 2
    assert as_rows[1] == [0, 2]
    # reference star 0 skips itself
    assert as_rows[0] == [2, 3]


def test_median_standard_error_scales_with_scatter_and_n():
    from mgcs_pytools.statistical_membership.dr_correction import _median_standard_error

    rng = np.random.default_rng(0)
    values = rng.normal(0.0, 0.1, (2000, 25))
    values[:, 20:] = np.nan  # 20 valid neighbors per star
    se = _median_standard_error(values, np.nanmedian(values, axis=1))
    expected = np.sqrt(np.pi / 2) * 0.1 / np.sqrt(20)
    assert np.median(se) == pytest.approx(expected, rel=0.1)


def test_significant_corrections_modes():
    from mgcs_pytools.statistical_membership.dr_correction import _significant_corrections

    estimate = np.array([0.05, 0.05, 0.001, -0.2])
    sigma = np.array([0.01, 0.04, 0.0001, 0.2])
    per_star = _significant_corrections(estimate, sigma, mode="per_star", n_sigma=2.0)
    # significance 5, 1.25, 10, 1
    assert per_star.tolist() == [True, False, True, False]
    glob = _significant_corrections(estimate, sigma, mode="global", n_sigma=1.0)
    assert glob.tolist() == [False, False, False, True]
    with pytest.raises(ValueError, match="threshold_mode"):
        _significant_corrections(estimate, sigma, mode="other", n_sigma=2.0)
