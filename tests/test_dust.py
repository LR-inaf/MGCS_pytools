"""Foreground extinction from IRSA and from local maps, and dereddened magnitudes."""

import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from mgcs_pytools.statistical_membership import (
    NED_EXTINCTION_PRESETS,
    ForegroundExtinction,
    PhotometricConfig,
    ReddeningParams,
    add_dereddened_magnitudes,
    query_irsa,
    query_ned,
    read_extinction_map,
)

RA, DEC = 286.314, 1.899972  # NGC 6749: l = 36.20, b = -2.21 deg
ARCMIN = 1 / 60
IRSA_ANSWER = Path(__file__).parent / "data" / "irsa_dust_ngc6749.xml"  # saved on 2026-12-29
NED_ANSWER = Path(__file__).parent / "data" / "ned_extinction_ngc6749.xml"  # same day
NED_ERROR = b"""<?xml version="1.0" encoding="UTF-8"?>
<VOTABLE version="1.5" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
<RESOURCE type="results">
<PARAM name="QUERY_STATUS" datatype="char" arraysize="*" value="ERROR">
<DESCRIPTION>
GeneralFault:
Service could not complete request
</DESCRIPTION>
</PARAM>
</RESOURCE>
</VOTABLE>"""
IRSA_ERROR = b"""<?xml version="1.0"?>
<results status="error">
  <message>
    Coordinate [x] lookup error: Invalid object name.
  </message>
</results>"""


class _Irsa(HTTPServer):
    """Local server that answers like IRSA and records the requests."""

    answer = b""
    status = 200
    requests: list[str]


@pytest.fixture
def irsa() -> Iterator[_Irsa]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            server.requests.append(self.path)
            self.send_response(server.status)
            self.end_headers()
            self.wfile.write(server.answer)

        def log_message(self, *args: object) -> None:
            pass

    server = _Irsa(("127.0.0.1", 0), Handler)
    server.requests = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _url(server: _Irsa) -> str:
    return f"http://127.0.0.1:{server.server_port}/nph-dust"


# ---------------------------------------------------------------------- IRSA
def test_irsa_answer_is_read(irsa: _Irsa) -> None:
    irsa.answer = IRSA_ANSWER.read_bytes()
    dust = query_irsa(RA, DEC, url=_url(irsa))
    assert (dust.ebv, dust.ebv_std, dust.ebv_sfd) == (1.519, 0.032, 1.7663)
    assert (dust.ra, dust.dec) == (RA, DEC)
    assert "Schlafly" in dust.source and "IRSA" in dust.source
    (request,) = irsa.requests
    assert parse_qs(urlparse(request).query)["locstr"] == ["286.314000 1.899972 equ j2000"]


def test_southern_positions_keep_their_sign(irsa: _Irsa) -> None:
    irsa.answer = IRSA_ANSWER.read_bytes()
    query_irsa(6.0236, -72.0813, url=_url(irsa))
    query = parse_qs(urlparse(irsa.requests[0]).query)
    assert query["locstr"] == ["6.023600 -72.081300 equ j2000"]


def test_irsa_errors_are_explained(irsa: _Irsa) -> None:
    irsa.answer = IRSA_ERROR
    with pytest.raises(ValueError, match="Invalid object name"):
        query_irsa(RA, DEC, url=_url(irsa))
    irsa.answer = b"<html>maintenance"
    with pytest.raises(ValueError, match="answer"):
        query_irsa(RA, DEC, url=_url(irsa))
    irsa.answer = b"<results status='ok'></results>"
    with pytest.raises(ValueError, match="answer"):
        query_irsa(RA, DEC, url=_url(irsa))
    irsa.status = 503
    with pytest.raises(OSError):
        query_irsa(RA, DEC, url=_url(irsa))


@pytest.mark.parametrize(("ra", "dec"), [(np.nan, 0.0), (10.0, 91.0), (4000.0, 900.0)])
def test_impossible_positions_are_not_sent(irsa: _Irsa, ra: float, dec: float) -> None:
    with pytest.raises(ValueError, match="RA/Dec"):
        query_irsa(ra, dec, url=_url(irsa))
    assert irsa.requests == []


# ---------------------------------------------------------------------- NED
def test_ned_answer_is_read(irsa: _Irsa) -> None:
    irsa.answer = NED_ANSWER.read_bytes()
    dust = query_ned(RA, DEC, url=_url(irsa))
    # the same map as IRSA: 1.519 and 1.7663 at this position
    assert dust.ebv == pytest.approx(1.519, abs=5e-4)
    assert dust.ebv_sfd == pytest.approx(1.7663, abs=5e-4)
    assert dust.ebv_std is None and "NED" in dust.source
    assert dust.extinction["ACS F814W"] == 2.695041
    assert dust.extinction["Landolt V"] == 4.842597  # not the 5.85 of the 1998 scale
    query = parse_qs(urlparse(irsa.requests[0]).query)
    assert query == {
        "csys": ["Equatorial"], "equinox": ["J2000.0"],
        "lon": ["286.314000d"], "lat": ["1.899972d"],
    }  # fmt: skip


def test_ned_presets_reproduce_the_extinctions_of_ned(irsa: _Irsa) -> None:
    irsa.answer = NED_ANSWER.read_bytes()
    dust = query_ned(RA, DEC, url=_url(irsa))
    for preset in NED_EXTINCTION_PRESETS:
        band = f"{preset.instrument.split('/')[0]} {preset.filter}"
        assert 3.1 * preset.ratio * dust.ebv == pytest.approx(dust.extinction[band], abs=1e-3)


def test_ned_errors_are_explained(irsa: _Irsa) -> None:
    irsa.answer = NED_ERROR
    with pytest.raises(ValueError, match="could not complete"):
        query_ned(RA, DEC, url=_url(irsa))
    for answer in (b"<html>maintenance", b"<VOTABLE></VOTABLE>"):
        irsa.answer = answer
        with pytest.raises(ValueError, match="answer of NED"):
            query_ned(RA, DEC, url=_url(irsa))
    irsa.status = 503
    with pytest.raises(OSError):
        query_ned(RA, DEC, url=_url(irsa))
    with pytest.raises(ValueError, match="RA/Dec"):
        query_ned(RA, 91.0, url=_url(irsa))


# ---------------------------------------------------------------------- tables
def _write_table(path: Path, dx: list[float], dy: list[float], ebv: list[float]) -> Path:
    """Table with points at offsets [arcmin] from the position."""
    ra = RA + np.array(dx) * ARCMIN / np.cos(np.deg2rad(DEC))
    dec = DEC + np.array(dy) * ARCMIN
    pd.DataFrame({"RA": ra, "DEC": dec, "E(B-V)": ebv}).to_csv(path, index=False)
    return path


def test_table_is_interpolated_at_the_position(tmp_path: Path) -> None:
    # E(B-V) = 1 + 0.1 * dx, sampled around the position; the far point is ignored
    path = _write_table(
        tmp_path / "map.csv", [-1, -1, 3, 3, 40], [-2, 2, -2, 2, 0], [0.9, 0.9, 1.3, 1.3, 9.0]
    )
    dust = read_extinction_map(path, RA, DEC)
    assert dust.ebv == pytest.approx(1.0, abs=1e-4)
    assert dust.ebv_std == pytest.approx(0.2)  # of the four points within 5 arcmin
    assert "map.csv" in dust.source and dust.ebv_sfd is None


def test_list_of_clusters_gives_the_value_of_the_cluster(tmp_path: Path) -> None:
    path = _write_table(tmp_path / "gc.csv", [600, 0.2, -900], [0, 0.1, 300], [0.1, 1.5, 0.3])
    dust = read_extinction_map(path, RA, DEC)
    assert dust.ebv == 1.5 and dust.ebv_std is None


def test_position_outside_the_table_is_an_error(tmp_path: Path) -> None:
    path = _write_table(tmp_path / "map.csv", [20, 21, 22], [0, 1, 0], [1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="arcmin"):
        read_extinction_map(path, RA, DEC)


def test_table_without_an_extinction_column_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "map.csv"
    pd.DataFrame({"RA": [RA], "DEC": [DEC], "mag": [1.0]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="ebv"):
        read_extinction_map(path, RA, DEC)


# ---------------------------------------------------------------------- FITS images
def _write_image(path: Path, wcs: WCS, values: np.ndarray) -> Path:
    primary = fits.PrimaryHDU()  # the image is in an extension, as in many archives
    fits.HDUList([primary, fits.ImageHDU(values, wcs.to_header())]).writeto(path)
    return path


def test_image_value_and_scatter_around_the_position(tmp_path: Path) -> None:
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval, wcs.wcs.crpix, wcs.wcs.cdelt = [RA, DEC], [21, 31], [-ARCMIN, ARCMIN]
    values = np.full((61, 41), 1.0)
    values[30, 20] = 1.25  # the pixel of the position
    values[:, 30:] = 5.0  # 10 arcmin away
    dust = read_extinction_map(_write_image(tmp_path / "map.fits", wcs, values), RA, DEC)
    assert dust.ebv == 1.25
    assert dust.ebv_std is not None and 0 < dust.ebv_std < 0.05
    with pytest.raises(ValueError, match="outside"):
        read_extinction_map(tmp_path / "map.fits", RA + 3, DEC)
    values[30, 20] = np.nan
    with pytest.raises(ValueError, match="no value"):
        read_extinction_map(_write_image(tmp_path / "nan.fits", wcs, values), RA, DEC)


def test_image_in_galactic_coordinates(tmp_path: Path) -> None:
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["GLON-CAR", "GLAT-CAR"]
    wcs.wcs.crval, wcs.wcs.crpix, wcs.wcs.cdelt = [36.0, 0.0], [101, 101], [-0.05, 0.05]
    glat = np.broadcast_to((np.arange(201) - 100)[:, None] * 0.05, (201, 201))
    dust = read_extinction_map(_write_image(tmp_path / "gal.fits", wcs, glat.copy()), RA, DEC)
    assert dust.ebv == pytest.approx(-2.21, abs=0.05)


def test_scale_converts_sfd_maps(tmp_path: Path) -> None:
    path = _write_table(tmp_path / "sfd.csv", [0], [0], [2.0])
    assert read_extinction_map(path, RA, DEC, scale=0.86).ebv == pytest.approx(1.72)


# ---------------------------------------------------------------------- use of the value
def test_warning_near_the_galactic_plane() -> None:
    (issue,) = ForegroundExtinction(1.5, RA, DEC, "map").issues()
    assert issue.severity == "warning" and "Galactic plane" in issue.message
    assert ForegroundExtinction(0.03, 6.0236, -72.0813, "map").issues() == []  # 47 Tuc


def test_dereddened_magnitudes_remove_foreground_and_differential_reddening() -> None:
    config = PhotometricConfig(
        reddening=ReddeningParams(rband1=1.0, rband2=0.5, ebv_foreground=1.0)
    )
    observed = pd.DataFrame({"mag1": [20.0, 21.0], "mag2": [19.0, 20.0], "delta_ebv": [0.1, 0.0]})
    result = observed.assign(
        mag1_drcorr=observed.mag1 - 3.1 * 1.0 * observed.delta_ebv,
        mag2_drcorr=observed.mag2 - 3.1 * 0.5 * observed.delta_ebv,
    )
    out = add_dereddened_magnitudes(result, config)
    # A1 = 3.1 (1 + dE), A2 = 1.55 (1 + dE)
    np.testing.assert_allclose(out["mag1_0"], [20.0 - 3.41, 21.0 - 3.1])
    np.testing.assert_allclose(out["mag2_0"], [19.0 - 1.705, 20.0 - 1.55])
    assert "mag1_0" not in result.columns
    config.reddening.ebv_foreground = None
    with pytest.raises(ValueError, match="foreground"):
        add_dereddened_magnitudes(result, config)


def test_dereddened_magnitudes_follow_the_sign_of_the_pipeline() -> None:
    """The corrected magnitudes of the pipeline are fainter where delta_ebv is negative."""
    from golden_scenarios import RBAND1, SCENARIOS, make_catalogs, run_scenario

    stars, _ = make_catalogs(SCENARIOS[0].seed)
    out = run_scenario(SCENARIOS[0])
    np.testing.assert_allclose(
        out["mag1_drcorr"], stars["mag1"] - 3.1 * RBAND1 * out["delta_ebv"], atol=1e-9
    )
