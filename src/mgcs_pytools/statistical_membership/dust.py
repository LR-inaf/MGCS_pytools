"""Foreground extinction toward the cluster, from an online service or a local file.

The pipeline corrects only the *differential* reddening, so it does not need the total
E(B-V) and the membership does not depend on it. The foreground value gives the dereddened
magnitudes of the result (:func:`add_dereddened_magnitudes`).

- :func:`query_irsa` asks the IRSA Galactic Dust Reddening and Extinction service and
  :func:`query_ned` the NED extinction calculator. Both have the map of Schlafly & Finkbeiner
  (2011, ApJ 737, 103), a recalibration of Schlegel, Finkbeiner & Davis (1998, ApJ 500, 525).
  IRSA also gives the scatter around the position, NED the extinction in each band.
- :func:`read_extinction_map` reads a FITS image or a table.

The E(B-V) values are used with R_V = 3.1, as those of Schlafly & Finkbeiner (2011).
"""

from __future__ import annotations

import math
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from pandas import DataFrame, to_numeric

from mgcs_pytools.io import detect_format, guess_columns, read_catalog

from .config import PhotometricConfig, ValidationIssue
from .coordinates import to_tangent_arcsec
from .dr_correction import R_V
from .extinction import SFD_SCALE

if TYPE_CHECKING:
    from astropy.wcs import WCS

IRSA_URL = "https://irsa.ipac.caltech.edu/cgi-bin/DUST/nph-dust"
IRSA_SOURCE = "IRSA dust service, Schlafly & Finkbeiner (2011)"
NED_URL = "https://ned.ipac.caltech.edu/NED::API/ExtinctionAtPosition"
NED_SOURCE = "NED extinction calculator, Schlafly & Finkbeiner (2011)"
_NED_SF11, _NED_SFD = "2011ApJ...737..103S", "1998ApJ...500..525S"  # reference of each row
_SFD_LANDOLT_V = 3.315  # A(V) / E(B-V) of Schlegel et al. (1998, Table 6)
RADIUS_ARCMIN = 5.0
"""Radius of the scatter of the maps (the same as IRSA) and of the search in the tables."""

LOW_LATITUDE_DEG = 5.0
"""Below this Galactic latitude the SFD maps are not reliable (Schlegel et al. 1998)."""

EBV_COLUMNS = ("ebv", "e(b-v)", "e_b_v", "e_bv", "eb_v", "e_bv_sf11", "ebv_sf11")
"""Accepted names of the E(B-V) column of a table (case insensitive)."""


@dataclass(frozen=True)
class ForegroundExtinction:
    """Foreground E(B-V) at one position.

    Attributes
    ----------
    ebv : float
        E(B-V) at the position [mag].
    ra, dec : float
        Position [deg].
    source : str
        Where the value comes from.
    ebv_std : float or None
        Standard deviation of the map within ``RADIUS_ARCMIN`` [mag].
    ebv_sfd : float or None
        E(B-V) in the original scale of Schlegel et al. (1998), for comparison [mag].
    extinction : dict of str to float
        Extinction in each band of the service, e.g. ``"ACS F606W"`` [mag] (only NED).
    """

    ebv: float
    ra: float
    dec: float
    source: str
    ebv_std: float | None = None
    ebv_sfd: float | None = None
    extinction: dict[str, float] = field(default_factory=dict, compare=False, repr=False)

    def issues(self) -> list[ValidationIssue]:
        """Warnings about the reliability of the value."""
        from astropy.coordinates import SkyCoord

        latitude = SkyCoord(self.ra, self.dec, unit="deg").galactic.b.deg
        if abs(latitude) >= LOW_LATITUDE_DEG:
            return []
        message = (
            f"The cluster is {abs(latitude):.1f} deg from the Galactic plane, where all-sky "
            "dust maps are uncertain and include the dust behind the cluster: compare the "
            "value with the literature."
        )
        return [ValidationIssue("reddening.ebv_foreground", message, "warning")]


# ---------------------------------------------------------------------- online
def query_irsa(
    ra: float, dec: float, timeout: float = 30.0, url: str = IRSA_URL
) -> ForegroundExtinction:
    """Foreground extinction from the IRSA dust service (needs an internet connection).

    Parameters
    ----------
    ra, dec : float
        Position [deg, J2000].
    timeout : float, optional
        Longest wait for the service [s]. Default is 30.
    url : str, optional
        Address of the service.

    Returns
    -------
    ForegroundExtinction
        Value of the map pixel at the position and scatter within 5 arcmin.

    Raises
    ------
    ValueError
        If the position is not valid or the service gives no value.
    OSError
        If the service cannot be reached.
    """
    _check_position(ra, dec)
    values = _parse_irsa(_get(url, {"locstr": f"{ra:.6f} {dec:.6f} equ j2000"}, timeout))
    return ForegroundExtinction(
        ebv=values["refPixelValueSandF"],
        ra=ra,
        dec=dec,
        source=IRSA_SOURCE,
        ebv_std=values["stdSandF"],
        ebv_sfd=values["refPixelValueSFD"],
    )


def _parse_irsa(answer: bytes) -> dict[str, float]:
    """Statistics of the E(B-V) map in the XML answer of IRSA [mag]."""
    try:
        root = ET.fromstring(answer)
        if root.get("status") == "error":
            message = " ".join((root.findtext("message") or "unknown error").split())
            raise ValueError(f"IRSA: {message}")
        names = ("refPixelValueSandF", "stdSandF", "refPixelValueSFD")
        # e.g. <stdSandF> 0.0320 (mag) </stdSandF>
        texts = {name: root.findtext(f"result/statistics/{name}") or "" for name in names}
        return {name: float(text.split()[0]) for name, text in texts.items()}
    except (ET.ParseError, IndexError) as exc:
        raise ValueError("The answer of IRSA cannot be read: try again later.") from exc


def query_ned(
    ra: float, dec: float, timeout: float = 30.0, url: str = NED_URL
) -> ForegroundExtinction:
    """Foreground extinction from the NED calculator (needs an internet connection).

    NED gives the extinction in many bands, kept in ``extinction``. E(B-V) comes from its
    Landolt V value in the scale of Schlegel et al. (1998), A(V) = 3.315 E(B-V), times 0.86.
    To use the same extinctions in the pipeline, take the ratios of the two bands from
    :data:`~mgcs_pytools.statistical_membership.extinction.NED_PRESETS`.

    Parameters
    ----------
    ra, dec : float
        Position [deg, J2000].
    timeout : float, optional
        Longest wait for the service [s]. Default is 30.
    url : str, optional
        Address of the service.

    Returns
    -------
    ForegroundExtinction
        Value at the position and extinction in each band.

    Raises
    ------
    ValueError
        If the position is not valid or the service gives no value.
    OSError
        If the service cannot be reached.
    """
    _check_position(ra, dec)
    query = {"csys": "Equatorial", "equinox": "J2000.0", "lon": f"{ra:.6f}d", "lat": f"{dec:.6f}d"}
    bands = _parse_ned(_get(url, query, timeout))
    try:
        ebv_sfd = bands[_NED_SFD]["Landolt V"] / _SFD_LANDOLT_V
        extinction = bands[_NED_SF11]
    except KeyError as exc:
        raise ValueError("The answer of NED has no extinction values.") from exc
    return ForegroundExtinction(
        ebv=round(ebv_sfd * SFD_SCALE, 4),
        ra=ra,
        dec=dec,
        source=NED_SOURCE,
        ebv_sfd=round(ebv_sfd, 4),
        extinction=extinction,
    )


def _parse_ned(answer: bytes) -> dict[str, dict[str, float]]:
    """Extinction [mag] by reference and band in the VOTable answer of NED."""
    space = "{http://www.ivoa.net/xml/VOTable/v1.3}"
    try:
        root = ET.fromstring(answer)
        for status in root.iter(f"{space}PARAM"):
            if status.get("name") == "QUERY_STATUS" and status.get("value") != "OK":
                message = status.findtext(f"{space}DESCRIPTION") or "unknown error"
                raise ValueError(f"NED: {' '.join(message.split())}")
        bands: dict[str, dict[str, float]] = {}
        for row in root.iter(f"{space}TR"):  # number, band, wavelength, extinction, reference
            _, band, _, value, reference = (cell.text or "" for cell in row)
            bands.setdefault(reference, {})[band] = float(value)
    except ET.ParseError as exc:
        raise ValueError("The answer of NED cannot be read: try again later.") from exc
    return bands


def _get(url: str, query: dict[str, str], timeout: float) -> bytes:
    """Answer of a web service."""
    address = f"{url}?{urllib.parse.urlencode(query)}"
    with urllib.request.urlopen(address, timeout=timeout) as response:
        answer: bytes = response.read()
    return answer


def _check_position(ra: float, dec: float) -> None:
    if not (math.isfinite(ra) and math.isfinite(dec) and abs(ra) <= 360 and abs(dec) <= 90):
        raise ValueError(f"({ra}, {dec}) is not a valid RA/Dec position in degrees.")


# ---------------------------------------------------------------------- local files
def read_extinction_map(
    path: str | Path, ra: float, dec: float, scale: float = 1.0
) -> ForegroundExtinction:
    """Foreground extinction from a FITS image or from a table.

    An image needs a celestial WCS (in any system) and values of E(B-V); the pixel at the
    position is used. A table (any format of :func:`mgcs_pytools.io.read_catalog`) needs
    RA and Dec in degrees and a column named ``ebv`` or ``E(B-V)``: its points are
    interpolated linearly at the position, or the nearest one is taken when they do not
    surround it. Only points within 5 arcmin count, so a list of clusters works too.

    Parameters
    ----------
    path : str or Path
        FITS image or table.
    ra, dec : float
        Position [deg, J2000].
    scale : float, optional
        Factor applied to the values, e.g. 0.86 for maps in the original scale of
        Schlegel et al. (1998). Default is 1.

    Returns
    -------
    ForegroundExtinction
        Value at the position and scatter within 5 arcmin.

    Raises
    ------
    ValueError
        If the file has no usable map or does not cover the position.
    """
    _check_position(ra, dec)
    path = Path(path)
    image = _read_image(path) if detect_format(path) == "fits" else None
    value, std = _image_value(*image, ra, dec) if image else _table_value(path, ra, dec)
    return ForegroundExtinction(
        ebv=value * scale,
        ra=ra,
        dec=dec,
        source=path.name,
        ebv_std=None if std is None else std * scale,
    )


def _read_image(path: Path) -> tuple[NDArray, WCS] | None:
    """First 2D image with a celestial WCS (None if there is none)."""
    from astropy.io import fits
    from astropy.wcs import WCS

    with fits.open(path) as hdus:
        for hdu in hdus:
            if hdu.is_image and hdu.data is not None and hdu.data.ndim == 2:
                wcs = WCS(hdu.header)
                if wcs.has_celestial:
                    return np.asarray(hdu.data, dtype=float), wcs
    return None


def _image_value(image: NDArray, wcs: WCS, ra: float, dec: float) -> tuple[float, float | None]:
    """Pixel at the position and standard deviation within ``RADIUS_ARCMIN``."""
    from astropy.coordinates import SkyCoord
    from astropy.wcs.utils import proj_plane_pixel_scales

    position = SkyCoord(ra, dec, unit="deg")
    x, y = (float(v) for v in wcs.world_to_pixel(position))
    ny, nx = image.shape
    if not (-0.5 <= x < nx - 0.5 and -0.5 <= y < ny - 0.5):
        raise ValueError("The position is outside the extinction map.")
    column, row = round(x), round(y)
    value = float(image[row, column])
    if not math.isfinite(value):
        raise ValueError("The extinction map has no value at the position.")
    half = int(np.ceil(RADIUS_ARCMIN / 60 / proj_plane_pixel_scales(wcs).min())) + 1
    step = max(1, half // 100)  # enough pixels for the scatter of a high-resolution map
    rows = np.arange(max(0, row - half), min(ny, row + half + 1), step)
    columns = np.arange(max(0, column - half), min(nx, column + half + 1), step)
    xx, yy = np.meshgrid(columns, rows)
    near = wcs.pixel_to_world(xx, yy).separation(position).arcmin <= RADIUS_ARCMIN
    return value, _scatter(image[yy, xx][near])


def _table_value(path: Path, ra: float, dec: float) -> tuple[float, float | None]:
    """Value of a table interpolated at the position, and scatter of the nearby points."""
    from scipy.interpolate import griddata

    df = read_catalog(path)
    columns = guess_columns([str(c) for c in df.columns])
    ebv_column = next((c for c in df.columns if str(c).lower() in EBV_COLUMNS), None)
    if ebv_column is None or "ra" not in columns or "dec" not in columns:
        raise ValueError(
            f"{path.name} is neither an image with sky coordinates nor a table with the "
            "columns ra, dec and ebv."
        )
    table = df[[columns["ra"], columns["dec"], ebv_column]].apply(to_numeric, errors="coerce")
    data = table.dropna().to_numpy(dtype=float)
    data = data[np.abs(data[:, 1] - dec) <= RADIUS_ARCMIN / 60]  # also avoids the antipodes
    data = data[np.cos(np.deg2rad(data[:, 0] - ra)) > 0]
    xi, eta = to_tangent_arcsec(data[:, 0], data[:, 1], (ra, dec))
    distance = np.hypot(xi, eta) / 60
    near = distance <= RADIUS_ARCMIN
    if not near.any():
        raise ValueError(
            f"{path.name} has no points within {RADIUS_ARCMIN:g} arcmin of the position."
        )
    points, values = np.column_stack((xi, eta))[near], data[near, 2]
    value = float(values[distance[near].argmin()])
    if len(points) >= 3 and np.linalg.matrix_rank(points - points.mean(axis=0)) == 2:
        inside = float(griddata(points, values, (0.0, 0.0), method="linear"))
        value = inside if math.isfinite(inside) else value
    return value, _scatter(values)


def _scatter(values: NDArray) -> float | None:
    """Standard deviation of the finite values (None with fewer than two)."""
    values = values[np.isfinite(values)]
    return float(values.std()) if values.size > 1 else None


# ---------------------------------------------------------------------- magnitudes
def add_dereddened_magnitudes(result: DataFrame, config: PhotometricConfig) -> DataFrame:
    """Add the magnitudes corrected for the foreground and differential extinction.

    For each band, the column ``<band>_0`` is
    ``m - R_V * A(band)/A(V) * (E(B-V) + dE(B-V))``, with the foreground E(B-V) of
    ``config.reddening.ebv_foreground`` and the ``delta_ebv`` of the star. The foreground
    value is that of the stars with ``delta_ebv = 0``.

    Parameters
    ----------
    result : DataFrame
        Output of :func:`compute_statistical_membership`.
    config : PhotometricConfig
        Configuration of the run, with ``reddening.ebv_foreground`` set.

    Returns
    -------
    DataFrame
        Copy of ``result`` with the two new columns.

    Raises
    ------
    ValueError
        If the foreground E(B-V) is not set.
    """
    r = config.reddening
    if r.ebv_foreground is None:
        raise ValueError("The foreground E(B-V) (reddening.ebv_foreground) is not set.")
    c = config.columns
    return result.assign(
        **{
            f"{band}_0": result[f"{band}_drcorr"] - R_V * ratio * r.ebv_foreground
            for band, ratio in ((c.target_band1, r.rband1), (c.target_band2, r.rband2))
        }
    )
