"""Extinction ratios A(lambda)/A(V) of common HST filters (R_V = 3.1).

There are two sets of values, which must not be mixed between the two bands of a CMD:
:data:`PRESETS`, the default, and :data:`NED_PRESETS`. They agree within 0.1% in F606W, but
F814W is 6% lower in the second one: the amplitude of the differential reddening and the
dereddened colors change accordingly.

The values of :data:`PRESETS` are those of the "CCM + O'Donnell, turn-off stars" set of the documentation:
Casagrande & VandenBerg (2014, MNRAS 444, 392, Table A1, <R>/3.1 for metal-poor turn-off
stars), with the ACS gaps filled by Sirianni et al. (2005, PASP 117, 1049, Table 14, G2V
star, /3.1). They depend on the spectral energy distribution (about +-4% for F606W between
O5V and M0V) and assume R_V = 3.1. For the differential correction what matters most is the
ratio between the two bands, which sets the direction of the reddening vector.

The values of :data:`NED_PRESETS` are those of Schlafly & Finkbeiner (2011, ApJ 737, 103,
Table 6), used by the NED extinction calculator.

Example
-------
>>> find_preset("ACS/WFC", "F606W").ratio
0.928
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class ExtinctionPreset:
    """Extinction ratio of one filter.

    Attributes
    ----------
    instrument : str
        Instrument and channel (e.g. ``"ACS/WFC"``).
    filter : str
        Filter name (e.g. ``"F606W"``).
    ratio : float
        A(lambda)/A(V) for R_V = 3.1.
    source : str
        Reference of the value.
    """

    instrument: str
    filter: str
    ratio: float
    source: str

    @property
    def label(self) -> str:
        """Short label, e.g. ``"ACS/WFC F606W (0.928)"``."""
        return f"{self.instrument} {self.filter} ({self.ratio:.3f})"


_CV14 = "Casagrande & VandenBerg (2014), turn-off stars"
_SIRIANNI = "Sirianni et al. (2005), G2V star"
_OLIVEIRA = "Oliveira et al. (2020), PARSEC fit at 6000 K (about 5% uncertain)"

PRESETS: tuple[ExtinctionPreset, ...] = (
    ExtinctionPreset("ACS/WFC", "F435W", 1.325, _CV14),
    ExtinctionPreset("ACS/WFC", "F475W", 1.200, _CV14),
    ExtinctionPreset("ACS/WFC", "F555W", 1.038, _CV14),
    ExtinctionPreset("ACS/WFC", "F606W", 0.928, _CV14),
    ExtinctionPreset("ACS/WFC", "F625W", 0.851, _SIRIANNI),
    ExtinctionPreset("ACS/WFC", "F775W", 0.639, _SIRIANNI),
    ExtinctionPreset("ACS/WFC", "F814W", 0.608, _CV14),
    ExtinctionPreset("ACS/WFC", "F850LP", 0.479, _SIRIANNI),
    ExtinctionPreset("WFC3/UVIS", "F275W", 1.94, _OLIVEIRA),
    ExtinctionPreset("WFC3/UVIS", "F336W", 1.661, _CV14),
    ExtinctionPreset("WFC3/UVIS", "F390W", 1.430, _CV14),
    ExtinctionPreset("WFC3/UVIS", "F438W", 1.334, _CV14),
    ExtinctionPreset("WFC3/UVIS", "F475W", 1.193, _CV14),
    ExtinctionPreset("WFC3/UVIS", "F555W", 1.056, _CV14),
    ExtinctionPreset("WFC3/UVIS", "F606W", 0.934, _CV14),
    ExtinctionPreset("WFC3/UVIS", "F814W", 0.612, _CV14),
    ExtinctionPreset("WFC3/IR", "F110W", 0.338, _CV14),
    ExtinctionPreset("WFC3/IR", "F160W", 0.205, _CV14),
)
"""Available presets, ordered by instrument and wavelength."""


_SF11 = "Schlafly & Finkbeiner (2011), as in NED"
SFD_SCALE = 0.86
"""E(B-V) of Schlafly & Finkbeiner (2011) over that of Schlegel et al. (1998)."""

_SF11_COEFFICIENTS: dict[str, dict[str, float]] = {
    "ACS/WFC": {
        "F435W": 3.610,
        "F475W": 3.268,
        "F550M": 2.620,
        "F555W": 2.792,
        "F606W": 2.471,
        "F625W": 2.219,
        "F775W": 1.629,
        "F814W": 1.526,
        "F850LP": 1.243,
    },
    "WFC3/UVIS": {
        "F200LP": 2.958,
        "F218W": 7.760,
        "F225W": 6.989,
        "F275W": 5.487,
        "F300X": 5.228,
        "F336W": 4.453,
        "F350LP": 2.624,
        "F390W": 3.896,
        "F438W": 3.623,
        "F475W": 3.248,
        "F475X": 3.116,
        "F555W": 2.855,
        "F600LP": 1.781,
        "F606W": 2.488,
        "F625W": 2.259,
        "F775W": 1.643,
        "F814W": 1.536,
        "F850LP": 1.208,
    },
    "WFC3/IR": {
        "F105W": 0.969,
        "F110W": 0.881,
        "F125W": 0.726,
        "F140W": 0.613,
        "F160W": 0.512,
    },
    "WFPC2": {
        "F300W": 4.902,
        "F450W": 3.410,
        "F555W": 2.755,
        "F606W": 2.415,
        "F702W": 1.948,
        "F814W": 1.549,
    },
}
"""A(lambda) / E(B-V) for the E(B-V) of Schlegel et al. (1998)."""

NED_PRESETS: tuple[ExtinctionPreset, ...] = tuple(
    ExtinctionPreset(instrument, name, round(coefficient / SFD_SCALE / 3.1, 4), _SF11)
    for instrument, filters in _SF11_COEFFICIENTS.items()
    for name, coefficient in filters.items()
)
"""Presets that reproduce the extinctions of NED, as ``3.1 * ratio * E(B-V)`` with the
E(B-V) of Schlafly & Finkbeiner (2011)."""

PRESET_SETS: dict[str, tuple[ExtinctionPreset, ...]] = {
    "Casagrande & VandenBerg (2014), turn-off stars": PRESETS,
    "Schlafly & Finkbeiner (2011), as in NED": NED_PRESETS,
}
"""The sets of presets by name, the default one first."""


def find_preset(
    instrument: str, filter: str, presets: Iterable[ExtinctionPreset] = PRESETS
) -> ExtinctionPreset:
    """Return the preset of a filter.

    Parameters
    ----------
    instrument : str
        Instrument and channel, e.g. ``"ACS/WFC"`` (case insensitive).
    filter : str
        Filter name, e.g. ``"F606W"`` (case insensitive).
    presets : iterable of ExtinctionPreset, optional
        Set to search. Default is :data:`PRESETS`.

    Returns
    -------
    ExtinctionPreset
        The matching preset.

    Raises
    ------
    KeyError
        If the filter is not in ``presets``.
    """
    for preset in presets:
        if (preset.instrument.lower(), preset.filter.lower()) == (
            instrument.lower(),
            filter.lower(),
        ):
            return preset
    raise KeyError(f"No extinction preset for {instrument} {filter}.")
