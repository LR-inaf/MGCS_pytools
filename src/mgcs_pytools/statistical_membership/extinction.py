"""Extinction ratios A(lambda)/A(V) of common HST filters (R_V = 3.1).

The values are those of the "CCM + O'Donnell, turn-off stars" set of the documentation:
Casagrande & VandenBerg (2014, MNRAS 444, 392, Table A1, <R>/3.1 for metal-poor turn-off
stars), with the ACS gaps filled by Sirianni et al. (2005, PASP 117, 1049, Table 14, G2V
star, /3.1). They depend on the spectral energy distribution (about +-4% for F606W between
O5V and M0V) and assume R_V = 3.1. For the differential correction what matters most is the
ratio between the two bands, which sets the direction of the reddening vector.

Example
-------
>>> find_preset("ACS/WFC", "F606W").ratio
0.928
"""

from __future__ import annotations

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


def find_preset(instrument: str, filter: str) -> ExtinctionPreset:
    """Return the preset of a filter.

    Parameters
    ----------
    instrument : str
        Instrument and channel, e.g. ``"ACS/WFC"`` (case insensitive).
    filter : str
        Filter name, e.g. ``"F606W"`` (case insensitive).

    Returns
    -------
    ExtinctionPreset
        The matching preset.

    Raises
    ------
    KeyError
        If the filter is not in :data:`PRESETS`.
    """
    for preset in PRESETS:
        if (preset.instrument.lower(), preset.filter.lower()) == (
            instrument.lower(),
            filter.lower(),
        ):
            return preset
    raise KeyError(f"No extinction preset for {instrument} {filter}.")
