"""Tests of the extinction presets."""

import pytest

from mgcs_pytools.statistical_membership import EXTINCTION_PRESETS, find_preset
from mgcs_pytools.statistical_membership.config import ReddeningParams


def test_presets_match_the_documented_defaults() -> None:
    defaults = ReddeningParams()
    assert find_preset("acs/wfc", "f606w").ratio == defaults.rband1
    assert find_preset("ACS/WFC", "F814W").ratio == defaults.rband2
    assert find_preset("ACS/WFC", "F606W").label == "ACS/WFC F606W (0.928)"
    with pytest.raises(KeyError, match="No extinction preset"):
        find_preset("ACS/WFC", "F999W")


def test_presets_are_unique_and_plausible() -> None:
    keys = [(p.instrument, p.filter) for p in EXTINCTION_PRESETS]
    assert len(keys) == len(set(keys))
    assert all(0.1 < p.ratio < 2.5 and p.source for p in EXTINCTION_PRESETS)
