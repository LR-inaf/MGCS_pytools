"""Tests of the GUI appearance preferences (theme and colormaps)."""

from pathlib import Path

import matplotlib as mpl
import pytest
from PySide6.QtCore import QSettings

from mgcs_pytools.gui.appearance import (
    LIGHT_STYLE,
    MEMBERSHIP_CMAPS,
    REDDENING_CMAPS,
    Appearance,
    colormap_combo,
    dark_style,
)
from mgcs_pytools.plotting._figure import foreground


@pytest.fixture
def settings(tmp_path: Path) -> QSettings:
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


def test_colormap_preferences_are_stored(qtbot, settings) -> None:
    appearance = Appearance(settings)
    assert appearance.membership_cmap == MEMBERSHIP_CMAPS[0]
    with qtbot.waitSignal(appearance.changed):
        appearance.set_membership_cmap("viridis")
    appearance.set_reddening_cmap("PuOr_r")
    reloaded = Appearance(settings)
    assert (reloaded.membership_cmap, reloaded.reddening_cmap) == ("viridis", "PuOr_r")

    settings.setValue("appearance/membership_cmap", "not-a-colormap")
    assert Appearance(settings).membership_cmap == MEMBERSHIP_CMAPS[0]


def test_theme_choice_is_stored_and_validated(qtbot, settings) -> None:
    with mpl.rc_context():  # the theme changes the global matplotlib style
        appearance = Appearance(settings)
        appearance.set_theme("dark")
        assert Appearance(settings).theme == "dark"
        appearance.set_theme("system")
        with pytest.raises(ValueError, match="Unknown theme"):
            appearance.set_theme("purple")


def test_dark_style_changes_the_default_plot_color() -> None:
    with mpl.rc_context(dark_style("#1e1e1e", "#e6e6e6")):
        assert foreground() == "#e6e6e6"
    with mpl.rc_context(LIGHT_STYLE):
        assert foreground() == "black"


def test_colormap_combo_lists_previews(qtbot) -> None:
    combo = colormap_combo(REDDENING_CMAPS, "BrBG_r")
    qtbot.addWidget(combo)
    assert combo.count() == len(REDDENING_CMAPS)
    assert combo.currentText() == "BrBG_r"
    assert not combo.itemIcon(0).isNull()
