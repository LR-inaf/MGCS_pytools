"""Appearance preferences: light/dark theme and colormaps, stored in the user settings."""

from __future__ import annotations

from typing import Any

import matplotlib as mpl
import numpy as np
from matplotlib.typing import RcKeyType
from PySide6.QtCore import QObject, QSettings, QSize, Qt, Signal
from PySide6.QtGui import QGuiApplication, QIcon, QImage, QPalette, QPixmap
from PySide6.QtWidgets import QComboBox

THEMES = {"system": "Follow the system", "light": "Light", "dark": "Dark"}
MEMBERSHIP_CMAPS = ("coolwarm", "RdYlBu_r", "viridis", "plasma", "cividis", "inferno", "turbo")
"""Colormaps offered for the membership (0 = field, 1 = member)."""
REDDENING_CMAPS = ("RdBu_r", "coolwarm", "PuOr_r", "BrBG_r", "PiYG_r", "seismic", "cividis")
"""Colormaps offered for the differential reddening maps (diverging around zero first)."""

STYLE_KEYS: tuple[RcKeyType, ...] = (
    "figure.facecolor",
    "axes.facecolor",
    "savefig.facecolor",
    "text.color",
    "axes.labelcolor",
    "axes.edgecolor",
    "xtick.color",
    "ytick.color",
    "legend.facecolor",
    "legend.edgecolor",
    "grid.color",
)
"""Matplotlib settings changed by the GUI themes."""

LIGHT_STYLE: dict[RcKeyType, Any] = {key: mpl.rcParamsDefault[key] for key in STYLE_KEYS}
"""Matplotlib defaults (light), also used for the exported figures."""


def dark_style(background: str, foreground: str) -> dict[RcKeyType, Any]:
    """Matplotlib style matching a dark window palette."""
    return {
        "figure.facecolor": background,
        "axes.facecolor": background,
        "savefig.facecolor": background,
        "text.color": foreground,
        "axes.labelcolor": foreground,
        "axes.edgecolor": "#9a9a9a",
        "xtick.color": foreground,
        "ytick.color": foreground,
        "legend.facecolor": "#2b2b2b",
        "legend.edgecolor": "#555555",
        "grid.color": "#444444",
    }


def is_dark() -> bool:
    """True when the application palette is dark."""
    return QGuiApplication.palette().color(QPalette.ColorRole.Window).lightness() < 128


def apply_matplotlib_style() -> None:
    """Make the matplotlib figures of the GUI match the palette of the application."""
    if is_dark():
        palette = QGuiApplication.palette()
        mpl.rcParams.update(
            dark_style(
                palette.color(QPalette.ColorRole.Window).name(),
                palette.color(QPalette.ColorRole.WindowText).name(),
            )
        )
    else:
        mpl.rcParams.update(LIGHT_STYLE)


def colormap_icon(name: str, width: int = 64, height: int = 12) -> QIcon:
    """Small horizontal gradient of a colormap, for combo boxes."""
    rgba = (mpl.colormaps[name](np.linspace(0, 1, width)) * 255).astype(np.uint8)
    pixels = np.ascontiguousarray(np.repeat(rgba[np.newaxis], height, axis=0))
    image = QImage(pixels.data, width, height, 4 * width, QImage.Format.Format_RGBA8888)
    return QIcon(QPixmap.fromImage(image.copy()))


def colormap_combo(names: tuple[str, ...], current: str | None = None) -> QComboBox:
    """Combo box listing colormaps with a gradient preview."""
    combo = QComboBox()
    combo.setIconSize(QSize(64, 12))
    for name in names:
        combo.addItem(colormap_icon(name), name)
    if current:
        combo.setCurrentText(current)
    return combo


class Appearance(QObject):
    """Theme and colormaps chosen by the user.

    Parameters
    ----------
    settings : QSettings
        Where the preferences are stored.

    Signals
    -------
    changed()
        Emitted when the theme (also the system one) or a colormap changes: the plots
        must be redrawn.
    """

    changed = Signal()

    def __init__(self, settings: QSettings, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.theme = self._read("appearance/theme", THEMES, "system")
        self.membership_cmap = self._read(
            "appearance/membership_cmap", MEMBERSHIP_CMAPS, MEMBERSHIP_CMAPS[0]
        )
        self.reddening_cmap = self._read(
            "appearance/reddening_cmap", REDDENING_CMAPS, REDDENING_CMAPS[0]
        )
        hints = QGuiApplication.styleHints()
        hints.colorSchemeChanged.connect(self._on_scheme_changed)

    def _read(self, key: str, allowed: Any, default: str) -> str:
        value = str(self.settings.value(key, default))
        return value if value in allowed else default

    def apply(self) -> None:
        """Apply the theme to Qt and matplotlib."""
        hints = QGuiApplication.styleHints()
        if self.theme == "system":
            hints.unsetColorScheme()
        else:
            scheme = Qt.ColorScheme.Dark if self.theme == "dark" else Qt.ColorScheme.Light
            hints.setColorScheme(scheme)
        apply_matplotlib_style()

    def set_theme(self, theme: str) -> None:
        """Change and store the theme."""
        if theme not in THEMES:
            raise ValueError(f"Unknown theme {theme!r}; use one of {tuple(THEMES)}.")
        self.theme = theme
        self.settings.setValue("appearance/theme", theme)
        self.apply()
        self.changed.emit()

    def set_membership_cmap(self, name: str) -> None:
        """Change and store the membership colormap."""
        if name != self.membership_cmap:
            self.membership_cmap = name
            self.settings.setValue("appearance/membership_cmap", name)
            self.changed.emit()

    def set_reddening_cmap(self, name: str) -> None:
        """Change and store the reddening colormap."""
        if name != self.reddening_cmap:
            self.reddening_cmap = name
            self.settings.setValue("appearance/reddening_cmap", name)
            self.changed.emit()

    def _on_scheme_changed(self) -> None:
        apply_matplotlib_style()
        self.changed.emit()
