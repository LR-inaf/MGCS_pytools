"""Step 5 of the photometric workflow: inspect, filter and export the results."""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any, Callable

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from mgcs_pytools import plotting
from mgcs_pytools.io import write_catalog
from mgcs_pytools.statistical_membership.config import PhotometricConfig

from ..appearance import (
    LIGHT_STYLE,
    MEMBERSHIP_CMAPS,
    REDDENING_CMAPS,
    Appearance,
    colormap_combo,
)
from ..script import python_script
from ..session import Session
from ..widgets.mpl_canvas import MplCanvas, apply_aspect
from .data_page import robust_cmd_limits

logger = logging.getLogger("mgcs_pytools.gui")
CATALOG_FILTER = (
    "CSV (*.csv);;Tab separated (*.tsv);;FITS (*.fits);;HDF5 (*.h5 *.hdf5);;All files (*)"
)
FIGURE_FORMATS = ("png", "pdf", "svg")
TABS = ("Overview", "Decontamination", "Spatial distribution", "Differential reddening")
EXPORT_SIZE = (11.0, 9.0)
EXPORT_SIZES = {"Differential reddening": (17.0, 6.0)}
THRESHOLD_TABS = {"Decontamination", "Spatial distribution"}


class ResultsPage(QWidget):
    """Plots of the membership with an adjustable threshold, and exports."""

    def __init__(self, appearance: Appearance | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.appearance = appearance
        self._result: pd.DataFrame | None = None
        self._parallel: pd.DataFrame | None = None
        self._session = Session()
        self._drawn: set[str] = set()
        self._redraw_timer = QTimer(self, singleShot=True, interval=300)
        self._redraw_timer.timeout.connect(self._on_threshold_settled)
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100)
        self.spin = QDoubleSpinBox(minimum=0.0, maximum=1.0, singleStep=0.05, decimals=2)
        tip = (
            "Stars with membership above this value are counted as members in the plots "
            "and in the filtered export. It does not change the computed membership."
        )
        self.slider.setToolTip(tip)
        self.spin.setToolTip(tip)
        self.slider.valueChanged.connect(lambda v: self.spin.setValue(v / 100))
        self.spin.valueChanged.connect(self._on_threshold)
        self.count = QLabel()
        top = QHBoxLayout()
        top.addWidget(QLabel("Membership threshold:"))
        top.addWidget(self.slider, stretch=1)
        top.addWidget(self.spin)
        top.addWidget(self.count)
        self.membership_cmap = colormap_combo(
            MEMBERSHIP_CMAPS, self.appearance.membership_cmap if self.appearance else None
        )
        self.membership_cmap.setToolTip("Colormap of the membership (0 = field, 1 = member).")
        self.reddening_cmap = colormap_combo(
            REDDENING_CMAPS, self.appearance.reddening_cmap if self.appearance else None
        )
        self.reddening_cmap.setToolTip(
            "Colormap of the differential reddening map (diverging maps keep zero in the middle)."
        )
        for combo in (self.membership_cmap, self.reddening_cmap):
            combo.currentTextChanged.connect(self._on_cmap)
        top.addSpacing(16)
        top.addWidget(QLabel("Membership colors:"))
        top.addWidget(self.membership_cmap)
        top.addWidget(QLabel("Reddening colors:"))
        top.addWidget(self.reddening_cmap)

        self.tabs = QTabWidget()
        self.canvases: dict[str, MplCanvas] = {}
        for name in TABS:
            canvas = MplCanvas()
            self.canvases[name] = canvas
            self.tabs.addTab(canvas, name)
        self.tabs.currentChanged.connect(lambda _: self._draw_current())

        self.only_members = QCheckBox("Only stars above the threshold")
        self.only_members.setToolTip("Export only the members instead of every target star.")
        self.export_catalog_button = QPushButton("Export catalog…")
        self.export_catalog_button.setToolTip(
            "Target catalog with the columns membership, delta_ebv and the reddening-"
            "corrected magnitudes (<band>_drcorr)."
        )
        self.export_catalog_button.clicked.connect(self.export_catalog_dialog)
        self.figure_format = QComboBox()
        self.figure_format.addItems(FIGURE_FORMATS)
        self.figure_format.setToolTip("Format of the exported figures.")
        self.export_figures_button = QPushButton("Export figures…")
        self.export_figures_button.setToolTip(
            "Save every plot of this page in a folder, on a white background and with the "
            "aspect chosen in each tab."
        )
        self.export_figures_button.clicked.connect(self.export_figures_dialog)
        self.export_script_button = QPushButton("Export Python script…")
        self.export_script_button.setToolTip(
            "A script that repeats this analysis without the GUI (same catalogs, selections "
            "and parameters)."
        )
        self.export_script_button.clicked.connect(self.export_script_dialog)
        bottom = QHBoxLayout()
        for widget in (
            self.export_catalog_button,
            self.only_members,
            self.export_figures_button,
            self.figure_format,
            self.export_script_button,
        ):
            bottom.addWidget(widget)
        bottom.addStretch(1)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.tabs, stretch=1)
        layout.addLayout(bottom)
        self._set_enabled(False)

    def _set_enabled(self, enabled: bool) -> None:
        for widget in (
            self.slider,
            self.spin,
            self.export_catalog_button,
            self.export_figures_button,
            self.export_script_button,
        ):
            widget.setEnabled(enabled)

    # ------------------------------------------------------------------ data
    def set_result(self, result: pd.DataFrame, parallel: pd.DataFrame, session: Session) -> None:
        """Show the result of a run (``session`` holds the settings that produced it)."""
        self._result, self._parallel = result, parallel
        self._session = copy.deepcopy(session)
        self._drawn.clear()
        self._set_enabled(True)
        self.spin.setValue(self.config.member_threshold)
        self._update_count()
        self._draw_current()

    def has_result(self) -> bool:
        """True when a result is shown."""
        return self._result is not None

    @property
    def config(self) -> PhotometricConfig:
        """Configuration of the run shown."""
        return self._session.config

    def threshold(self) -> float:
        """Current membership threshold."""
        return float(self.spin.value())

    def members(self) -> np.ndarray:
        """Mask of the stars above the threshold."""
        assert self._result is not None
        return (self._result["membership"] > self.threshold()).to_numpy()

    # ------------------------------------------------------------------ threshold
    def _on_threshold(self, value: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(round(value * 100))
        self.slider.blockSignals(False)
        self._update_count()
        self._drawn -= THRESHOLD_TABS
        self._redraw_timer.start()

    def _on_threshold_settled(self) -> None:
        self._draw_current()

    def _update_count(self) -> None:
        if self._result is None:
            self.count.setText("")
            return
        n = int(self.members().sum())
        self.count.setText(f"{n:,} of {len(self._result):,} stars ({n / len(self._result):.0%})")

    # ------------------------------------------------------------------ plots
    def _draw_current(self) -> None:
        self.draw_tab(TABS[self.tabs.currentIndex()])

    def draw_tab(self, name: str) -> Figure | None:
        """Draw a tab if needed; return its figure."""
        canvas = self.canvases[name]
        if self._result is None:
            return None
        if name in self._drawn:
            return canvas.figure
        fig = canvas.clear()
        try:
            self._painters()[name](fig)
        except (KeyError, ValueError) as exc:
            fig.clear()
            fig.text(0.5, 0.5, f"Cannot draw this plot:\n{exc}", ha="center", va="center")
        canvas.draw()
        self._drawn.add(name)
        return fig

    def _painters(self) -> dict[str, Callable[[Figure], object]]:
        return {
            "Overview": self._draw_overview,
            "Decontamination": self._draw_decontamination,
            "Spatial distribution": self._draw_spatial,
            "Differential reddening": self._draw_reddening,
        }

    def _bands(self) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, dict[str, Any]]:
        """Corrected target bands, field bands and their labels."""
        assert self._result is not None and self._parallel is not None
        c = self.config.columns
        b1, b2 = self._result[c.target_band1 + "_drcorr"], self._result[c.target_band2 + "_drcorr"]
        f1, f2 = self._parallel[c.field_band1], self._parallel[c.field_band2]
        labels: dict[str, Any] = {"blabel": c.target_band1, "vlabel": c.target_band2}
        return b1, b2, f1, f2, labels

    def _limits(self) -> dict[str, Any]:
        b1, b2, *_ = self._bands()
        return robust_cmd_limits(b1, b2)

    def _draw_overview(self, fig: Figure) -> None:
        assert self._result is not None
        b1, b2, f1, f2, labels = self._bands()
        plotting.plot_membership_overview(
            b1, b2, f1, f2, self._result["membership"], fig=fig,
            cmd_cmap=self.membership_cmap.currentText(), **labels, **self._limits(),
        )  # fmt: skip

    def _draw_decontamination(self, fig: Figure) -> None:
        assert self._result is not None
        b1, b2, f1, f2, labels = self._bands()
        plotting.plot_decontamination_snapshot(
            b1, b2, f1, f2, self._result["membership"], self.threshold(), fig=fig,
            **labels, **self._limits(),
        )  # fmt: skip

    def _draw_spatial(self, fig: Figure) -> None:
        assert self._result is not None
        c = self.config
        plotting.plot_spatial_membership(
            self._result[c.columns.ra], self._result[c.columns.dec],
            self._result["membership"], self.threshold(),
            frame=c.coordinate_frame, center=c.center, fig=fig,
        )  # fmt: skip

    def _draw_reddening(self, fig: Figure) -> None:
        """Reddening map and the CMD before and after the correction."""
        assert self._result is not None
        c = self.config
        grid = fig.add_gridspec(1, 3, width_ratios=(1.3, 1, 1))
        ax = fig.add_subplot(grid[0])
        plotting.plot_reddening_map(
            self._result[c.columns.ra], self._result[c.columns.dec],
            ra0=c.center[0] if c.center else None,
            dec0=c.center[1] if c.center else None, delta_E_B_V=self._result["delta_ebv"], ax=ax,
            frame=c.coordinate_frame, cmap=self.reddening_cmap.currentText(),
        )  # fmt: skip
        ax.set_title("Differential reddening map")
        b1, b2, _, _, labels = self._bands()
        plotting.plot_reddening_correction(
            self._result[c.columns.target_band1], self._result[c.columns.target_band2], b1, b2,
            axes=(fig.add_subplot(grid[1]), fig.add_subplot(grid[2])), **labels,
            **self._limits(),
        )  # fmt: skip

    def _on_cmap(self) -> None:
        if self.appearance is not None:
            self.appearance.set_membership_cmap(self.membership_cmap.currentText())
            self.appearance.set_reddening_cmap(self.reddening_cmap.currentText())
        else:
            self.refresh_plots()

    def refresh_plots(self) -> None:
        """Redraw after a change of theme or colormap."""
        if self.appearance is not None:
            for combo, name in (
                (self.membership_cmap, self.appearance.membership_cmap),
                (self.reddening_cmap, self.appearance.reddening_cmap),
            ):
                combo.blockSignals(True)
                combo.setCurrentText(name)
                combo.blockSignals(False)
        self._drawn.clear()
        self._draw_current()

    # ------------------------------------------------------------------ exports
    def export_catalog(self, path: str | Path) -> Path:
        """Write the result (only members if requested) to ``path``."""
        assert self._result is not None
        df = self._result[self.members()] if self.only_members.isChecked() else self._result
        written = write_catalog(df, path, overwrite=True)
        logger.info("Catalog written: %s (%d stars)", written, len(df))
        return written

    def export_figures(self, folder: str | Path, fmt: str = "png") -> list[Path]:
        """Save every plot in ``folder``; return the written files."""
        written: list[Path] = []
        if self._result is None:
            return written
        painters = self._painters()
        with mpl.rc_context(LIGHT_STYLE):  # white background whatever the GUI theme
            for name in TABS:
                fig = Figure(figsize=EXPORT_SIZES.get(name, EXPORT_SIZE), layout="constrained")
                painters[name](fig)
                apply_aspect(fig, self.canvases[name].aspect())
                path = Path(folder) / f"{name.lower().replace(' ', '_')}.{fmt}"
                fig.savefig(path, dpi=200)
                written.append(path)
        logger.info("%d figures written to %s", len(written), folder)
        return written

    def export_script(self, path: str | Path, output: str | None = None) -> Path:
        """Write the Python script that repeats the analysis."""
        path = Path(path)
        output = output or str(path.with_name(path.stem + "_membership.csv"))
        path.write_text(python_script(self._session, output, path.name), encoding="utf-8")
        logger.info("Script written: %s", path)
        return path

    def export_catalog_dialog(self) -> None:
        """Ask for a file name and export the catalog."""
        path, _ = QFileDialog.getSaveFileName(self, "Export catalog", "", CATALOG_FILTER)
        if path:
            self._guarded(lambda: self.export_catalog(path))

    def export_figures_dialog(self) -> None:
        """Ask for a folder and export the figures."""
        folder = QFileDialog.getExistingDirectory(self, "Export figures to")
        if folder:
            self._guarded(lambda: self.export_figures(folder, self.figure_format.currentText()))

    def export_script_dialog(self) -> None:
        """Ask for a file name and export the script."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Python script", "membership.py", "Python (*.py)"
        )
        if path:
            self._guarded(lambda: self.export_script(path))

    def _guarded(self, action: Callable[[], object]) -> None:
        try:
            action()
        except (OSError, ValueError, ImportError) as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
