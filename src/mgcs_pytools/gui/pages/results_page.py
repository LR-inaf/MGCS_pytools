"""Step 5 of the photometric workflow: inspect, filter and export the results."""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any, Callable

import matplotlib as mpl
import numpy as np
import pandas as pd
import shapely
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from mgcs_pytools import plotting
from mgcs_pytools.io import write_catalog
from mgcs_pytools.statistical_membership.config import PhotometricConfig
from mgcs_pytools.statistical_membership.dr_correction import R_V
from mgcs_pytools.statistical_membership.dust import add_dereddened_magnitudes
from mgcs_pytools.statistical_membership.membership import project_catalog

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
from .run_page import RunDiagnostics

logger = logging.getLogger("mgcs_pytools.gui")
CATALOG_FILTER = (
    "CSV (*.csv);;Tab separated (*.tsv);;FITS (*.fits);;HDF5 (*.h5 *.hdf5);;All files (*)"
)
FIGURE_FORMATS = ("png", "pdf", "svg")
TABS = (
    "Overview",
    "Decontamination",
    "Spatial distribution",
    "Differential reddening",
    "Regions and grids",
)
REGIONS = "Regions and grids"
EXPORT_SIZE = (11.0, 9.0)
EXPORT_SIZES = {"Differential reddening": (17.0, 6.0), REGIONS: (18.0, 6.5)}
REGION_COLUMNS = (
    "Region",
    "Area [arcmin²]",
    "Target stars",
    "Expected field stars",
    "Voronoi cells",
    "Mean membership",
)
DEREDDENED_TABS = {"Overview", "Decontamination"}
THRESHOLD_TABS = {"Decontamination", "Spatial distribution"}


class ResultsPage(QWidget):
    """Plots of the membership with an adjustable threshold, and exports."""

    def __init__(self, appearance: Appearance | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.appearance = appearance
        self._result: pd.DataFrame | None = None
        self._parallel: pd.DataFrame | None = None
        self._session = Session()
        self._diagnostics = RunDiagnostics()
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
            self.tabs.addTab(self._regions_page(canvas) if name == REGIONS else canvas, name)
        self.tabs.currentChanged.connect(lambda _: self._draw_current())
        self.dereddened = QCheckBox("Dereddened CMDs")
        self.dereddened.setToolTip(
            "Subtract the foreground extinction from the CMDs of the Overview and "
            "Decontamination tabs. Set E(B-V) in step 2."
        )
        self.dereddened.setEnabled(False)
        self.dereddened.toggled.connect(self._on_dereddened)
        self.tabs.setCornerWidget(self.dereddened)

        self.only_members = QCheckBox("Only stars above the threshold")
        self.only_members.setToolTip("Export only the members instead of every target star.")
        self.export_catalog_button = QPushButton("Export catalog…")
        self.export_catalog_button.setToolTip(
            "Target catalog with the columns membership, delta_ebv and the reddening-"
            "corrected magnitudes (<band>_drcorr), plus the dereddened ones (<band>_0) when the "
            "foreground E(B-V) is set in step 2."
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
    def _regions_page(self, canvas: MplCanvas) -> QWidget:
        """Spatial regions, Voronoi grid of a region and reference stars, with a table."""
        self.region_combo = QComboBox()
        self.region_combo.setToolTip("Region whose CMD and Voronoi grid are shown (or click it).")
        self.region_combo.currentIndexChanged.connect(self._on_region)
        self.show_field = QCheckBox("Field stars")
        self.show_field.setToolTip("Overlay the parallel-field stars on the CMD of the region.")
        self.show_field.toggled.connect(self._on_region)
        self.regions_note = QLabel(wordWrap=True)
        row = QHBoxLayout()
        row.addWidget(QLabel("Region:"))
        row.addWidget(self.region_combo)
        row.addWidget(self.show_field)
        row.addWidget(self.regions_note, stretch=1)
        self.region_table = QTableWidget(0, len(REGION_COLUMNS))
        self.region_table.setHorizontalHeaderLabels(list(REGION_COLUMNS))
        self.region_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.region_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.region_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.region_table.setMaximumHeight(190)
        self.region_table.cellClicked.connect(lambda r, _: self.region_combo.setCurrentIndex(r))
        canvas.canvas.mpl_connect("button_press_event", self._on_map_click)
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(row)
        column.addWidget(canvas, stretch=1)
        column.addWidget(self.region_table)
        return page

    def set_result(
        self,
        result: pd.DataFrame,
        parallel: pd.DataFrame,
        session: Session,
        diagnostics: RunDiagnostics | None = None,
    ) -> None:
        """Show the result of a run (``session`` holds the settings that produced it,
        ``diagnostics`` the grids and reference stars of its last iteration)."""
        self._result, self._parallel = result, parallel
        self._session = copy.deepcopy(session)
        self._diagnostics = diagnostics or RunDiagnostics()
        self._fill_regions()
        self._drawn.clear()
        r = self.config.reddening
        self.set_foreground(r.ebv_foreground, r.ebv_source)
        self._set_enabled(True)
        self.spin.setValue(self.config.member_threshold)
        self._update_count()
        self._draw_current()

    def set_foreground(self, ebv: float | None, source: str) -> None:
        """Foreground E(B-V) of the plots and exports (it does not change the membership)."""
        r = self.config.reddening
        changed = ebv != r.ebv_foreground
        r.ebv_foreground, r.ebv_source = ebv, source
        self.dereddened.setEnabled(ebv is not None)
        if ebv is None:
            self.dereddened.setChecked(False)
        elif changed and self.dereddened.isChecked():
            self._on_dereddened()

    def _on_dereddened(self) -> None:
        self._drawn -= DEREDDENED_TABS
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

    # ------------------------------------------------------------------ regions and grids
    def _fill_regions(self) -> None:
        """Region selector, table of the regions and note on the grids."""
        d, result = self._diagnostics, self._result
        assert result is not None
        self.region_combo.blockSignals(True)
        self.region_combo.clear()
        self.region_combo.addItems([str(i + 1) for i in range(len(d.regions))])
        self.region_combo.blockSignals(False)
        grids = self.config.grid_realizations
        self.regions_note.setText(
            f"Iteration {d.iteration}"
            + (f" · one of the {grids} averaged grids of each region" if grids > 1 else "")
            if d.regions
            else "No regions recorded for this result."
        )
        c = self.config
        field_area = (c.parallel_fov or 0.0) * 3600.0**2  # arcsec^2
        n_field = 0 if self._parallel is None else len(self._parallel)
        self.region_table.setRowCount(len(d.regions))
        for i, region in enumerate(d.regions):
            index = d.group_index.get(i)
            members = result.loc[index, "membership"] if index is not None else pd.Series()
            grid = d.grids.get(i)
            expected = n_field * region.area / field_area if field_area else float("nan")
            values = [
                str(i + 1),
                f"{region.area / 3600:.2f}",
                f"{len(members):,}",
                f"{expected:,.0f}",
                "" if grid is None else f"{len(grid.points_in_regions):,}",
                "" if members.empty else f"{members.mean():.2f}",
            ]
            for col, value in enumerate(values):
                self.region_table.setItem(i, col, QTableWidgetItem(value))

    def _on_region(self) -> None:
        self.region_table.selectRow(self.region_combo.currentIndex())
        self._drawn.discard(REGIONS)
        self._draw_current()

    def _on_map_click(self, event: Any) -> None:
        """Select the region clicked on the map."""
        if event.inaxes is None or event.inaxes is not getattr(self, "_regions_map", None):
            return
        point = shapely.Point(event.xdata, event.ydata)
        for i, region in enumerate(self._diagnostics.regions):
            if region.contains(point):
                self.region_combo.setCurrentIndex(i)
                return

    def _draw_regions(self, fig: Figure) -> None:
        """Regions on the sky, CMD grid of the selected region, reference stars."""
        assert self._result is not None
        d, c = self._diagnostics, self.config
        if not d.regions:
            raise ValueError("this result has no recorded regions (run the analysis again)")
        k = max(0, self.region_combo.currentIndex())
        grid_spec = fig.add_gridspec(1, 3, width_ratios=(1.1, 1, 1))
        ax_map = fig.add_subplot(grid_spec[0])
        xi, eta = project_catalog(
            self._result, c.columns.ra, c.columns.dec, c.coordinate_frame, c.coordinate_scale,
            c.center,
        )  # fmt: skip
        field_stars = None
        if c.field_selection.is_spatial and self._parallel is not None:  # same sky area
            field_stars = project_catalog(
                self._parallel, c.columns.ra, c.columns.dec, c.coordinate_frame,
                c.coordinate_scale, c.center,
            )  # fmt: skip
        plotting.plot_spatial_regions(
            xi, eta, d.regions, highlight=k, frame=c.coordinate_frame, ax=ax_map,
            field=field_stars,
        )  # fmt: skip
        self._regions_map = ax_map
        ax_grid = fig.add_subplot(grid_spec[1])
        grid = d.grids.get(k)
        if grid is not None:
            field = None
            if self.show_field.isChecked() and self._parallel is not None:
                f1, f2 = (self._parallel[band] for band in c.field_bands())
                field = np.column_stack((f1 - f2, f1))
            plotting.plot_region_grid(
                grid, field_points=field, ax=ax_grid, blabel=c.columns.target_band1,
                vlabel=c.columns.target_band2,
            )  # fmt: skip
        ax_grid.set_title(f"Region {k + 1}: Voronoi grid")
        ax_ref = fig.add_subplot(grid_spec[2])
        dr = d.reddening
        n_region = 0
        if dr is not None and len(dr.abscissa):
            plotting.plot_rotated_cmd(
                dr.abscissa, dr.ordinate, roi=dr.roi, fiducial=dr.fiducial, ax=ax_ref
            )
            ref = np.asarray(dr.reference_index)
            # the references are shared by the whole field: each star is corrected with its
            # nearest ones on the sky, so the stars of a region use mostly those inside it
            inside = shapely.contains_xy(d.regions[k], xi[ref], eta[ref])
            n_region = int(inside.sum())
            ax_ref.scatter(
                dr.abscissa[ref[~inside]], dr.ordinate[ref[~inside]], s=1, lw=0,
                c="tab:orange", alpha=0.15, label="other reference stars",
            )  # fmt: skip
            ax_ref.scatter(
                dr.abscissa[ref[inside]], dr.ordinate[ref[inside]], s=2, lw=0, c="tab:orange",
                label=f"reference stars in region {k + 1}",
            )  # fmt: skip
            ax_ref.legend(loc="lower left", markerscale=5, fontsize=8)
            ys = np.asarray(dr.roi.exterior.coords)[:, 1]
            span = ys.max() - ys.min()
            ax_ref.set_ylim(ys.max() + 2 * span, ys.min() - 2 * span)
            xs = dr.abscissa[ref]
            ax_ref.set_xlim(np.percentile(xs, 0.5) - 1, np.percentile(xs, 99.5) + 1)
        total = 0 if dr is None else dr.n_reference
        ax_ref.set_title(f"Reference stars\n{n_region:,} of {total:,} in region {k + 1}")

    def _painters(self) -> dict[str, Callable[[Figure], object]]:
        return {
            "Overview": self._draw_overview,
            "Decontamination": self._draw_decontamination,
            "Spatial distribution": self._draw_spatial,
            "Differential reddening": self._draw_reddening,
            REGIONS: self._draw_regions,
        }

    def _bands(self) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, dict[str, Any]]:
        """Corrected target bands, field bands and their labels."""
        assert self._result is not None and self._parallel is not None
        c = self.config.columns
        b1, b2 = self._result[c.target_band1 + "_drcorr"], self._result[c.target_band2 + "_drcorr"]
        f1, f2 = (self._parallel[band] for band in self.config.field_bands())
        labels: dict[str, Any] = {"blabel": c.target_band1, "vlabel": c.target_band2}
        return b1, b2, f1, f2, labels

    def _cmd_bands(self) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, dict[str, Any]]:
        """Like :meth:`_bands`, without the foreground extinction if requested."""
        b1, b2, f1, f2, labels = self._bands()
        r = self.config.reddening
        if self.dereddened.isChecked() and r.ebv_foreground is not None:
            a1, a2 = (R_V * ratio * r.ebv_foreground for ratio in (r.rband1, r.rband2))
            b1, b2, f1, f2 = b1 - a1, b2 - a2, f1 - a1, f2 - a2
            labels = {key: f"{name}_0" for key, name in labels.items()}
        return b1, b2, f1, f2, labels

    @staticmethod
    def _limits(band1: pd.Series, band2: pd.Series) -> dict[str, Any]:
        return dict(robust_cmd_limits(band1, band2))

    def _draw_overview(self, fig: Figure) -> None:
        assert self._result is not None
        b1, b2, f1, f2, labels = self._cmd_bands()
        plotting.plot_membership_overview(
            b1, b2, f1, f2, self._result["membership"], fig=fig,
            cmd_cmap=self.membership_cmap.currentText(), **labels, **self._limits(b1, b2),
        )  # fmt: skip

    def _draw_decontamination(self, fig: Figure) -> None:
        assert self._result is not None
        b1, b2, f1, f2, labels = self._cmd_bands()
        plotting.plot_decontamination_snapshot(
            b1, b2, f1, f2, self._result["membership"], self.threshold(), fig=fig,
            **labels, **self._limits(b1, b2),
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
            **self._limits(b1, b2),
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
        if self.config.reddening.ebv_foreground is not None:
            df = add_dereddened_magnitudes(df, self.config)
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
