"""Step 4 of the proper-motion workflow: posterior, memberships and exports."""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Callable

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from numpy.typing import NDArray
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
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from mgcs_pytools import plotting
from mgcs_pytools.io import write_catalog
from mgcs_pytools.mcmc.config import (
    AUTOCORR_FACTOR,
    PAR_PER_COMP,
    MixtureConfig,
    autocorrelation_time,
    save_chain,
    summary_to_latex,
)

from ..appearance import LIGHT_STYLE, MEMBERSHIP_CMAPS, Appearance, colormap_combo
from ..script import kinematics_script
from ..session import Session
from ..widgets.mpl_canvas import MplCanvas, apply_aspect
from ..workers import FunctionWorker, run_in_background
from .data_page import robust_limits
from .model_page import component_color
from .run_page import MixtureRun

logger = logging.getLogger("mgcs_pytools.gui")
TABS = ("Traces", "Corner", "Vector point diagram")
VPD = "Vector point diagram"
VPD_LAYERS = {
    "points": ("Points", "The stars of the fit.", True),
    "membership": (
        "Membership colors",
        "Color the stars by their membership to the selected component, with a color bar.",
        True,
    ),
    "marginals": (
        "Marginal distributions",
        "Histograms of the data along each axis with the distributions of the components "
        "(5th-95th percentile bands of the posterior).",
        True,
    ),
    "contours": (
        "Component contours",
        "Ellipses at 1, 2 and 3 standard deviations of every component (posterior medians, "
        "intrinsic dispersions).",
        False,
    ),
}
"""Layers of the vector point diagram: (label, tooltip, shown by default)."""
CATALOG_FILTER = (
    "CSV (*.csv);;Tab separated (*.tsv);;FITS (*.fits);;HDF5 (*.h5 *.hdf5);;All files (*)"
)
CHAIN_FILTER = "MCMC chains (*.h5);;All files (*)"
TABLE_FILTER = "LaTeX tabular (*.tex);;CSV (*.csv);;Tab separated (*.tsv)"
FIGURE_FORMATS = ("png", "pdf", "svg")
EXPORT_SIZE = (10.0, 9.0)


def column_name(component: str) -> str:
    """Catalog column of the membership to a component, e.g. ``membership_cluster``."""
    return "membership_" + "_".join(component.split())


def compute_posterior(
    chain: NDArray, config: MixtureConfig, data: NDArray, burnin: int, thin: int
) -> tuple[NDArray, NDArray]:
    """Posterior samples (fixed and linked parameters set) and memberships (ncomp, N)."""
    flat = config.effective_chain(chain[burnin::thin].reshape(-1, chain.shape[-1]))
    return flat, config.membership(flat, data)


class McmcResultsPage(QWidget):
    """Parameters, diagnostic plots and memberships of a mixture fit."""

    def __init__(self, appearance: Appearance | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.appearance = appearance
        self._run: MixtureRun | None = None
        self._stars: pd.DataFrame | None = None
        self._data: NDArray | None = None
        self._session = Session()
        self._flat: NDArray | None = None
        self._membership: NDArray | None = None
        self._workers: set[FunctionWorker] = set()
        self._generation = 0
        self._drawn: set[str] = set()
        self._recompute_timer = QTimer(self, singleShot=True, interval=500)
        self._recompute_timer.timeout.connect(self.recompute)
        self._redraw_timer = QTimer(self, singleShot=True, interval=300)
        self._redraw_timer.timeout.connect(self._on_threshold_settled)
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        self.burnin = QSpinBox(minimum=0, maximum=10_000_000)
        self.burnin.setToolTip(
            "Initial steps discarded: check in the traces that the walkers have settled."
        )
        self.thin = QSpinBox(minimum=1, maximum=100_000)
        self.thin.setToolTip("Keep one step every 'thin'.")
        for spin in (self.burnin, self.thin):
            spin.valueChanged.connect(lambda _: self._recompute_timer.start())
        self.component = QComboBox()
        self.component.setToolTip("Component whose membership colors the diagram and is counted.")
        self.component.currentIndexChanged.connect(self._on_component)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100)
        self.spin = QDoubleSpinBox(minimum=0.0, maximum=1.0, singleStep=0.05, decimals=2, value=0.8)
        tip = "Stars with membership above this value are counted as members of the component."
        self.slider.setToolTip(tip)
        self.spin.setToolTip(tip)
        self.slider.valueChanged.connect(lambda v: self.spin.setValue(v / 100))
        self.spin.valueChanged.connect(self._on_threshold)
        self.count = QLabel()
        top = QHBoxLayout()
        for label, widget in (
            ("Burn-in:", self.burnin),
            ("Thin:", self.thin),
            ("Component:", self.component),
        ):
            top.addWidget(QLabel(label))
            top.addWidget(widget)
        top.addSpacing(12)
        top.addWidget(QLabel("Membership threshold:"))
        top.addWidget(self.slider, stretch=1)
        top.addWidget(self.spin)
        top.addWidget(self.count)
        self.membership_cmap = colormap_combo(
            MEMBERSHIP_CMAPS, self.appearance.membership_cmap if self.appearance else None
        )
        self.membership_cmap.setToolTip("Colormap of the membership in the diagram.")
        self.membership_cmap.currentTextChanged.connect(self._on_cmap)
        top.addSpacing(12)
        top.addWidget(QLabel("Membership colors:"))
        top.addWidget(self.membership_cmap)
        self.status = QLabel(textFormat=Qt.TextFormat.RichText)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Component", "Parameter", "Median", "−", "+"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.export_table_button = QPushButton("Export table…")
        self.export_table_button.setToolTip(
            "Save the parameter table as CSV, TSV or a LaTeX tabular (.tex) for a paper."
        )
        self.export_table_button.clicked.connect(self.export_table_dialog)
        table_page = QWidget()
        table_layout = QVBoxLayout(table_page)
        table_layout.addWidget(self.table)
        table_buttons = QHBoxLayout()
        table_buttons.addWidget(self.export_table_button)
        table_buttons.addStretch(1)
        table_layout.addLayout(table_buttons)
        self.tabs = QTabWidget()
        self.tabs.addTab(table_page, "Parameters")
        self.canvases: dict[str, MplCanvas] = {}
        for name in TABS:
            canvas = MplCanvas()
            self.canvases[name] = canvas
            self.tabs.addTab(self._vpd_page(canvas) if name == VPD else canvas, name)
        self.tabs.currentChanged.connect(lambda _: self._draw_current())

        self.export_catalog_button = QPushButton("Export catalog…")
        self.export_catalog_button.setToolTip(
            "The stars of the fit with one membership column per component (membership_<name>)."
        )
        self.export_catalog_button.clicked.connect(self.export_catalog_dialog)
        self.figure_format = QComboBox()
        self.figure_format.addItems(FIGURE_FORMATS)
        self.export_figures_button = QPushButton("Export figures…")
        self.export_figures_button.setToolTip("Save every plot in a folder, on a white background.")
        self.export_figures_button.clicked.connect(self.export_figures_dialog)
        self.export_chain_button = QPushButton("Save chain…")
        self.export_chain_button.setToolTip(
            "Save the chain and the model (HDF5), to reload it in step 3."
        )
        self.export_chain_button.clicked.connect(self.export_chain_dialog)
        self.export_script_button = QPushButton("Export Python script…")
        self.export_script_button.setToolTip("A script that repeats the fit without the GUI.")
        self.export_script_button.clicked.connect(self.export_script_dialog)
        bottom = QHBoxLayout()
        for export_widget in (
            self.export_catalog_button,
            self.export_figures_button,
            self.figure_format,
            self.export_chain_button,
            self.export_script_button,
        ):
            bottom.addWidget(export_widget)
        bottom.addStretch(1)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.status)
        layout.addWidget(self.tabs, stretch=1)
        layout.addLayout(bottom)
        self._set_enabled(False)

    def _vpd_page(self, canvas: MplCanvas) -> QWidget:
        """The diagram with a row of check boxes for its layers."""
        self.layers: dict[str, QCheckBox] = {}
        row = QHBoxLayout()
        row.addWidget(QLabel("Show:"))
        for key, (label, tip, checked) in VPD_LAYERS.items():
            box = QCheckBox(label)
            box.setToolTip(tip)
            box.setChecked(checked)
            box.toggled.connect(self._on_layers)
            self.layers[key] = box
            row.addWidget(box)
        row.addStretch(1)
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(row)
        column.addWidget(canvas, stretch=1)
        return page

    def _on_layers(self) -> None:
        self.layers["membership"].setEnabled(self.layers["points"].isChecked())
        self._drawn.discard(VPD)
        self._draw_current()

    def _set_enabled(self, enabled: bool) -> None:
        for widget in (
            self.export_table_button,
            self.export_catalog_button,
            self.export_figures_button,
            self.export_chain_button,
            self.export_script_button,
        ):
            widget.setEnabled(enabled)

    # ------------------------------------------------------------------ data
    def set_result(
        self, run: MixtureRun, stars: pd.DataFrame, data: NDArray, session: Session
    ) -> None:
        """Show a fit; ``stars`` and ``data`` are the stars used, ``session`` the settings."""
        self._run, self._stars, self._data = run, stars, data
        self._session = copy.deepcopy(session)
        self._session.mixture = copy.deepcopy(run.config)
        steps = run.chain.shape[0]
        for spin, value in (
            (self.burnin, min(run.config.burnin, steps - 1)),
            (self.thin, run.config.thin),
        ):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        self.burnin.setMaximum(max(0, steps - 1))
        self.component.blockSignals(True)
        self.component.clear()
        self.component.addItems([c.name for c in run.config.components])
        self.component.blockSignals(False)
        self.recompute()

    def has_result(self) -> bool:
        """True when a fit is shown."""
        return self._run is not None

    @property
    def config(self) -> MixtureConfig:
        """Configuration of the fit shown (with the current burn-in and thinning)."""
        assert self._run is not None
        config = copy.deepcopy(self._run.config)
        config.burnin, config.thin = self.burnin.value(), self.thin.value()
        return config

    def recompute(self) -> None:
        """Posterior samples and memberships for the current burn-in and thinning."""
        if self._run is None or self._data is None:
            return
        if self.burnin.value() >= self._run.chain.shape[0]:
            self.status.setText(
                "<span style='color:#c62828'>The burn-in removes every step.</span>"
            )
            return
        self.status.setText("Computing the memberships…")
        self._generation += 1
        generation = self._generation
        worker = run_in_background(
            compute_posterior, self._run.chain, self._run.config, self._data,
            self.burnin.value(), self.thin.value(),
            on_failed=lambda m: self.status.setText(m),
        )  # fmt: skip
        self._workers.add(worker)  # keep it alive until it reports
        worker.signals.finished.connect(lambda r: self._on_posterior(r, generation, worker))

    def is_busy(self) -> bool:
        """True while memberships are being computed."""
        return bool(self._workers)

    def _on_posterior(
        self, result: tuple[NDArray, NDArray], generation: int, worker: FunctionWorker
    ) -> None:
        self._workers.discard(worker)
        if generation != self._generation:
            return  # superseded by a newer burn-in or thinning
        self._flat, self._membership = result
        assert self._run is not None
        n = len(self._flat)
        stopped = " (stopped run)" if self._run.stopped else ""
        self.status.setText(
            f"{n:,} posterior samples from {self._run.chain.shape[0]:,} steps{stopped}. "
            + self._convergence_text()
        )
        self._fill_table()
        self._update_count()
        self._set_enabled(True)
        self._drawn.clear()
        self._draw_current()

    def _convergence_text(self) -> str:
        """Autocorrelation time of the chain after the burn-in, with emcee's advice."""
        assert self._run is not None
        tau = autocorrelation_time(self._run.chain, self.burnin.value())
        if not np.isfinite(tau).any():
            return ""
        longest = float(np.nanmax(tau))
        length = (self._run.chain.shape[0] - self.burnin.value()) / longest
        text = (
            f"Autocorrelation time up to {longest:.0f} steps: the chain after the burn-in "
            f"spans {length:.0f} times it"
        )
        if length < AUTOCORR_FACTOR:
            return (
                f"<span style='color:#b36b00'>{text} (at least {AUTOCORR_FACTOR} recommended: "
                "run more steps).</span>"
            )
        return text + "."

    def memberships(self) -> pd.DataFrame | None:
        """Membership of every star to every component (one column per component)."""
        if self._membership is None or self._stars is None or self._run is None:
            return None
        names = [column_name(c.name) for c in self._run.config.components]
        return pd.DataFrame(self._membership.T, index=self._stars.index, columns=names)

    def summary(self) -> pd.DataFrame | None:
        """Posterior summary of every parameter."""
        if self._flat is None:
            return None
        return self.config.summary(self._flat)

    # ------------------------------------------------------------------ table and counts
    def _fill_table(self) -> None:
        summary = self.summary()
        if summary is None:
            return
        self.table.setRowCount(len(summary))
        for row, r in enumerate(summary.itertuples()):
            values = [r.component, r.parameter, f"{r.median:.4g}"]
            values += ["fixed", ""] if r.fixed else [f"{r.err_minus:.2g}", f"{r.err_plus:.2g}"]
            for col, value in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(value))

    def threshold(self) -> float:
        """Current membership threshold."""
        return float(self.spin.value())

    def _on_threshold(self, value: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(round(value * 100))
        self.slider.blockSignals(False)
        self._update_count()
        self._drawn.discard("Vector point diagram")
        self._redraw_timer.start()

    def _on_component(self) -> None:
        self._update_count()
        self._drawn -= {"Corner", "Vector point diagram"}
        self._draw_current()

    def _on_threshold_settled(self) -> None:
        self._draw_current()

    def _update_count(self) -> None:
        if self._membership is None:
            self.count.setText("")
            return
        k = max(0, self.component.currentIndex())
        n = int((self._membership[k] > self.threshold()).sum())
        total = self._membership.shape[1]
        self.count.setText(f"{n:,} of {total:,} stars ({n / total:.0%})")

    # ------------------------------------------------------------------ plots
    def _draw_current(self) -> None:
        index = self.tabs.currentIndex()
        if index > 0:
            self.draw_tab(TABS[index - 1])

    def draw_tab(self, name: str) -> Figure | None:
        """Draw a plot tab if needed; return its figure."""
        if self._flat is None or self._run is None:
            return None
        canvas = self.canvases[name]
        if name in self._drawn:
            return canvas.figure
        fig = canvas.clear()
        self._painters()[name](fig)
        canvas.draw()
        self._drawn.add(name)
        return fig

    def _painters(self) -> dict[str, Callable[[Figure], object]]:
        return {
            "Traces": self._draw_traces,
            "Corner": self._draw_corner,
            "Vector point diagram": self._draw_vpd,
        }

    def _draw_traces(self, fig: Figure) -> None:
        assert self._run is not None
        config = self._run.config
        plotting.traceplots(
            config.effective_chain(self._run.chain), burnin=self.burnin.value(),
            labels=config.parameter_names(), title="", fig=fig,
        )  # fmt: skip

    def _draw_corner(self, fig: Figure) -> None:
        """Free parameters and fraction of the selected component."""
        assert self._run is not None and self._flat is not None
        config = self._run.config
        k = max(0, self.component.currentIndex())
        summary = config.summary(self._flat)
        own = summary[(summary.component == config.components[k].name) & ~summary.fixed]
        columns, labels = [], []
        for r in own.itertuples():
            if r.parameter == "fraction":
                fractions = self._flat[:, PAR_PER_COMP * config.ncomp :]
                value = fractions[:, k] if k < config.ncomp - 1 else 1 - fractions.sum(axis=1)
            else:
                value = self._flat[
                    :,
                    PAR_PER_COMP * k
                    + ("mu_x", "mu_y", "sigma_x", "sigma_y", "rho").index(r.parameter),
                ]
            columns.append(value)
            labels.append(r.parameter)
        plotting.plot_corner(
            np.column_stack(columns), labels=labels, title=config.components[k].name, fig=fig,
            max_n_ticks=3, labelpad=0.15,
        )  # fmt: skip

    def _draw_vpd(self, fig: Figure) -> None:
        assert self._run is not None and self._flat is not None and self._data is not None
        assert self._membership is not None
        config = self._run.config
        k = max(0, self.component.currentIndex())
        x, y = self._data[:, 0], self._data[:, 1]
        cmap = self.membership_cmap.currentText()
        plotting.plot_vpd_and_mdist_component(
            x, y, self._flat, membership=self._membership[k], ncomp=config.ncomp,
            component_labels=[c.name for c in config.components],
            component_colors=[component_color(i) for i in range(config.ncomp)],
            vpd_xlabel=config.columns.x, vpd_ylabel=config.columns.y,
            xlim=robust_limits(x), ylim=robust_limits(y), membership_cmap=cmap, fig=fig,
            show_points=self.layers["points"].isChecked(),
            show_membership=self.layers["membership"].isChecked(),
            show_marginals=self.layers["marginals"].isChecked(),
            show_contours=self.layers["contours"].isChecked(),
        )  # fmt: skip

    def refresh_plots(self) -> None:
        """Redraw after a change of theme or colormap."""
        if self.appearance is not None:
            self.membership_cmap.blockSignals(True)
            self.membership_cmap.setCurrentText(self.appearance.membership_cmap)
            self.membership_cmap.blockSignals(False)
        self._drawn.clear()
        self._draw_current()

    # ------------------------------------------------------------------ exports
    def export_catalog(self, path: str | Path) -> Path:
        """Write the stars with their memberships."""
        memberships = self.memberships()
        assert memberships is not None and self._stars is not None
        df = pd.concat([self._stars, memberships], axis=1)
        written = write_catalog(df, path, overwrite=True)
        logger.info("Catalog written: %s (%d stars)", written, len(df))
        return written

    def export_figures(self, folder: str | Path, fmt: str = "png") -> list[Path]:
        """Save the parameter table (CSV) and every plot in ``folder``."""
        written: list[Path] = []
        summary = self.summary()
        if summary is None:
            return written
        table = Path(folder) / "parameters.csv"
        summary.to_csv(table, index=False)
        written.append(table)
        painters = self._painters()
        with mpl.rc_context(LIGHT_STYLE):
            for name in TABS:
                fig = Figure(
                    figsize=EXPORT_SIZE, layout="constrained" if name == "Traces" else None
                )
                painters[name](fig)
                apply_aspect(fig, self.canvases[name].aspect())
                path = Path(folder) / f"{name.lower().replace(' ', '_')}.{fmt}"
                fig.savefig(path, dpi=200)
                written.append(path)
        logger.info("%d files written to %s", len(written), folder)
        return written

    def export_table(self, path: str | Path) -> Path:
        """Write the parameter table: LaTeX for ``.tex``, TSV for ``.tsv``, CSV otherwise."""
        summary = self.summary()
        assert summary is not None
        path = Path(path)
        if path.suffix.lower() == ".tex":
            path.write_text(summary_to_latex(summary), encoding="utf-8")
        else:
            summary.to_csv(path, index=False, sep="	" if path.suffix.lower() == ".tsv" else ",")
        logger.info("Parameter table written: %s", path)
        return path

    def export_table_dialog(self) -> None:
        """Ask for a file name and export the parameter table."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Export parameter table", "parameters.tex", TABLE_FILTER
        )
        if path:
            self._guarded(lambda: self.export_table(path))

    def _on_cmap(self) -> None:
        if self.appearance is not None:
            self.appearance.set_membership_cmap(self.membership_cmap.currentText())
        else:
            self.refresh_plots()

    def export_chain(self, path: str | Path) -> Path:
        """Save the chain and its configuration (HDF5)."""
        assert self._run is not None
        return save_chain(path, self._run.chain, self.config)

    def export_script(self, path: str | Path, output: str | None = None) -> Path:
        """Write the Python script that repeats the fit."""
        path = Path(path)
        output = output or str(path.with_name(path.stem + "_membership.csv"))
        session = copy.deepcopy(self._session)
        session.mixture = self.config
        path.write_text(kinematics_script(session, output, path.name), encoding="utf-8")
        return path

    def export_catalog_dialog(self) -> None:
        """Ask for a file name and export the catalog."""
        path, _ = QFileDialog.getSaveFileName(self, "Export catalog", "", CATALOG_FILTER)
        if path:
            self._guarded(lambda: self.export_catalog(path))

    def export_figures_dialog(self) -> None:
        """Ask for a folder and export the plots."""
        folder = QFileDialog.getExistingDirectory(self, "Export figures to")
        if folder:
            self._guarded(lambda: self.export_figures(folder, self.figure_format.currentText()))

    def export_chain_dialog(self) -> None:
        """Ask for a file name and save the chain."""
        path, _ = QFileDialog.getSaveFileName(self, "Save chain", "chain.h5", CHAIN_FILTER)
        if path:
            self._guarded(lambda: self.export_chain(path))

    def export_script_dialog(self) -> None:
        """Ask for a file name and export the script."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Python script", "vpd_membership.py", "Python (*.py)"
        )
        if path:
            self._guarded(lambda: self.export_script(path))

    def _guarded(self, action: Callable[[], object]) -> None:
        try:
            action()
        except (OSError, ValueError, ImportError) as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
