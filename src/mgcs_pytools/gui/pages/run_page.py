"""Step 4 of the photometric workflow: run the pipeline with progress and live plots."""

from __future__ import annotations

import copy
import logging
import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from numpy.typing import NDArray
from PySide6.QtCore import QElapsedTimer, Qt, QThreadPool, QTimer, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from mgcs_pytools import plotting
from mgcs_pytools.plotting._figure import cmd_labels
from mgcs_pytools.statistical_membership.config import PhotometricConfig, ValidationIssue
from mgcs_pytools.statistical_membership.dr_correction import DifferentialReddeningResult
from mgcs_pytools.statistical_membership.membership import (
    GroupGrid,
    ProgressCallback,
    ProgressReport,
    StopCallback,
    compute_statistical_membership,
)

from ..appearance import MEMBERSHIP_CMAPS, REDDENING_CMAPS, Appearance
from ..widgets.mpl_canvas import MplCanvas
from ..workers import FunctionWorker
from .data_page import robust_cmd_limits

logger = logging.getLogger("mgcs_pytools.gui")


@dataclass
class RunDiagnostics:
    """Internals of the last iteration of a run, for the Regions and grids results.

    Attributes
    ----------
    iteration : int
        Iteration they come from (the last one at the end of the run).
    regions : list of shapely.Polygon
        Concentric spatial regions on the tangent plane [arcsec].
    grids : dict of int to GroupGrid
        Voronoi grid of each region (0-based), the last one when several are averaged.
    group_index : dict of int to NDArray
        DataFrame index of the target stars of each region.
    reddening : DifferentialReddeningResult or None
        Rotated CMD, reference stars and fiducial line of the reddening correction.
    """

    iteration: int = 0
    regions: list[Any] = field(default_factory=list)
    grids: dict[int, GroupGrid] = field(default_factory=dict)
    group_index: dict[int, NDArray] = field(default_factory=dict)
    reddening: DifferentialReddeningResult | None = None


CANCELLED = "PipelineCancelled"


def run_pipeline(
    target: pd.DataFrame,
    parallel: pd.DataFrame,
    config: PhotometricConfig,
    progress_callback: ProgressCallback | None = None,
    should_stop: StopCallback | None = None,
) -> pd.DataFrame:
    """Run :func:`compute_statistical_membership` with the settings of ``config``."""
    return compute_statistical_membership(
        target,
        parallel,
        **config.pipeline_kwargs(),
        progress_callback=progress_callback,
        should_stop=should_stop,
    )


class RunPage(QWidget):
    """Start and stop the analysis, follow its progress.

    Signals
    -------
    result_ready(DataFrame)
        Emitted with the target catalog with membership when the run completes.
    running_changed(bool)
        Emitted when a run starts (True) or ends (False).
    """

    result_ready = Signal(object)
    running_changed = Signal(bool)

    def __init__(self, appearance: Appearance | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.appearance = appearance
        self._membership: np.ndarray | None = None
        self._target: pd.DataFrame | None = None
        self._parallel: pd.DataFrame | None = None
        self._config = PhotometricConfig.recommended()
        self._issues: list[ValidationIssue] = []
        self._worker: FunctionWorker | None = None
        self._stop = threading.Event()
        self._delta_ebv: np.ndarray | None = None
        self.diagnostics = RunDiagnostics()
        self._elapsed = QElapsedTimer()
        self._clock = QTimer(self, interval=1000)
        self._clock.timeout.connect(self._show_elapsed)
        self._build()

    def _build(self) -> None:
        self.summary = QLabel(wordWrap=True, textFormat=Qt.TextFormat.RichText)
        self.issues = QLabel(wordWrap=True, textFormat=Qt.TextFormat.RichText)
        self.start_button = QPushButton("Run")
        self.start_button.setToolTip("Start the reddening correction and decontamination.")
        self.start_button.clicked.connect(self.start)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setToolTip(
            "Stop the analysis at the next safe point (end of the current spatial region)."
        )
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.setEnabled(False)
        self.progress = QProgressBar()
        self.progress.setFormat("%v / %m regions")
        self.status = QLabel()
        self.clock_label = QLabel()
        buttons = QHBoxLayout()
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.stop_button)
        buttons.addWidget(self.progress, stretch=1)
        buttons.addWidget(self.clock_label)
        self.canvas = MplCanvas()
        layout = QVBoxLayout(self)
        layout.addWidget(self.summary)
        layout.addWidget(self.issues)
        layout.addLayout(buttons)
        layout.addWidget(self.status)
        layout.addWidget(self.canvas, stretch=1)

    # ------------------------------------------------------------------ inputs
    def set_inputs(
        self,
        target: pd.DataFrame | None,
        parallel: pd.DataFrame | None,
        config: PhotometricConfig,
        issues: list[ValidationIssue] | None = None,
    ) -> None:
        """Catalogs and configuration of the next run, plus problems found by other steps."""
        if self.is_running():
            return
        self._target, self._parallel = target, parallel
        self._config = copy.deepcopy(config)
        self._issues = list(issues or [])
        self._show_summary()
        self._show_issues()

    def issues_list(self) -> list[ValidationIssue]:
        """Problems of the inputs (errors prevent the run), without duplicates."""
        issues = list(self._issues)
        if self._target is None or self._parallel is None:
            issues.append(ValidationIssue("catalogs", "Load the catalogs in step 1."))
        else:
            issues += self._config.validate()
            issues += self._config.validate_catalogs(self._target, self._parallel)
        unique: dict[tuple[str, str], ValidationIssue] = {}
        for issue in issues:
            unique.setdefault((issue.field, issue.message), issue)
        return list(unique.values())

    def _show_summary(self) -> None:
        c = self._config
        if self._target is None or self._parallel is None:
            self.summary.setText("")
            return
        method = (
            f"{c.membership_method} ({c.membership_iter} realizations)"
            if c.membership_method == "montecarlo"
            else c.membership_method
        )
        self.summary.setText(
            f"<b>{len(self._target):,}</b> target stars, <b>{len(self._parallel):,}</b> "
            f"parallel-field stars · bands {c.columns.target_band1} / {c.columns.target_band2}"
            f" · membership {method}, {c.grid_realizations} grid(s) per region, "
            f"{c.min_star_per_cell} stars per cell · up to {c.max_iter} iterations."
        )

    def _show_issues(self) -> None:
        issues = self.issues_list()
        errors = [i for i in issues if i.severity == "error"]
        lines = [
            f"<span style='color:{'#c62828' if i.severity == 'error' else '#b36b00'}'>"
            f"• {i.message}</span>"
            for i in issues
        ]
        self.issues.setText("<br>".join(lines))
        self.start_button.setEnabled(not errors and not self.is_running())

    # ------------------------------------------------------------------ run
    def is_running(self) -> bool:
        """True while the pipeline runs."""
        return self._worker is not None

    def start(self) -> None:
        """Start the pipeline in a background thread."""
        if self.is_running() or self._target is None or self._parallel is None:
            return
        if any(i.severity == "error" for i in self.issues_list()):
            return
        self._stop.clear()
        self._delta_ebv = np.zeros(len(self._target))
        self.diagnostics = RunDiagnostics()
        self._membership = None
        worker = FunctionWorker(
            run_pipeline, self._target, self._parallel, copy.deepcopy(self._config)
        )
        worker.kwargs["progress_callback"] = worker.signals.progress.emit
        worker.kwargs["should_stop"] = self._stop.is_set
        worker.setAutoDelete(False)
        worker.signals.progress.connect(self._on_progress)
        worker.signals.finished.connect(self._on_finished)
        worker.signals.failed.connect(self._on_failed)
        self._worker = worker
        self._set_running(True)
        self.status.setText("Iteration 1: differential reddening correction…")
        self.progress.setRange(0, 0)
        self.canvas.clear()
        self.canvas.draw()
        logger.info("Photometric membership started.")
        QThreadPool.globalInstance().start(worker)

    def stop(self) -> None:
        """Ask the pipeline to stop at the next safe point."""
        if self.is_running():
            self._stop.set()
            self.stop_button.setEnabled(False)
            self.status.setText("Stopping at the end of the current region…")

    def _set_running(self, running: bool) -> None:
        self.stop_button.setEnabled(running)
        if running:
            self._elapsed.start()
            self._clock.start()
            self._show_elapsed()
        else:
            self._clock.stop()
        self._show_issues()
        self.running_changed.emit(running)

    def _show_elapsed(self) -> None:
        seconds = self._elapsed.elapsed() // 1000
        self.clock_label.setText(f"{seconds // 60:d}:{seconds % 60:02d}")

    # ------------------------------------------------------------------ progress
    def _on_progress(self, report: ProgressReport) -> None:
        self.status.setText(report.message)
        self._record(report)
        if report.stage == "reddening" and report.delta_ebv is not None:
            self.progress.setRange(0, report.n_groups)
            self.progress.setValue(0)
            if self._delta_ebv is not None:
                self._delta_ebv = self._delta_ebv + report.delta_ebv
            self._draw_live(None)
        elif report.stage == "group" and report.group is not None:
            self.progress.setValue(report.group)
        elif report.stage == "iteration":
            if report.converged:
                self.status.setText(
                    f"{report.message}: reddening converged, one more iteration (if any)."
                )
            self._draw_live(report.membership)

    def _record(self, report: ProgressReport) -> None:
        """Keep the grids and reference stars of the current (in the end, last) iteration."""
        if report.stage == "reddening":
            self.diagnostics = RunDiagnostics(
                iteration=report.iteration,
                regions=list(report.spatial_regions or []),
                reddening=report.reddening,
            )
        elif report.stage == "group" and report.group is not None and report.grid is not None:
            self.diagnostics.grids[report.group - 1] = report.grid
            if report.group_index is not None:
                self.diagnostics.group_index[report.group - 1] = report.group_index

    def _draw_live(self, membership: np.ndarray | None) -> None:
        """Left: reddening map so far. Right: target CMD colored by membership."""
        target, c = self._target, self._config
        if target is None or self._delta_ebv is None:
            return
        fig = self.canvas.clear()
        ax_map, ax_cmd = fig.subplots(1, 2)
        plotting.plot_reddening_map(
            target[c.columns.ra], target[c.columns.dec],
            ra0=c.center[0] if c.center else None,
            dec0=c.center[1] if c.center else None, delta_E_B_V=self._delta_ebv, ax=ax_map,
            frame=c.coordinate_frame, cmap=self._cmaps()[1],
        )  # fmt: skip
        ax_map.set_title("Differential reddening so far")
        b1, b2 = target[c.columns.target_band1], target[c.columns.target_band2]
        labels = cmd_labels(c.columns.target_band1, c.columns.target_band2)
        self._membership = membership
        if membership is None:
            plotting.plot_cmd(b1, b2, ax_cmd, title="Target (uncorrected)", **labels)
        else:
            cmap = self._cmaps()[0]
            plotting.plot_cmd(
                b1, b2, ax_cmd, color=membership, cmap=cmap, alpha=0.6,
                title="Membership after this iteration", **labels,
            )  # fmt: skip
            fig.colorbar(ScalarMappable(Normalize(0, 1), cmap=cmap), ax=ax_cmd, label="Membership")
        ax_cmd.set(**robust_cmd_limits(b1, b2))
        self.canvas.draw()

    def _cmaps(self) -> tuple[str, str]:
        """Membership and reddening colormaps."""
        if self.appearance is None:
            return MEMBERSHIP_CMAPS[0], REDDENING_CMAPS[0]
        return self.appearance.membership_cmap, self.appearance.reddening_cmap

    def refresh_plots(self) -> None:
        """Redraw after a change of theme or colormap."""
        self._draw_live(self._membership)

    def _finish(self) -> None:
        self._worker = None
        self._set_running(False)

    def _on_finished(self, result: pd.DataFrame) -> None:
        seconds = self._elapsed.elapsed() / 1000
        self._finish()
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        n_members = int((result["membership"] > self._config.member_threshold).sum())
        self.status.setText(
            f"<span style='color:#2e7d32'>✔ Completed in {seconds:.0f} s: {n_members:,} of "
            f"{len(result):,} stars have membership above "
            f"{self._config.member_threshold:g}.</span>"
        )
        logger.info("Photometric membership completed in %.0f s.", seconds)
        self.result_ready.emit(result)

    def _on_failed(self, message: str) -> None:
        self._finish()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        if message.startswith(CANCELLED):
            self.status.setText("Analysis stopped.")
            logger.info("Photometric membership stopped by the user.")
        else:
            self.status.setText(f"<span style='color:#c62828'>Analysis failed: {message}</span>")
            logger.error("Photometric membership failed: %s", message)

    def wait(self) -> None:
        """Stop a running analysis and wait for its thread (used when closing)."""
        if self._worker is not None:
            self._stop.set()
            QThreadPool.globalInstance().waitForDone()
