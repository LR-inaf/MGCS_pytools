"""Step 3 of the proper-motion workflow: run the MCMC fit with progress and stop."""

from __future__ import annotations

import copy
import html
import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QElapsedTimer, Qt, QThreadPool, QTimer, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from mgcs_pytools.mcmc import MCMCEnsembleSampler, MCMCProgress
from mgcs_pytools.mcmc.config import MixtureConfig, load_chain
from mgcs_pytools.statistical_membership.config import ValidationIssue

from ..widgets.mpl_canvas import MplCanvas
from ..workers import FunctionWorker
from .model_page import component_color

logger = logging.getLogger("mgcs_pytools.gui")
CHAIN_FILTER = "MCMC chains (*.h5 *.hdf5);;All files (*)"


@dataclass
class MixtureRun:
    """Result of a mixture fit.

    Attributes
    ----------
    chain : NDArray
        Samples, shape (steps, walkers, ndim).
    config : MixtureConfig
        Configuration of the fit.
    stopped : bool
        True if the run was stopped before the requested number of steps.
    seconds : float
        Run time (0 for a chain read from a file).
    """

    chain: NDArray
    config: MixtureConfig
    stopped: bool = False
    seconds: float = 0.0


def run_mixture(
    data: NDArray,
    config: MixtureConfig,
    progress_callback: Callable[[MCMCProgress], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> MixtureRun:
    """Run the MCMC fit of ``config`` on ``data`` (N, 4)."""
    start = time.perf_counter()
    sampler = MCMCEnsembleSampler(**config.sampler_kwargs(data))
    done = sampler.run(
        progress_callback=progress_callback,
        should_stop=should_stop,
        report_every=max(1, config.nsteps // 200),
    )
    return MixtureRun(
        chain=sampler.get_chain(),
        config=copy.deepcopy(config),
        stopped=done < config.nsteps,
        seconds=time.perf_counter() - start,
    )


class McmcRunPage(QWidget):
    """Start, follow and stop the MCMC fit, or load a chain saved before.

    Signals
    -------
    result_ready(MixtureRun)
        Emitted with the chain when the run ends (also when stopped) or is loaded.
    running_changed(bool)
        Emitted when a run starts (True) or ends (False).
    """

    result_ready = Signal(object)
    running_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._data: NDArray | None = None
        self._config = MixtureConfig()
        self._issues: list[ValidationIssue] = []
        self._worker: FunctionWorker | None = None
        self._stop = threading.Event()
        self._trace: list[NDArray] = []
        self._trace_config = MixtureConfig()  # model of the run that produced the trace
        self._elapsed = QElapsedTimer()
        self._last_draw = QElapsedTimer()
        self._clock = QTimer(self, interval=1000)
        self._clock.timeout.connect(self._show_elapsed)
        self._build()

    def _build(self) -> None:
        self.summary = QLabel(wordWrap=True, textFormat=Qt.TextFormat.RichText)
        self.issues = QLabel(wordWrap=True, textFormat=Qt.TextFormat.RichText)
        self.start_button = QPushButton("Run")
        self.start_button.setToolTip("Start the MCMC sampling of the mixture.")
        self.start_button.clicked.connect(self.start)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setToolTip("Stop the sampling and keep the steps done so far.")
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.setEnabled(False)
        self.load_button = QPushButton("Load chain…")
        self.load_button.setToolTip("Read a chain saved from the results step (HDF5).")
        self.load_button.clicked.connect(self.load_dialog)
        self.progress = QProgressBar()
        self.progress.setFormat("%v / %m steps")
        self.status = QLabel()
        self.clock_label = QLabel()
        row = QHBoxLayout()
        for widget in (self.start_button, self.stop_button, self.load_button):
            row.addWidget(widget)
        row.addWidget(self.progress, stretch=1)
        row.addWidget(self.clock_label)
        self.canvas = MplCanvas()
        layout = QVBoxLayout(self)
        layout.addWidget(self.summary)
        layout.addWidget(self.issues)
        layout.addLayout(row)
        layout.addWidget(self.status)
        layout.addWidget(self.canvas, stretch=1)

    # ------------------------------------------------------------------ inputs
    def set_inputs(
        self,
        data: NDArray | None,
        config: MixtureConfig,
        issues: list[ValidationIssue] | None = None,
    ) -> None:
        """Stars (N, 4), configuration and problems found by the previous steps."""
        if self.is_running():
            return
        self._data, self._config = data, copy.deepcopy(config)
        self._issues = list(issues or [])
        c = config
        n = 0 if data is None else len(data)
        self.summary.setText(
            f"<b>{n:,}</b> stars · <b>{c.ncomp}</b> components "
            f"({', '.join(x.name for x in c.components)}) · {c.ndim} parameters · "
            f"{c.nwalkers} walkers × {c.nsteps:,} steps"
        )
        self._show_issues()

    def issues_list(self) -> list[ValidationIssue]:
        """Problems of the inputs (errors prevent the run)."""
        issues = list(self._issues)
        if self._data is None:
            issues.append(ValidationIssue("catalog", "Load the catalog in step 1."))
        issues += self._config.validate()
        unique: dict[tuple[str, str], ValidationIssue] = {}
        for issue in issues:
            unique.setdefault((issue.field, issue.message), issue)
        return list(unique.values())

    def _show_issues(self) -> None:
        issues = self.issues_list()
        self.issues.setText(
            "<br>".join(
                f"<span style='color:{'#c62828' if i.severity == 'error' else '#b36b00'}'>"
                f"• {html.escape(i.message)}</span>"
                for i in issues
            )
        )
        errors = any(i.severity == "error" for i in issues)
        self.start_button.setEnabled(not errors and not self.is_running())

    # ------------------------------------------------------------------ run
    def is_running(self) -> bool:
        """True while the sampler runs."""
        return self._worker is not None

    def start(self) -> None:
        """Start the sampling in a background thread."""
        if self.is_running() or self._data is None:
            return
        if any(i.severity == "error" for i in self.issues_list()):
            return
        self._stop.clear()
        self._trace = []
        self._trace_config = copy.deepcopy(self._config)
        self._last_draw.invalidate()
        worker = FunctionWorker(run_mixture, self._data, copy.deepcopy(self._config))
        worker.kwargs["progress_callback"] = worker.signals.progress.emit
        worker.kwargs["should_stop"] = self._stop.is_set
        worker.setAutoDelete(False)
        worker.signals.progress.connect(self._on_progress)
        worker.signals.finished.connect(self._on_finished)
        worker.signals.failed.connect(self._on_failed)
        self._worker = worker
        self.progress.setRange(0, self._config.nsteps)
        self.progress.setValue(0)
        self.status.setText("Sampling…")
        self._set_running(True)
        logger.info(
            "MCMC fit started: %d components, %d steps.", self._config.ncomp, self._config.nsteps
        )
        QThreadPool.globalInstance().start(worker)

    def stop(self) -> None:
        """Stop the sampling, keeping the steps done."""
        if self.is_running():
            self._stop.set()
            self.stop_button.setEnabled(False)
            self.status.setText("Stopping…")

    def _set_running(self, running: bool) -> None:
        self.stop_button.setEnabled(running)
        self.load_button.setEnabled(not running)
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

    def _on_progress(self, report: MCMCProgress) -> None:
        self.progress.setValue(report.step)
        self.status.setText(
            f"Step {report.step:,} of {report.nsteps:,} · acceptance {report.acceptance:.2f}"
        )
        self._trace.append(report.walker_median)
        if (
            not self._last_draw.isValid()
            or self._last_draw.elapsed() > 500
            or report.step == report.nsteps
        ):
            self._last_draw.start()  # redraw at most twice per second
            self._draw_trace()

    def _draw_trace(self) -> None:
        """Walker medians of the component means: they settle when the chain converges."""
        if not self._trace:
            return
        trace = np.concatenate(self._trace)
        fig = self.canvas.clear()
        ax_x, ax_y = fig.subplots(2, 1, sharex=True)
        config = self._trace_config  # the model may have changed since the run
        for i, c in enumerate(config.components):
            ax_x.plot(trace[:, 5 * i], color=component_color(i), label=c.name)
            ax_y.plot(trace[:, 5 * i + 1], color=component_color(i))
        burnin = config.burnin
        for ax in (ax_x, ax_y):
            if burnin < len(trace):
                ax.axvline(burnin, color="0.5", ls="--", lw=1)
        ax_x.set(ylabel="mean x (walker median)", title="Evolution of the component means")
        ax_y.set(ylabel="mean y (walker median)", xlabel="step")
        ax_x.legend(loc="upper right")
        self.canvas.draw()

    def _finish(self) -> None:
        self._worker = None
        self._set_running(False)
        self._draw_trace()

    def _on_finished(self, run: MixtureRun) -> None:
        self._finish()
        steps = run.chain.shape[0]
        state = "stopped" if run.stopped else "completed"
        self.status.setText(
            f"<span style='color:#2e7d32'>✔ Sampling {state}: {steps:,} steps in {run.seconds:.0f} s.</span>"
        )
        logger.info("MCMC fit %s: %d steps in %.0f s.", state, steps, run.seconds)
        if steps <= run.config.burnin:
            QMessageBox.warning(
                self,
                "Short chain",
                "The chain is not longer than the burn-in: lower the burn-in in the results step.",
            )
        self.result_ready.emit(run)

    def _on_failed(self, message: str) -> None:
        self._finish()
        self.status.setText(f"<span style='color:#c62828'>Sampling failed: {message}</span>")
        logger.error("MCMC fit failed: %s", message)

    def wait(self) -> None:
        """Stop a running fit and wait for its thread (used when closing)."""
        if self._worker is not None:
            self._stop.set()
            QThreadPool.globalInstance().waitForDone()

    # ------------------------------------------------------------------ files
    def load(self, path: str) -> MixtureRun:
        """Read a chain; the stored configuration (if any) replaces the current one."""
        chain, stored = load_chain(path)
        config = stored or self._config
        if chain.ndim != 3 or chain.shape[2] != config.ndim:
            raise ValueError(
                f"The chain has {chain.shape[-1]} parameters, the model {config.ndim}: "
                "define the same components before loading it."
            )
        run = MixtureRun(chain=chain, config=copy.deepcopy(config))
        self.status.setText(f"Chain loaded: {chain.shape[0]:,} steps, {chain.shape[1]} walkers.")
        self.result_ready.emit(run)
        return run

    def load_dialog(self) -> None:
        """Ask for a chain file and load it."""
        path, _ = QFileDialog.getOpenFileName(self, "Load chain", "", CHAIN_FILTER)
        if not path:
            return
        try:
            self.load(path)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.critical(self, "Cannot load the chain", str(exc))

    def refresh_plots(self) -> None:
        """Redraw after a change of theme."""
        self._draw_trace()
