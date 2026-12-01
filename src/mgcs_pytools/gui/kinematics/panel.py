"""Proper-motion workflow: step list and pages, shown as a tab of the main window."""

from __future__ import annotations

import copy

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QListWidget,
    QListWidgetItem,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..appearance import Appearance
from ..session import Session
from .data_page import VpdDataPage
from .model_page import ModelPage
from .results_page import McmcResultsPage
from .run_page import McmcRunPage, MixtureRun

STEPS = ("1. Data", "2. Model", "3. Run", "4. Results")
STEP_TIPS = (
    "Load the proper-motion catalog and choose the columns of the diagram.",
    "Define the mixture components, their priors and the sampler.",
    "Run the MCMC fit of the mixture.",
    "Inspect the posterior and the membership of every star to every component.",
)
STEP_ANCHORS = ("gui-vpd-data", "gui-vpd-model", "gui-vpd-run", "gui-vpd-results")
DATA, MODEL, RUN, RESULTS = range(4)


class KinematicsPanel(QWidget):
    """Gaussian mixture fit of the vector point diagram, step by step.

    Parameters
    ----------
    session : Session
        Session of the main window, read and updated by the panel.
    appearance : Appearance or None, optional
        Theme and colormaps.

    Signals
    -------
    running_changed(bool)
        Emitted when a fit starts (True) or ends (False).
    """

    running_changed = Signal(bool)

    def __init__(
        self, session: Session, appearance: Appearance | None = None, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.session = session
        self.steps = QListWidget()
        self.steps.setMaximumWidth(220)
        for name, tip in zip(STEPS, STEP_TIPS):
            item = QListWidgetItem(name)
            item.setToolTip(tip)
            self.steps.addItem(item)
        self.data_page = VpdDataPage()
        self.model_page = ModelPage()
        self.run_page = McmcRunPage()
        self.results_page = McmcResultsPage(appearance)
        self.pages = QStackedWidget()
        for page in (self.data_page, self.model_page, self.run_page, self.results_page):
            self.pages.addWidget(page)
        self.steps.currentRowChanged.connect(self.go_to_step)
        self.data_page.ready_changed.connect(self._update_steps)
        self.run_page.running_changed.connect(self.running_changed)
        self.run_page.result_ready.connect(self._on_result)
        splitter = QSplitter()
        splitter.addWidget(self.steps)
        splitter.addWidget(self.pages)
        splitter.setStretchFactor(1, 1)
        QVBoxLayout(self).addWidget(splitter)
        self.model_page.set_config(session.mixture)
        self._update_steps(False)
        self.steps.setCurrentRow(DATA)

    # ------------------------------------------------------------------ steps
    def go_to_step(self, row: int) -> None:
        """Show a step, after passing it the state of the previous ones."""
        self.update_session(self.session)
        data = self.data_page.data()
        if row == MODEL:
            self.model_page.set_data(data)
        elif row == RUN:
            config = copy.deepcopy(self.session.mixture)
            issues = self.model_page.update_config(config)
            self.run_page.set_inputs(data, config, issues)
        self.pages.setCurrentIndex(row)
        if self.steps.currentRow() != row:
            self.steps.setCurrentRow(row)

    def _update_steps(self, data_ready: bool) -> None:
        for row in range(1, self.steps.count()):
            item = self.steps.item(row)
            enabled = data_ready and (row != RESULTS or self.results_page.has_result())
            flags = item.flags()
            item.setFlags(
                flags | Qt.ItemFlag.ItemIsEnabled if enabled else flags & ~Qt.ItemFlag.ItemIsEnabled
            )

    def current_anchor(self) -> str:
        """Documentation anchor of the current step."""
        return STEP_ANCHORS[max(0, self.steps.currentRow())]

    def _on_result(self, run: MixtureRun) -> None:
        stars, data = self.data_page.stars(), self.data_page.data()
        if stars is None or data is None:
            return
        self.update_session(self.session)
        self.results_page.set_result(run, stars, data, self.session)
        self._update_steps(self.data_page.is_ready())
        self.go_to_step(RESULTS)

    # ------------------------------------------------------------------ session
    def update_session(self, session: Session) -> None:
        """Write the state of the panel into ``session``."""
        session.kinematics = self.data_page.source()
        session.mixture.columns = self.data_page.columns()
        self.model_page.update_config(session.mixture)

    def load_session(self, session: Session) -> None:
        """Restore the panel from ``session`` (the catalog is read in the background)."""
        self.session = session
        self.model_page.set_config(session.mixture)
        self.data_page.load_source(session.kinematics, session.mixture.columns)

    # ------------------------------------------------------------------ state
    def is_running(self) -> bool:
        """True while a fit runs."""
        return self.run_page.is_running()

    def wait(self) -> None:
        """Stop a running fit and wait for it (used when closing)."""
        self.run_page.wait()

    def refresh_plots(self) -> None:
        """Redraw every plot after a change of theme or colormap."""
        for page in (self.data_page, self.model_page, self.run_page, self.results_page):
            page.refresh_plots()
