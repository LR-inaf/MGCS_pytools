"""Main window: the two workflows (photometric and proper-motion membership), menus,
sessions and log panel."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Callable

import pandas as pd
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QCloseEvent, QKeySequence
from PySide6.QtWidgets import (
    QDockWidget,
    QFileDialog,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QSplitter,
    QStackedWidget,
    QTabWidget,
)

from mgcs_pytools.statistical_membership.config import ValidationIssue

from . import help as gui_help
from .appearance import THEMES, Appearance
from .kinematics.panel import KinematicsPanel
from .pages.data_page import DataPage
from .pages.parameters_page import ParametersPage
from .pages.results_page import ResultsPage
from .pages.roi_page import RoiPage
from .pages.run_page import RunPage
from .session import SESSION_SUFFIX, Session
from .widgets.log_panel import LogPanel
from .widgets.mpl_canvas import MplCanvas

STEPS = ("1. Data", "2. Parameters", "3. Region of interest", "4. Run", "5. Results")
STEP_TIPS = (
    "Load the catalogs, choose their columns and where the field stars come from.",
    "Set the reddening and decontamination parameters.",
    "Draw the region of the main sequence used as reference for the reddening correction.",
    "Run the iterative reddening correction and decontamination.",
    "Inspect, filter and export the results.",
)
STEP_ANCHORS = ("gui-data", "gui-parameters", "gui-roi", "gui-run", "gui-results")
SESSION_FILTER = f"MGCS sessions (*{SESSION_SUFFIX});;All files (*)"
MAX_RECENT = 8
DATA, PARAMETERS, ROI, RUN, RESULTS = range(5)


class MainWindow(QMainWindow):
    """Main window of the photometric membership workflow.

    Parameters
    ----------
    settings : QSettings or None, optional
        Where recent sessions and the window geometry are stored. Default is the user
        settings of the application.
    """

    def __init__(self, settings: QSettings | None = None) -> None:
        super().__init__()
        self.settings = settings or QSettings("MGCS", "MGCS_pytools")
        self.session = Session()
        self.session_path: Path | None = None
        self._parse_issues: list[ValidationIssue] = []
        self._run_session = Session()
        self._run_parallel: pd.DataFrame | None = None
        self.setWindowIcon(gui_help.app_icon())
        self.appearance = Appearance(self.settings, self)
        self.appearance.apply()
        self._restyle_timer = QTimer(self, singleShot=True, interval=150)
        self._restyle_timer.timeout.connect(self._restyle)
        self.appearance.changed.connect(self._restyle_timer.start)
        self._build_central()
        self._create_pages()
        self._build_log_dock()
        self._build_menus()
        self._update_steps(False)
        self.steps.setCurrentRow(DATA)
        self._update_title()
        self.statusBar().showMessage("Start by loading the target and parallel-field catalogs.")
        geometry = self.settings.value("geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)
        else:
            self.resize(1400, 900)

    # ------------------------------------------------------------------ layout
    def _build_central(self) -> None:
        self.steps = QListWidget()
        self.steps.setMaximumWidth(220)
        for name, tip in zip(STEPS, STEP_TIPS):
            item = QListWidgetItem(name)
            item.setToolTip(tip)
            self.steps.addItem(item)
        self.pages = QStackedWidget()
        self.steps.currentRowChanged.connect(self.go_to_step)
        splitter = QSplitter()
        splitter.addWidget(self.steps)
        splitter.addWidget(self.pages)
        splitter.setStretchFactor(1, 1)
        self.workflows = QTabWidget()
        self.workflows.addTab(splitter, "Photometric membership")
        self.workflows.setTabToolTip(
            0, "Statistical decontamination of the CMD with differential reddening correction."
        )
        self.setCentralWidget(self.workflows)

    def _create_pages(self) -> None:
        """(Re)create the pages of the steps, for a new session."""
        while self.pages.count():
            old = self.pages.widget(0)
            if old is None:
                break
            self.pages.removeWidget(old)
            old.deleteLater()
        self.data_page = DataPage()
        self.parameters_page = ParametersPage()
        self.roi_page = RoiPage()
        self.run_page = RunPage(self.appearance)
        self.results_page = ResultsPage(self.appearance)
        for page in (
            self.data_page,
            self.parameters_page,
            self.roi_page,
            self.run_page,
            self.results_page,
        ):
            self.pages.addWidget(page)
        self.data_page.ready_changed.connect(self._update_steps)
        self.run_page.running_changed.connect(self._on_running)
        self.run_page.result_ready.connect(self._on_result)
        self.parameters_page.set_config(self.session.config)
        self.roi_page.set_config(self.session.config)
        self._create_kinematics()

    def _create_kinematics(self) -> None:
        """(Re)create the proper-motion workflow tab."""
        old = getattr(self, "kinematics", None)
        self.kinematics = KinematicsPanel(self.session, self.appearance)
        self.kinematics.running_changed.connect(self._on_kinematics_running)
        if old is not None:
            index = self.workflows.indexOf(old)
            self.workflows.removeTab(index)
            old.deleteLater()
        self.workflows.insertTab(1, self.kinematics, "Proper motions")
        self.workflows.setTabToolTip(
            1,
            "2D analysis of the vector point diagram: Gaussian mixture with any number of "
            "components, their parameters and the membership of every star to each.",
        )

    def go_to_step(self, row: int) -> None:
        """Show a step, after passing it the current state of the previous ones."""
        session = self.current_session()
        config = self.data_page.resolved(session.config)
        target, parallel = self.data_page.catalogs()
        if row == PARAMETERS:
            self.parameters_page.set_context(parallel, config, target)
        elif row == ROI:
            self.roi_page.set_data(target, config)
        elif row == RUN:
            issues = self._parse_issues + self.data_page.split_issues()
            self.run_page.set_inputs(target, parallel, config, issues)
        elif row == RESULTS:  # E(B-V) does not change the run: it can be set after it
            r = config.reddening
            self.results_page.set_foreground(r.ebv_foreground, r.ebv_source)
        self.pages.setCurrentIndex(row)
        if self.steps.currentRow() != row:
            self.steps.setCurrentRow(row)

    def open_step_help(self) -> bool:
        """Open the user guide page of the current step."""
        if self.workflows.currentWidget() is self.kinematics:
            return gui_help.open_documentation(self, self.kinematics.current_anchor())
        row = max(0, self.steps.currentRow())
        return gui_help.open_documentation(self, STEP_ANCHORS[row])

    def _build_log_dock(self) -> None:
        self.log_panel = LogPanel(also=("py.warnings",))
        dock = QDockWidget("Log", self)
        dock.setObjectName("log_dock")
        dock.setWidget(self.log_panel)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        self.resizeDocks([dock], [150], Qt.Orientation.Vertical)
        self.log_dock = dock

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        self._add_action(file_menu, "&New session", self.new_session, QKeySequence.StandardKey.New)
        self._add_action(
            file_menu, "&Open session…", self.open_session_dialog, QKeySequence.StandardKey.Open
        )
        self.recent_menu = file_menu.addMenu("Open &recent")
        self._add_action(
            file_menu, "&Save session", self.save_session, QKeySequence.StandardKey.Save
        )
        self._add_action(
            file_menu, "Save session &as…", self.save_session_as, QKeySequence.StandardKey.SaveAs
        )
        file_menu.addSeparator()
        self._add_action(file_menu, "&Quit", self.close, QKeySequence.StandardKey.Quit)
        view_menu = self.menuBar().addMenu("&View")
        view_menu.addAction(self.log_dock.toggleViewAction())
        theme_menu = view_menu.addMenu("&Theme")
        self.theme_actions = QActionGroup(self)
        for key, label in THEMES.items():
            action = theme_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(key == self.appearance.theme)
            action.triggered.connect(lambda _=False, k=key: self.appearance.set_theme(k))
            self.theme_actions.addAction(action)
        help_menu = self.menuBar().addMenu("&Help")
        self._add_action(
            help_menu,
            "&Documentation",
            lambda: gui_help.open_documentation(self),
        )
        self._add_action(
            help_menu,
            "&GUI user guide",
            lambda: gui_help.open_documentation(self, "gui-guide"),
        )
        self._add_action(
            help_menu,
            "&Help on this step",
            self.open_step_help,
            QKeySequence.StandardKey.HelpContents,
        )
        self._add_action(help_menu, "How to &cite", lambda: gui_help.show_citation(self))
        self._add_action(help_menu, "&About", lambda: gui_help.show_about(self))
        self._refresh_recent_menu()

    def _add_action(
        self,
        menu: QMenu,
        text: str,
        slot: Callable[[], object],
        shortcut: QKeySequence.StandardKey | None = None,
    ) -> QAction:
        action = QAction(text, self)
        if shortcut is not None:
            action.setShortcut(shortcut)
        action.triggered.connect(slot)
        menu.addAction(action)
        return action

    def _update_steps(self, data_ready: bool) -> None:
        """Steps after "Data" are reachable only when the data are valid."""
        for row in range(1, self.steps.count()):
            item = self.steps.item(row)
            flags = item.flags()
            enabled = data_ready and (row != RESULTS or self.results_page.has_result())
            item.setFlags(
                flags | Qt.ItemFlag.ItemIsEnabled if enabled else flags & ~Qt.ItemFlag.ItemIsEnabled
            )
        if data_ready:
            self.statusBar().showMessage("Data ready: continue with the parameters.", 5000)

    def _update_title(self) -> None:
        name = self.session_path.name if self.session_path else "Untitled session"
        self.setWindowTitle(f"MGCS_pytools — {name}")

    # ------------------------------------------------------------------ sessions
    def current_session(self) -> Session:
        """Session describing the current state of the window."""
        self.data_page.update_session(self.session)
        config = self.session.config
        self._parse_issues = self.parameters_page.update_config(config)
        self._parse_issues += self.roi_page.update_config(config)
        self.kinematics.update_session(self.session)
        return self.session

    def _busy(self) -> bool:
        """Warn and return True while an analysis is running."""
        if self.run_page.is_running() or self.kinematics.is_running():
            QMessageBox.information(self, "Analysis running", "Stop the running analysis first.")
            return True
        return False

    def new_session(self) -> None:
        """Start from an empty session (in fresh pages)."""
        if self._busy():
            return
        self.session, self.session_path = Session(), None
        self._create_pages()
        self.steps.setCurrentRow(DATA)
        self.pages.setCurrentIndex(DATA)
        self._update_steps(False)
        self._update_title()

    def open_session_dialog(self) -> None:
        """Ask for a session file and open it."""
        path, _ = QFileDialog.getOpenFileName(self, "Open session", "", SESSION_FILTER)
        if path:
            self.open_session(path)

    def open_session(self, path: str | Path) -> bool:
        """Load a session file; catalogs are read in the background."""
        try:
            session = Session.load(path)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            QMessageBox.critical(self, "Cannot open session", f"{path}\n\n{exc}")
            return False
        if self._busy():
            return False
        self.new_session()
        self.session, self.session_path = session, Path(path)
        self.data_page.load_session(session)
        self.parameters_page.set_config(session.config)
        self.roi_page.set_config(session.config)
        self.kinematics.load_session(session)
        self._remember_recent(Path(path))
        self._update_title()
        self.statusBar().showMessage(f"Session loaded: {path}", 5000)
        return True

    def save_session(self) -> bool:
        """Save to the current session file (ask for one if needed)."""
        if self.session_path is None:
            return self.save_session_as()
        return self._write_session(self.session_path)

    def save_session_as(self) -> bool:
        """Ask for a file name and save the session."""
        path, _ = QFileDialog.getSaveFileName(self, "Save session", "", SESSION_FILTER)
        return bool(path) and self._write_session(Path(path))

    def _write_session(self, path: Path) -> bool:
        try:
            written = self.current_session().save(path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Cannot save session", str(exc))
            return False
        self.session_path = written
        self._remember_recent(written)
        self._update_title()
        self.statusBar().showMessage(f"Session saved: {written}", 5000)
        return True

    def _restyle(self) -> None:
        """Redraw every plot with the current theme and colormaps."""
        for canvas in self.findChildren(MplCanvas):
            canvas.restyle()
        for page in (self.data_page, self.roi_page, self.run_page, self.results_page):
            page.refresh_plots()
        self.kinematics.refresh_plots()

    # ------------------------------------------------------------------ run
    def _on_running(self, running: bool) -> None:
        if running:
            self._run_session = copy.deepcopy(self.current_session())
            self._run_session.config = self.data_page.resolved(self._run_session.config)
            self._run_parallel = self.data_page.catalogs()[1]
            self.statusBar().showMessage("Analysis running…")
        else:
            self.statusBar().clearMessage()

    def _on_kinematics_running(self, running: bool) -> None:
        if running:
            self.statusBar().showMessage("MCMC fit running…")
        else:
            self.statusBar().clearMessage()

    def _on_result(self, result: pd.DataFrame) -> None:
        assert self._run_parallel is not None
        self.results_page.set_result(
            result, self._run_parallel, self._run_session, self.run_page.diagnostics
        )
        self._update_steps(self.data_page.is_ready())
        self.go_to_step(RESULTS)

    # ------------------------------------------------------------------ recent files
    def recent_sessions(self) -> list[str]:
        """Recently used session files, most recent first."""
        value = self.settings.value("recent_sessions", [])
        items: list[object] = (
            [value]
            if isinstance(value, str)
            else list(value)
            if isinstance(value, (list, tuple))
            else []
        )
        return [str(v) for v in items]

    def _remember_recent(self, path: Path) -> None:
        items = [str(path)] + [p for p in self.recent_sessions() if p != str(path)]
        self.settings.setValue("recent_sessions", items[:MAX_RECENT])
        self._refresh_recent_menu()

    def _refresh_recent_menu(self) -> None:
        self.recent_menu.clear()
        recent = self.recent_sessions()
        for path in recent:
            action = self.recent_menu.addAction(path)
            action.triggered.connect(lambda _=False, p=path: self.open_session(p))
        self.recent_menu.setEnabled(bool(recent))

    # ------------------------------------------------------------------ closing
    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """Store the window geometry and stop the log forwarding."""
        self.settings.setValue("geometry", self.saveGeometry())
        self.run_page.wait()
        self.kinematics.wait()
        self.log_panel.detach()
        super().closeEvent(event)
