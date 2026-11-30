"""Main window: workflow steps, menus, sessions and log panel."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence
from PySide6.QtWidgets import (
    QDockWidget,
    QFileDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QSplitter,
    QStackedWidget,
)

from . import help as gui_help
from .pages.data_page import DataPage
from .session import SESSION_SUFFIX, Session
from .widgets.log_panel import LogPanel

STEPS = ("1. Data", "2. Parameters", "3. Region of interest", "4. Run", "5. Results")
STEP_TIPS = (
    "Load the target and parallel-field catalogs and choose their columns.",
    "Set the reddening and decontamination parameters.",
    "Draw the region of the main sequence used as reference for the reddening correction.",
    "Run the iterative reddening correction and decontamination.",
    "Inspect, filter and export the results.",
)
SESSION_FILTER = f"MGCS sessions (*{SESSION_SUFFIX});;All files (*)"
MAX_RECENT = 8


class PlaceholderPage(QLabel):
    """Page of a step that is not available yet."""

    def __init__(self, title: str) -> None:
        super().__init__(f"<h3>{title}</h3><p>This step will be available in a next version.</p>")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)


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
        self.data_page = DataPage()
        self._build_central()
        self._build_log_dock()
        self._build_menus()
        self.data_page.ready_changed.connect(self._update_steps)
        self._update_steps(False)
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
        self.pages.addWidget(self.data_page)
        for name in STEPS[1:]:
            self.pages.addWidget(PlaceholderPage(name.split(". ", 1)[1]))
        self.steps.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.steps.setCurrentRow(0)
        splitter = QSplitter()
        splitter.addWidget(self.steps)
        splitter.addWidget(self.pages)
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)

    def _build_log_dock(self) -> None:
        self.log_panel = LogPanel()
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
        help_menu = self.menuBar().addMenu("&Help")
        self._add_action(
            help_menu,
            "&Documentation",
            lambda: gui_help.open_documentation(self),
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
            enabled = data_ready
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
        return self.session

    def new_session(self) -> None:
        """Start from an empty session (in a fresh data page)."""
        self.session, self.session_path = Session(), None
        old = self.data_page
        self.data_page = DataPage()
        self.data_page.ready_changed.connect(self._update_steps)
        self.pages.insertWidget(0, self.data_page)
        self.pages.removeWidget(old)
        old.deleteLater()
        self.steps.setCurrentRow(0)
        self.pages.setCurrentIndex(0)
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
        self.new_session()
        self.session, self.session_path = session, Path(path)
        self.data_page.load_session(session)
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
        self.log_panel.detach()
        super().closeEvent(event)
