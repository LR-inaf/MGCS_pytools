"""Entry point of the GUI (``mgcs-gui``)."""

from __future__ import annotations

import logging
import sys

from . import require_qt


def main(argv: list[str] | None = None) -> int:
    """Start the GUI; an optional argument is a session file to open.

    Parameters
    ----------
    argv : list of str or None, optional
        Command-line arguments (default: ``sys.argv``).

    Returns
    -------
    int
        Exit code of the Qt event loop.
    """
    require_qt()
    from PySide6.QtWidgets import QApplication

    from .help import app_icon
    from .main_window import MainWindow

    logging.captureWarnings(True)  # Python warnings go to the Log panel, not the terminal
    args = list(sys.argv if argv is None else argv)
    app = QApplication.instance() or QApplication(args)
    app.setApplicationName("MGCS_pytools")
    app.setOrganizationName("MGCS")
    _set_windows_app_id()
    QApplication.setWindowIcon(app_icon())
    window = MainWindow()
    if len(args) > 1:
        window.open_session(args[1])
    window.show()
    return app.exec()


def _set_windows_app_id() -> None:
    """On Windows, show the application icon (not Python's) in the taskbar."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MGCS.MGCS_pytools")


if __name__ == "__main__":
    sys.exit(main())
