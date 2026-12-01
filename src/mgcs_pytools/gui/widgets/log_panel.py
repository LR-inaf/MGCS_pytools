"""Panel showing the log messages of the library (``mgcs_pytools`` logger)."""

from __future__ import annotations

import logging
from typing import Sequence

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QColor, QTextCharFormat
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

LEVELS = {"Debug": logging.DEBUG, "Info": logging.INFO, "Warning": logging.WARNING}
_COLORS = {logging.WARNING: "#b36b00", logging.ERROR: "#c62828", logging.CRITICAL: "#c62828"}


class _LogBridge(QObject):
    """Carries log records to the GUI thread (signals are thread safe)."""

    record = Signal(str, int)


class QtLogHandler(logging.Handler):
    """Logging handler that forwards formatted records through a Qt signal."""

    def __init__(self) -> None:
        super().__init__()
        self.bridge = _LogBridge()
        self.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s", "%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        """Send the formatted record to the panel."""
        try:
            self.bridge.record.emit(self.format(record), record.levelno)
        except RuntimeError:  # the panel has been destroyed
            pass


class LogPanel(QWidget):
    """Read-only view of the library log, with a level filter and a clear button.

    Parameters
    ----------
    logger_name : str, optional
        Logger to follow. Default is ``"mgcs_pytools"``.
    also : sequence of str, optional
        Other loggers to show, e.g. ``"py.warnings"`` for the Python warnings captured
        with :func:`logging.captureWarnings`. Default is none.
    parent : QWidget or None, optional
        Parent widget.
    """

    def __init__(
        self,
        logger_name: str = "mgcs_pytools",
        also: Sequence[str] = (),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._logger = logging.getLogger(logger_name)
        self._others = [logging.getLogger(name) for name in also]
        self.handler = QtLogHandler()
        self.handler.bridge.record.connect(self.append)

        self.text = QPlainTextEdit(readOnly=True)
        self.text.setMaximumBlockCount(5000)
        self.text.setToolTip(
            "Messages of the analysis. Use the level selector to show more or less detail."
        )
        self.level = QComboBox()
        self.level.addItems(list(LEVELS))
        self.level.setCurrentText("Info")
        self.level.setToolTip("Minimum importance of the messages shown.")
        self.level.currentTextChanged.connect(self._set_level)
        clear = QPushButton("Clear")
        clear.setToolTip("Remove all the messages from the panel.")
        clear.clicked.connect(self.text.clear)

        bar = QHBoxLayout()
        bar.addWidget(QLabel("Level:"))
        bar.addWidget(self.level)
        bar.addStretch()
        bar.addWidget(clear)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(bar)
        layout.addWidget(self.text)

        for logger in (self._logger, *self._others):
            logger.addHandler(self.handler)
        self._set_level("Info")

    def _set_level(self, name: str) -> None:
        level = LEVELS[name]
        self.handler.setLevel(level)
        if self._logger.getEffectiveLevel() > level or self._logger.level == logging.NOTSET:
            self._logger.setLevel(level)

    def append(self, message: str, levelno: int = logging.INFO) -> None:
        """Append a message, colored by level."""
        fmt = QTextCharFormat()
        if levelno in _COLORS:
            fmt.setForeground(QColor(_COLORS[levelno]))
        cursor = self.text.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText(message + "\n", fmt)
        self.text.setTextCursor(cursor)
        self.text.ensureCursorVisible()

    def detach(self) -> None:
        """Stop following the logger (call before deleting the panel)."""
        for logger in (self._logger, *self._others):
            logger.removeHandler(self.handler)
