"""Run slow functions (catalog reading, pipeline) outside the GUI thread."""

from __future__ import annotations

import logging
import traceback
from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

logger = logging.getLogger("mgcs_pytools.gui")


class WorkerSignals(QObject):
    """Signals of a :class:`FunctionWorker` (delivered in the GUI thread)."""

    finished = Signal(object)
    failed = Signal(str)
    progress = Signal(object)


class FunctionWorker(QRunnable):
    """Call ``fn(*args, **kwargs)`` in a thread of the global pool.

    The result is sent with :attr:`WorkerSignals.finished`; an exception with
    :attr:`WorkerSignals.failed` (its message) and logged with the traceback. The function
    may report intermediate results with ``worker.signals.progress.emit``.
    """

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.signals = WorkerSignals()

    def run(self) -> None:
        """Execute the function (called by the thread pool)."""
        try:
            result = self.fn(*self.args, **self.kwargs)
        except Exception as exc:  # report any failure to the GUI instead of crashing
            logger.debug(traceback.format_exc())
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.signals.finished.emit(result)


def run_in_background(
    fn: Callable[..., Any],
    *args: Any,
    on_finished: Callable[[Any], None] | None = None,
    on_failed: Callable[[str], None] | None = None,
    **kwargs: Any,
) -> FunctionWorker:
    """Start ``fn`` in the global thread pool and connect the result callbacks.

    Keep a reference to the returned worker until it finishes (its signals live on it).
    """
    worker = FunctionWorker(fn, *args, **kwargs)
    worker.setAutoDelete(False)
    if on_finished is not None:
        worker.signals.finished.connect(on_finished)
    if on_failed is not None:
        worker.signals.failed.connect(on_failed)
    QThreadPool.globalInstance().start(worker)
    return worker
