"""Run slow functions (catalog reading, pipeline) outside the GUI thread."""

from __future__ import annotations

import gc
import logging
import traceback
from typing import Any, Callable

from PySide6.QtCore import QCoreApplication, QObject, QRunnable, QThreadPool, QTimer, Signal

logger = logging.getLogger("mgcs_pytools.gui")


class GuiThreadCollector(QObject):
    """Run the cyclic garbage collector of Python in the GUI thread only.

    Python runs it in whatever thread creates many objects. In a worker it could delete
    widgets that are no longer used, and Qt objects deleted outside their thread crash the
    program. The automatic collection is replaced by a timer, with the same thresholds.
    """

    INTERVAL_MS = 500

    def __init__(self, app: QCoreApplication) -> None:
        super().__init__(app)
        gc.disable()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.collect)
        self._timer.start(self.INTERVAL_MS)

    @classmethod
    def install(cls) -> None:
        """Start the collector of the application, once (called in the GUI thread)."""
        app = QCoreApplication.instance()
        if app is not None and app.findChild(cls) is None:
            cls(app)

    def collect(self) -> None:
        """Collect the oldest generation that is over its threshold."""
        for generation in (2, 1, 0):
            if gc.get_count()[generation] > gc.get_threshold()[generation] > 0:
                gc.collect(generation)
                return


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
        GuiThreadCollector.install()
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
