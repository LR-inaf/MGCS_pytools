"""Functions executed in the background by the GUI."""

import gc
import threading
import weakref

from mgcs_pytools.gui.workers import run_in_background

TIMEOUT = 10_000


class Cycle:
    """Object that only the cyclic garbage collector can delete, as many Qt widgets are."""

    def __init__(self) -> None:
        self.me = self


def _allocate() -> int:
    """Create enough objects to start several automatic garbage collections."""
    kept = [[i] for i in range(200_000)]
    return len(kept)


def test_garbage_is_deleted_in_the_gui_thread(qtbot) -> None:
    """Deleting a Qt object in another thread crashes the program."""
    gc.collect()
    deleted_in: list[int] = []
    results: list[int] = []
    for _ in range(50):
        weakref.finalize(Cycle(), lambda: deleted_in.append(threading.get_ident()))
    worker = run_in_background(_allocate, on_finished=results.append)
    qtbot.waitUntil(lambda: results == [200_000], timeout=TIMEOUT)
    # the garbage is deleted, not kept forever, when the objects exceed the threshold
    kept = [[i] for i in range(10 * gc.get_threshold()[0])]
    qtbot.waitUntil(lambda: len(deleted_in) == 50, timeout=TIMEOUT)
    assert kept
    assert set(deleted_in) == {threading.get_ident()}
    assert worker is not None
