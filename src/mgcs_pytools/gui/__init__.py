"""Graphical user interface of MGCS_pytools.

The GUI needs the optional ``gui`` dependencies::

    pip install "mgcs-pytools[gui]"

and is started with the ``mgcs-gui`` command (or ``python -m mgcs_pytools.gui``).
"""

from typing import Any

QT_MISSING_MESSAGE = (
    'The MGCS_pytools GUI needs PySide6. Install it with:  pip install "mgcs-pytools[gui]"'
)


def require_qt() -> None:
    """Raise an ImportError with installation instructions if PySide6 is missing."""
    try:
        import PySide6  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(QT_MISSING_MESSAGE) from exc


def __getattr__(name: str) -> Any:
    """Expose :func:`mgcs_pytools.gui.app.main` without importing Qt eagerly."""
    if name == "main":
        from .app import main

        return main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
