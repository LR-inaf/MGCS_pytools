"""Utility modules for MGCS pytools.

``mgcs_pytools.utils.plotting`` is deprecated: the plotting functions now live in
:mod:`mgcs_pytools.plotting`.
"""

from typing import Any

__all__ = ["plotting"]


def __getattr__(name: str) -> Any:
    """Import the deprecated ``plotting`` submodule only when it is accessed."""
    if name == "plotting":
        from . import plotting

        return plotting
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
