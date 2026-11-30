"""Deprecated location of the plotting functions: use :mod:`mgcs_pytools.plotting`."""

import warnings

from mgcs_pytools.plotting import *  # noqa: F403 - re-export for backward compatibility
from mgcs_pytools.plotting import __all__  # noqa: F401

warnings.warn(
    "mgcs_pytools.utils.plotting is deprecated; import from mgcs_pytools.plotting instead.",
    DeprecationWarning,
    stacklevel=2,
)
