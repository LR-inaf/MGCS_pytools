"""MGCS_pytools: Scientific Python tools for the Missing Globular Cluster Survey (MGCS).

Subpackages:

- mcmc: Kinematic Markov Chain Monte Carlo (MCMC) mixture modeling of Proper Motions.
- statistical_membership: Voronoi CVT spatial membership & differential reddening correction.
- io: Reading, inspecting and writing star catalogs (CSV, TSV, ASCII, FITS, HDF5).
- plotting: Diagnostic plots (CMDs, membership, reddening maps, Voronoi grids, MCMC).
- utils: Deprecated location of the plotting functions.
"""

import os
import tempfile

# Ensure safe fallback config directories for astropy and matplotlib in sandbox/headless environments
if "ASTROPY_CONFIG_DIR" not in os.environ:
    _default_astropy = os.path.join(tempfile.gettempdir(), "astropy_mgcs")
    os.makedirs(_default_astropy, exist_ok=True)
    os.environ["ASTROPY_CONFIG_DIR"] = _default_astropy
    os.environ["ASTROPY_CACHE_DIR"] = _default_astropy

if "MPLCONFIGDIR" not in os.environ:
    _default_mpl = os.path.join(tempfile.gettempdir(), "matplotlib_mgcs")
    os.makedirs(_default_mpl, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = _default_mpl

from typing import Any

from . import io, mcmc, plotting, statistical_membership, utils

__version__ = "0.4.0b1"

__all__ = [
    "io",
    "mcmc",
    "statistical_membership",
    "utils",
    "plotting",
    "open_docs",
    "get_docs_path",
    "__version__",
]


def __getattr__(name: str) -> Any:
    """Lazy-load documentation helpers on demand."""
    if name in ("open_docs", "get_docs_path"):
        from . import docs

        return getattr(docs, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
