"""GUI session: catalogs, row selections and pipeline configuration, saved as JSON.

This module does not depend on Qt, so sessions can also be created and loaded in scripts.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from mgcs_pytools.io import TextLayout, read_catalog, replace_sentinels, select_rows
from mgcs_pytools.mcmc.config import MixtureConfig
from mgcs_pytools.statistical_membership.config import PhotometricConfig

SESSION_SUFFIX = ".mgcs.json"
SESSION_VERSION = 2
"""Version 2 added the field stars selected by position (``config.field_selection``)."""


@dataclass
class CatalogSource:
    """Where a catalog comes from and which of its rows are used.

    Attributes
    ----------
    path : str or None
        Catalog file.
    format : str or None
        Catalog format (detected when None).
    table : str or None
        FITS extension or HDF5 dataset (the first one when None).
    query : str
        Row selection expression (see :func:`mgcs_pytools.io.select_rows`).
    sentinels : dict of str to float
        Missing-value codes replaced by NaN before the selection.
    layout : TextLayout
        Reading options of a text catalog.
    """

    path: str | None = None
    format: str | None = None
    table: str | None = None
    query: str = ""
    sentinels: dict[str, float] = field(default_factory=dict)
    layout: TextLayout = field(default_factory=TextLayout)

    def load(self) -> pd.DataFrame:
        """Read the catalog, replace the sentinels and apply the row selection."""
        if not self.path:
            raise ValueError("No catalog file selected.")
        df = read_catalog(self.path, self.format, self.table, layout=self.layout)
        return self.apply(df)

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply sentinels and row selection to an already loaded catalog."""
        if self.sentinels:
            df = replace_sentinels(df, self.sentinels)
        return select_rows(df, self.query)


@dataclass
class Session:
    """Everything needed to reproduce a GUI analysis.

    Attributes
    ----------
    target : CatalogSource
        Target (cluster field) catalog.
    parallel : CatalogSource
        Parallel (control) field catalog.
    parallel_same_file : bool
        True when the parallel field rows come from the target file.
    config : PhotometricConfig
        Pipeline configuration (column mapping included).
    kinematics : CatalogSource
        Catalog of the proper-motion (vector point diagram) analysis.
    mixture : MixtureConfig
        Gaussian mixture and sampler settings of the proper-motion analysis.
    """

    target: CatalogSource = field(default_factory=CatalogSource)
    parallel: CatalogSource = field(default_factory=CatalogSource)
    parallel_same_file: bool = False
    config: PhotometricConfig = field(default_factory=PhotometricConfig.recommended)
    kinematics: CatalogSource = field(default_factory=CatalogSource)
    mixture: MixtureConfig = field(default_factory=MixtureConfig)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable representation."""
        return {
            "version": SESSION_VERSION,
            "target": asdict(self.target),
            "parallel": asdict(self.parallel),
            "parallel_same_file": self.parallel_same_file,
            "config": self.config.to_dict(),
            "kinematics": asdict(self.kinematics),
            "mixture": self.mixture.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], base_dir: Path | None = None) -> Session:
        """Build a session from :meth:`to_dict` output.

        Relative catalog paths, and absolute paths that no longer exist but whose file
        name is found next to the session file, are resolved against ``base_dir``.
        """
        version = data.get("version", SESSION_VERSION)
        if version > SESSION_VERSION:
            raise ValueError(f"Session version {version} is newer than this program.")
        target = _source(data.get("target", {}), base_dir)
        parallel = _source(data.get("parallel", {}), base_dir)
        config = PhotometricConfig.from_dict(data["config"]) if "config" in data else None
        kinematics = _source(data.get("kinematics", {}), base_dir)
        mixture = MixtureConfig.from_dict(data["mixture"]) if "mixture" in data else None
        return cls(
            target=target,
            parallel=parallel,
            parallel_same_file=bool(data.get("parallel_same_file", False)),
            config=config or PhotometricConfig.recommended(),
            kinematics=kinematics,
            mixture=mixture or MixtureConfig(),
        )

    def save(self, path: str | Path) -> Path:
        """Write the session as JSON (the ``.mgcs.json`` suffix is added if missing)."""
        path = Path(path)
        if not path.name.endswith(SESSION_SUFFIX):
            path = path.with_name(path.name + SESSION_SUFFIX)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> Session:
        """Read a session written by :meth:`save`."""
        path = Path(path)
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")), path.parent)


def _source(data: dict[str, Any], base_dir: Path | None) -> CatalogSource:
    """Catalog source from its dictionary (without ``layout`` before 0.4.0b2)."""
    layout = TextLayout(**data.get("layout", {}))
    return _resolve(CatalogSource(**{**data, "layout": layout}), base_dir)


def _resolve(source: CatalogSource, base_dir: Path | None) -> CatalogSource:
    """Resolve the catalog path of a source relative to the session directory."""
    if not source.path or base_dir is None:
        return source
    path = Path(source.path)
    if not path.is_absolute():
        source.path = str((base_dir / path).resolve())
    elif not path.exists() and (base_dir / path.name).exists():
        source.path = str(base_dir / path.name)
    return source
