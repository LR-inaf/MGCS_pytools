"""Python script equivalent to a GUI session (no Qt needed)."""

from __future__ import annotations

import pprint
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .session import CatalogSource, Session

_HEADER = '''"""Photometric membership with MGCS_pytools, exported from the GUI.

Run it with:  python {name}
"""

from mgcs_pytools.io import {io_names}
from mgcs_pytools.statistical_membership import (
    PhotometricConfig,
    compute_statistical_membership,{more_names}
)
'''


_IO_NAMES = ("TextLayout", "read_catalog", "replace_sentinels", "select_rows")


def _read_lines(var: str, source: CatalogSource, raw: str | None = None) -> list[str]:
    """Lines that read a catalog (or reuse ``raw``), replace sentinels and select rows."""
    if raw is None:
        lines = [f"{var} = {_read_call(source)}"]
    else:
        lines = [f"{var} = {raw}"]
    if source.sentinels:
        lines.append(f"{var} = replace_sentinels({var}, {source.sentinels!r})")
    if source.query:
        lines.append(f"{var} = select_rows({var}, {source.query!r})")
    return lines


def python_script(session: Session, output: str, name: str = "membership.py") -> str:
    """Source of a script that reproduces the analysis of ``session``.

    Parameters
    ----------
    session : Session
        Catalogs, row selections and configuration.
    output : str
        Catalog written by the script (format from the extension).
    name : str, optional
        File name of the script, shown in its docstring.

    Returns
    -------
    str
        The Python source.
    """
    config: dict[str, Any] = session.config.to_dict()
    lines = ["", "# catalogs"]  # the header (first line) is added when the imports are known
    spatial = session.config.field_selection.is_spatial
    if spatial:
        lines += _read_lines("catalog", session.target)
    elif session.parallel_same_file:
        lines.append(f"catalog = {_read_call(session.target)}")
        lines += _read_lines("target", session.target, raw="catalog")
        lines += _read_lines("parallel", session.parallel, raw="catalog")
    else:
        lines += _read_lines("target", session.target)
        lines += _read_lines("parallel", session.parallel)
    used = [n for n in _IO_NAMES if any(f"{n}(" in line for line in lines)] + ["write_catalog"]
    dereddened = session.config.reddening.ebv_foreground is not None
    more = ["split_catalog"] * spatial + ["add_dereddened_magnitudes"] * dereddened
    more_names = "".join(f"\n    {function}," for function in more)
    lines[0] = _HEADER.format(name=name, io_names=", ".join(used), more_names=more_names)
    lines += [
        "",
        "# configuration (see the parameter reference of the documentation)",
        f"config = PhotometricConfig.from_dict({_pretty(config)})",
        "",
    ]
    if spatial:
        lines += [
            "# target and field stars, separated by position",
            "split = split_catalog(catalog, config)",
            "target, parallel, config = split.target, split.field, split.config",
        ]
    lines += [
        "result = compute_statistical_membership(target, parallel, **config.pipeline_kwargs())",
    ]
    if dereddened:
        lines.append("result = add_dereddened_magnitudes(result, config)")
    lines += [
        f"write_catalog(result, {output!r}, overwrite=True)",
        "print(",
        '    f"{(result.membership > config.member_threshold).sum()} of {len(result)} stars "',
        '    f"have membership above {config.member_threshold}"',
        ")",
        "",
    ]
    return "\n".join(lines)


def _read_call(source: CatalogSource) -> str:
    """``read_catalog`` call of a source, with an absolute path."""
    path = str(Path(source.path).resolve()) if source.path else None
    options = ", ".join(f"{k}={v!r}" for k, v in asdict(source.layout).items() if v is not None)
    layout = f", layout=TextLayout({options})" if options else ""
    return f"read_catalog({path!r}, {source.format!r}, {source.table!r}{layout})"


def _pretty(data: dict[str, Any]) -> str:
    """Python literal of a dictionary, one key per line."""
    return pprint.pformat(data, sort_dicts=False, width=88)


_KINEMATICS_HEADER = '''"""Proper-motion membership with MGCS_pytools, exported from the GUI.

Run it with:  python {name}
"""

from mgcs_pytools.io import {io_names}
from mgcs_pytools.mcmc import MCMCEnsembleSampler, MixtureConfig
'''


def kinematics_script(session: Session, output: str, name: str = "vpd_membership.py") -> str:
    """Source of a script that repeats the mixture fit of ``session``.

    Parameters
    ----------
    session : Session
        Proper-motion catalog, row selection and mixture configuration.
    output : str
        Catalog written by the script, with one membership column per component.
    name : str, optional
        File name of the script, shown in its docstring.

    Returns
    -------
    str
        The Python source.
    """
    config = session.mixture
    lines = ["", "# catalog"] + _read_lines("stars", session.kinematics)
    used = [n for n in _IO_NAMES if any(f"{n}(" in line for line in lines)] + ["write_catalog"]
    lines[0] = _KINEMATICS_HEADER.format(name=name, io_names=", ".join(used))
    columns = config.columns.as_list()
    lines += [
        f"stars = stars.dropna(subset={columns!r})",
        f"data = stars[{columns!r}].to_numpy(dtype=float)",
        "",
        "# mixture components, priors and sampler (see the parameter reference)",
        f"config = MixtureConfig.from_dict({_pretty(config.to_dict())})",
        "",
        "sampler = MCMCEnsembleSampler(**config.sampler_kwargs(data))",
        "sampler.run()",
        "flat = config.effective_chain(",
        "    sampler.get_chain(flat=True, discard=config.burnin, thin=config.thin)",
        ")",
        "print(config.summary(flat).to_string(index=False))",
        "",
        "membership = config.membership(flat, data)  # shape (components, stars)",
        "for component, p in zip(config.components, membership):",
        '    stars["membership_" + "_".join(component.name.split())] = p',
        f"write_catalog(stars, {output!r}, overwrite=True)",
        "",
    ]
    return "\n".join(lines)
