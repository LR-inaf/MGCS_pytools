"""Configuration of the Gaussian mixture fit of a vector point diagram.

:class:`MixtureConfig` describes a mixture of any number of bivariate Gaussian components
(:class:`ComponentPrior`), the sampler settings and the catalog columns. It builds the
arrays expected by :class:`~mgcs_pytools.mcmc.MCMCEnsembleSampler` (``qmin``, ``qmax``,
``fix_params``, ``lnk_params``), validates them, summarizes the posterior and computes the
membership of every star to every component.

Example
-------
>>> config = MixtureConfig(components=[
...     ComponentPrior("cluster", mu_x=(-4, -2), mu_y=(-7, -5), sigma_x=(0, 2), sigma_y=(0, 2)),
...     ComponentPrior("field", mu_x=(-4, -1), mu_y=(-7, -3), sigma_x=(1, 3), sigma_y=(1, 3)),
... ])
>>> config.ndim
11
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from mgcs_pytools.statistical_membership.config import ValidationIssue, param

PAR_PER_COMP = 5

MOVES: dict[str, str] = {
    "de_snooker": "Differential evolution (80%) + snooker (20%)",
    "stretch": "Stretch (affine invariant, emcee default)",
    "de": "Differential evolution",
    "walk": "Walk",
    "kde": "Kernel density estimate",
}
"""Moves of the walkers offered by :class:`MixtureConfig` (see :func:`build_moves`)."""

AUTOCORR_FACTOR = 50
"""A chain is long enough when it spans this many autocorrelation times (emcee advice)."""


def build_moves(name: str) -> list[tuple[Any, float]]:
    """emcee moves of a :data:`MOVES` key.

    ``"de_snooker"`` mixes differential-evolution moves with snooker moves, which can jump
    between separated modes: the default, robust for mixtures. ``"stretch"`` is the
    affine-invariant move of emcee, efficient for unimodal, moderately correlated
    posteriors. ``"de"`` uses differential evolution only, ``"walk"`` the walk move and
    ``"kde"`` proposals from a kernel density estimate of the walkers (it needs many
    walkers).
    """
    import emcee

    moves = emcee.moves
    table: dict[str, list[tuple[Any, float]]] = {
        "de_snooker": [(moves.DEMove(), 0.8), (moves.DESnookerMove(), 0.2)],
        "stretch": [(moves.StretchMove(), 1.0)],
        "de": [(moves.DEMove(), 1.0)],
        "walk": [(moves.WalkMove(), 1.0)],
        "kde": [(moves.KDEMove(), 1.0)],
    }
    if name not in table:
        raise ValueError(f"Unknown moves {name!r}; use one of {tuple(MOVES)}.")
    return table[name]


def autocorrelation_time(chain: NDArray, burnin: int = 0) -> NDArray:
    """Integrated autocorrelation time of every parameter, in steps.

    Parameters
    ----------
    chain : NDArray
        Samples, shape (steps, walkers, ndim).
    burnin : int, optional
        Initial steps to discard. Default is 0.

    Returns
    -------
    NDArray
        Time of each parameter (NaN for parameters that do not move, e.g. fixed ones).
        The estimate is unreliable when the chain is shorter than about 50 times.
    """
    import emcee

    samples = np.asarray(chain, dtype=float)[burnin:]
    tau = np.full(samples.shape[-1], np.nan)
    moving = samples.std(axis=(0, 1)) > 0
    if moving.any() and len(samples) > 1:
        # emcee logs a warning for short chains: the caller reports the length itself
        emcee_logger = logging.getLogger("emcee.autocorr")
        disabled, emcee_logger.disabled = emcee_logger.disabled, True
        try:
            with np.errstate(divide="ignore", invalid="ignore"):
                tau[moving] = emcee.autocorr.integrated_time(samples[..., moving], quiet=True)
        finally:
            emcee_logger.disabled = disabled
    return tau


PARAMETERS = ("mu_x", "mu_y", "sigma_x", "sigma_y", "rho")
"""Parameters of each component, in the order of the sampler."""

Range = tuple[float, float]


@dataclass
class ComponentPrior:
    """Uniform priors of one bivariate Gaussian component.

    Attributes
    ----------
    name : str
        Name of the component (e.g. ``"cluster"``), used in plots and exported columns.
    mu_x, mu_y : tuple of float
        Ranges of the mean along x and y (e.g. proper motions in RA and Dec, mas/yr).
    sigma_x, sigma_y : tuple of float
        Ranges of the intrinsic dispersions (same unit), errors excluded.
    rho : tuple of float
        Range of the correlation coefficient, within [-1, 1].
    fraction : tuple of float
        Range of the fraction of stars in the component (ignored for the last component,
        whose fraction is one minus the others).
    fix_rho : bool
        Fix the correlation coefficient to 0 (axis-aligned component).
    isotropic : bool
        Use the same dispersion along x and y.
    """

    name: str = "component"
    mu_x: Range = (-10.0, 10.0)
    mu_y: Range = (-10.0, 10.0)
    sigma_x: Range = (0.0, 5.0)
    sigma_y: Range = (0.0, 5.0)
    rho: Range = (-1.0, 1.0)
    fraction: Range = (0.0, 1.0)
    fix_rho: bool = False
    isotropic: bool = False

    def ranges(self) -> list[Range]:
        """Prior ranges of the five parameters, in the sampler order."""
        return [self.mu_x, self.mu_y, self.sigma_x, self.sigma_y, self.rho]


@dataclass
class VPDColumns:
    """Catalog columns of the vector point diagram."""

    x: str = param(
        "pmra",
        label="X column",
        help="Values along the x axis, e.g. the proper motion in RA (mu_alpha* cos dec).",
        anchor="mcmc-columns",
    )
    y: str = param(
        "pmdec",
        label="Y column",
        help="Values along the y axis, e.g. the proper motion in Dec.",
        anchor="mcmc-columns",
    )
    err_x: str = param(
        "pmra_error",
        label="X error column",
        help="Measurement error of the x values; it is added to the dispersion of every "
        "component in the likelihood.",
        anchor="mcmc-columns",
    )
    err_y: str = param(
        "pmdec_error",
        label="Y error column",
        help="Measurement error of the y values.",
        anchor="mcmc-columns",
    )

    def as_list(self) -> list[str]:
        """Columns in the order of the sampler data: x, y, err_x, err_y."""
        return [self.x, self.y, self.err_x, self.err_y]


@dataclass
class MixtureConfig:
    """Mixture of bivariate Gaussians and settings of its MCMC fit."""

    columns: VPDColumns = field(default_factory=VPDColumns)
    components: list[ComponentPrior] = field(default_factory=list)
    nwalkers: int = param(
        50,
        label="Walkers",
        help="Number of walkers of the ensemble sampler; at least twice the number of free "
        "parameters.",
        minimum=2,
        anchor="mcmc-sampler",
    )
    nsteps: int = param(
        10000,
        label="Steps",
        help="Number of steps of every walker.",
        minimum=1,
        anchor="mcmc-sampler",
    )
    burnin: int = param(
        500,
        label="Burn-in",
        help="Initial steps discarded from the posterior, while the walkers move from their "
        "random starting points to the high-probability region. Check them in the trace plots.",
        minimum=0,
        anchor="mcmc-sampler",
    )
    thin: int = param(
        20,
        label="Thinning",
        help="Only one step every 'thin' is kept, to reduce the correlation between "
        "consecutive samples.",
        minimum=1,
        anchor="mcmc-sampler",
    )
    moves: str = param(
        "de_snooker",
        label="Walker moves",
        help="How the walkers propose new positions. 'de_snooker' (default): differential "
        "evolution plus snooker moves, which can jump between separated modes, robust for "
        "mixtures; 'stretch': the affine-invariant move of emcee, efficient for unimodal "
        "posteriors; 'de': differential evolution only; 'walk': walk move; 'kde': kernel "
        "density estimate of the walkers (needs many walkers).",
        choices=tuple(MOVES),
        anchor="mcmc-sampler",
    )
    seed: int | None = param(
        None,
        label="Random seed",
        help="Seed of the starting points and moves of the walkers, for reproducible fits.",
        anchor="mcmc-sampler",
    )

    # ------------------------------------------------------------------ layout
    @property
    def ncomp(self) -> int:
        """Number of components."""
        return len(self.components)

    @property
    def ndim(self) -> int:
        """Number of sampled parameters (5 per component plus the fractions)."""
        return PAR_PER_COMP * self.ncomp + max(self.ncomp - 1, 1)

    def parameter_names(self) -> list[str]:
        """Names of the sampled parameters, e.g. ``"cluster mu_x"``, ``"cluster fraction"``."""
        names = [f"{c.name} {p}" for c in self.components for p in PARAMETERS]
        weighted = self.components[:-1] if self.ncomp > 1 else self.components
        return names + [f"{c.name} fraction" for c in weighted]

    def qmin(self) -> NDArray:
        """Lower prior limits, in the sampler order."""
        return np.array([r[0] for r in self._ranges()], dtype=float)

    def qmax(self) -> NDArray:
        """Upper prior limits, in the sampler order."""
        return np.array([r[1] for r in self._ranges()], dtype=float)

    def _ranges(self) -> list[Range]:
        ranges = [r for c in self.components for r in c.ranges()]
        weighted = self.components[:-1] if self.ncomp > 1 else self.components
        return ranges + [c.fraction for c in weighted]

    def fix_params(self) -> NDArray | None:
        """Fixed values (NaN for free parameters), or None if nothing is fixed."""
        fixed = np.full(self.ndim, np.nan)
        for i, c in enumerate(self.components):
            if c.fix_rho:
                fixed[i * PAR_PER_COMP + 4] = 0.0
        return None if np.isnan(fixed).all() else fixed

    def lnk_params(self) -> NDArray | None:
        """``(source, target)`` index pairs of linked parameters, or None."""
        links = [
            (i * PAR_PER_COMP + 2, i * PAR_PER_COMP + 3)
            for i, c in enumerate(self.components)
            if c.isotropic
        ]
        return np.array(links, dtype=int) if links else None

    def sampler_kwargs(self, data: NDArray) -> dict[str, Any]:
        """Keyword arguments of :class:`~mgcs_pytools.mcmc.MCMCEnsembleSampler`.

        Raises
        ------
        ValueError
            If the configuration has validation errors.
        """
        errors = [i for i in self.validate() if i.severity == "error"]
        if errors:
            raise ValueError("; ".join(i.message for i in errors))
        return {
            "data": data,
            "nwalkers": self.nwalkers,
            "nsteps": self.nsteps,
            "ncomp": self.ncomp,
            "par_per_comp": PAR_PER_COMP,
            "qmin": self.qmin(),
            "qmax": self.qmax(),
            "pmodel": "bivariate_normal",
            "fix_params": self.fix_params(),
            "lnk_params": self.lnk_params(),
            "moves": build_moves(self.moves),
            "seed": self.seed,
        }

    # ------------------------------------------------------------------ validation
    def validate(self) -> list[ValidationIssue]:
        """Check the configuration and return the problems found (empty if valid)."""
        issues: list[ValidationIssue] = []
        if self.ncomp < 2:
            issues.append(ValidationIssue("components", "The mixture needs at least 2 components."))
        names = [c.name.strip() for c in self.components]
        if any(not n for n in names) or len(set(names)) != len(names):
            issues.append(
                ValidationIssue("components", "Components need distinct, non-empty names.")
            )
        for c in self.components:
            for label, (lo, hi) in zip(PARAMETERS + ("fraction",), c.ranges() + [c.fraction]):
                if not lo < hi:
                    issues.append(
                        ValidationIssue(
                            "components", f"{c.name}: the {label} range must have min < max."
                        )
                    )
            if c.sigma_x[0] < 0 or c.sigma_y[0] < 0:
                issues.append(
                    ValidationIssue("components", f"{c.name}: dispersions cannot be negative.")
                )
            if c.rho[0] < -1 or c.rho[1] > 1:
                issues.append(
                    ValidationIssue("components", f"{c.name}: rho must be within [-1, 1].")
                )
            if c.fraction[0] < 0 or c.fraction[1] > 1:
                issues.append(
                    ValidationIssue("components", f"{c.name}: fractions are within [0, 1].")
                )
        weighted = self.components[:-1]
        if sum(c.fraction[0] for c in weighted) >= 1:
            issues.append(
                ValidationIssue(
                    "components", "The minimum fractions leave nothing for the last component."
                )
            )
        if self.ncomp and self.nwalkers < 2 * self.ndim:
            issues.append(
                ValidationIssue(
                    "nwalkers", f"Use at least {2 * self.ndim} walkers (twice the parameters)."
                )
            )
        if self.burnin >= self.nsteps:
            issues.append(ValidationIssue("burnin", "The burn-in must be shorter than the run."))
        if not all(self.columns.as_list()):
            issues.append(ValidationIssue("columns", "Choose the four columns of the diagram."))
        return issues

    # ------------------------------------------------------------------ results
    def effective_chain(self, chain: NDArray) -> NDArray:
        """Samples with the fixed and linked parameters set as in the likelihood.

        The sampler moves every parameter within its prior, also the fixed ones; their
        values in the chain are meaningless and are replaced here.
        """
        out = np.array(chain, dtype=float, copy=True)
        fixed = self.fix_params()
        if fixed is not None:
            mask = ~np.isnan(fixed)
            out[..., mask] = fixed[mask]
        links = self.lnk_params()
        if links is not None:
            for source, target in links:
                out[..., target] = out[..., source]
        return out

    def summary(self, flat: NDArray) -> pd.DataFrame:
        """Median and 16th-84th percentile errors of every parameter, with all fractions.

        Parameters
        ----------
        flat : NDArray
            Flattened posterior samples, shape (nsamples, ndim).

        Returns
        -------
        DataFrame
            One row per parameter (component, parameter, median, err_minus, err_plus,
            fixed: True for fixed or linked parameters), including the fraction of the
            last component.
        """
        samples = self.effective_chain(flat)
        if self.ncomp > 1:
            last = 1.0 - samples[:, -(self.ncomp - 1) :].sum(axis=1)
            samples = np.column_stack((samples, last))
        names = [(c.name, p) for c in self.components for p in PARAMETERS]
        names += [(c.name, "fraction") for c in self.components]
        fixed = self.fix_params()
        links = self.lnk_params()
        linked = set() if links is None else {int(t) for _, t in links}
        q16, q50, q84 = np.percentile(samples, [16, 50, 84], axis=0)
        rows = []
        for i, (component, parameter) in enumerate(names):
            is_fixed = bool(fixed is not None and i < self.ndim and not np.isnan(fixed[i]))
            rows.append(
                {
                    "component": component,
                    "parameter": parameter,
                    "median": q50[i],
                    "err_minus": q50[i] - q16[i],
                    "err_plus": q84[i] - q50[i],
                    "fixed": is_fixed or i in linked,
                }
            )
        return pd.DataFrame(rows)

    def membership(self, flat: NDArray, data: NDArray, batch_size: int = 1000) -> NDArray:
        """Probability of every star to belong to every component, shape (ncomp, nstars)."""
        from .utils import get_component_membership_from_mcmc_chain

        return get_component_membership_from_mcmc_chain(
            self.effective_chain(flat), data, self.ncomp, PAR_PER_COMP, batch_size
        )

    # ------------------------------------------------------------------ conversion
    def to_dict(self) -> dict[str, Any]:
        """Plain (JSON serializable) dictionary of the configuration."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MixtureConfig:
        """Build a configuration from :meth:`to_dict` output."""
        data = dict(data)
        columns = VPDColumns(**data.pop("columns", {}))
        components = []
        for c in data.pop("components", []):
            c = dict(c)
            for f in fields(ComponentPrior):
                if f.name in c and isinstance(c[f.name], list):
                    c[f.name] = (float(c[f.name][0]), float(c[f.name][1]))
            components.append(ComponentPrior(**c))
        return cls(columns=columns, components=components, **data)

    def to_json(self) -> str:
        """JSON text of the configuration."""
        return json.dumps(self.to_dict(), indent=2)


def suggest_components(x: NDArray, y: NDArray, ncomp: int = 2) -> list[ComponentPrior]:
    """Priors suggested from the data: a compact cluster and broad field components.

    The cluster is centered on the densest point of the diagram (peak of a 2D histogram),
    with means within 1 unit of it and dispersions below 1; the means of the field
    components cover the 5th-95th percentile range of the data, their dispersions 0.5 to 3
    times the standard deviation. They are starting points to be checked on the diagram.

    Parameters
    ----------
    x, y : NDArray
        Values of the stars (e.g. proper motions).
    ncomp : int, optional
        Number of components (at least 2). Default is 2.

    Returns
    -------
    list of ComponentPrior
        ``cluster``, ``field`` and, for more components, ``field 2``, ``field 3``...
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    lo_x, hi_x = np.percentile(x, [1, 99])
    lo_y, hi_y = np.percentile(y, [1, 99])
    bins = max(10, int(np.sqrt(len(x))))
    counts, xe, ye = np.histogram2d(x, y, bins=bins, range=[[lo_x, hi_x], [lo_y, hi_y]])
    ix, iy = np.unravel_index(np.argmax(counts), counts.shape)
    peak_x, peak_y = (xe[ix] + xe[ix + 1]) / 2, (ye[iy] + ye[iy + 1]) / 2
    sd = float(max(np.std(x), np.std(y)))
    cluster = ComponentPrior(
        "cluster",
        mu_x=(round(float(peak_x) - 1, 2), round(float(peak_x) + 1, 2)),
        mu_y=(round(float(peak_y) - 1, 2), round(float(peak_y) + 1, 2)),
        sigma_x=(0.0, 1.0),
        sigma_y=(0.0, 1.0),
    )
    # the field mean can sit far from the median of the data (the cluster pulls it):
    # its prior covers the 5th-95th percentile range
    q05_x, q95_x = np.percentile(x, [5, 95])
    q05_y, q95_y = np.percentile(y, [5, 95])
    fields_ = [
        ComponentPrior(
            "field" if k == 0 else f"field {k + 1}",
            mu_x=(round(float(q05_x), 2), round(float(q95_x), 2)),
            mu_y=(round(float(q05_y), 2), round(float(q95_y), 2)),
            sigma_x=(round(0.5 * sd, 2), round(3 * sd, 2)),
            sigma_y=(round(0.5 * sd, 2), round(3 * sd, 2)),
        )
        for k in range(max(ncomp, 2) - 1)
    ]
    return [cluster, *fields_]


# ---------------------------------------------------------------------- chains on disk
def save_chain(
    path: str | Path, chain: NDArray, config: MixtureConfig, log_prob: NDArray | None = None
) -> Path:
    """Write a chain (steps, walkers, ndim) and its configuration to an HDF5 file."""
    import h5py

    path = Path(path)
    with h5py.File(path, "w") as f:
        f.create_dataset("chain", data=chain, compression="gzip")
        if log_prob is not None:
            f.create_dataset("log_prob", data=log_prob, compression="gzip")
        f.attrs["mixture_config"] = config.to_json()
    return path


def load_chain(path: str | Path) -> tuple[NDArray, MixtureConfig | None]:
    """Read a chain written by :func:`save_chain` or by emcee's ``HDFBackend``.

    Returns
    -------
    chain : NDArray
        Samples, shape (steps, walkers, ndim).
    config : MixtureConfig or None
        The configuration stored with the chain (None for emcee files).
    """
    import h5py

    with h5py.File(path, "r") as f:
        if "chain" in f:
            text = f.attrs.get("mixture_config")
            config = MixtureConfig.from_dict(json.loads(text)) if text else None
            return np.asarray(f["chain"]), config
        if "mcmc" in f and "chain" in f["mcmc"]:  # emcee HDFBackend
            group = f["mcmc"]
            steps = int(group.attrs.get("iteration", group["chain"].shape[0]))
            return np.asarray(group["chain"][:steps]), None
    raise ValueError(f"No MCMC chain found in {path}.")


# ---------------------------------------------------------------------- documentation
MIXTURE_SECTIONS: dict[str, tuple[str, str]] = {
    "mcmc-columns": (
        "Diagram columns",
        "Which catalog columns hold the two coordinates of the diagram and their errors.",
    ),
    "mcmc-sampler": (
        "Sampler",
        "Settings of the ensemble MCMC sampler and of the posterior samples.",
    ),
}
"""Documentation sections of the mixture settings, by anchor: (title, introduction)."""

COMPONENT_REFERENCE = """\
.. _mcmc-components:

Components
----------

Each component is a bivariate Gaussian with uniform priors on its parameters. Add one
component per clump of the diagram; their order does not matter, but the priors of the
means should cover only the clump of each component, so that the components do not swap
during the sampling.

**Name**
   Used in the plots and in the exported columns (``membership_<name>``).

**Mean x, mean y** (``mu_x``, ``mu_y``)
   Prior ranges of the mean of the component.

**Dispersion x, dispersion y** (``sigma_x``, ``sigma_y``)
   Prior ranges of the intrinsic dispersions; the error of every star is added in
   quadrature in the likelihood.

**Correlation** (``rho``)
   Prior range of the correlation coefficient, within [-1, 1]. **ρ = 0** fixes it to 0.

**Isotropic**
   Use the same dispersion along x and y (``sigma_y`` is linked to ``sigma_x``).

**Fraction**
   Prior range of the fraction of stars in the component; the last component takes the
   rest, so the fractions always sum to one.
"""


def mixture_reference_rst() -> str:
    """reStructuredText reference of the mixture settings, as shown in the GUI."""
    lines = [COMPONENT_REFERENCE]
    entries = [(f"columns.{f.name}", f) for f in fields(VPDColumns)]
    entries += [(f.name, f) for f in fields(MixtureConfig) if f.metadata]
    for anchor, (title, intro) in MIXTURE_SECTIONS.items():
        lines += [f".. _{anchor}:", "", title, "-" * len(title), "", intro, ""]
        for name, f in entries:
            if f.metadata.get("anchor") != anchor:
                continue
            default = "not set" if f.default is None else f"``{f.default!r}``"
            lines += [f"**{f.metadata['label']}** (``{name}``)", f"   {f.metadata['help']}", "",
                      f"   Default: {default}.", ""]  # fmt: skip
    return "\n".join(lines)


_LATEX_SYMBOLS = {
    "mu_x": r"$\mu_x$",
    "mu_y": r"$\mu_y$",
    "sigma_x": r"$\sigma_x$",
    "sigma_y": r"$\sigma_y$",
    "rho": r"$\rho$",
    "fraction": r"$f$",
}


def _latex_value(median: float, minus: float, plus: float, fixed: bool) -> str:
    """``$m^{+p}_{-m}$`` with two significant digits on the smaller error."""
    if fixed:
        return f"${median:g}$ (fixed)"
    smallest = min(abs(minus), abs(plus))
    decimals = max(0, 1 - int(np.floor(np.log10(smallest)))) if smallest > 0 else 3
    return f"${median:.{decimals}f}^{{+{plus:.{decimals}f}}}_{{-{minus:.{decimals}f}}}$"


def summary_to_latex(summary: pd.DataFrame) -> str:
    """LaTeX ``tabular`` of :meth:`MixtureConfig.summary`, one column per component."""
    components = list(dict.fromkeys(summary["component"]))
    parameters = list(dict.fromkeys(summary["parameter"]))
    table = summary.set_index(["parameter", "component"])
    lines = [
        r"\begin{tabular}{l" + "c" * len(components) + "}",
        r"\hline",
        "Parameter & " + " & ".join(components) + r" \\",
        r"\hline",
    ]
    for parameter in parameters:
        cells = []
        for component in components:
            r = table.loc[(parameter, component)]
            cells.append(_latex_value(r["median"], r["err_minus"], r["err_plus"], bool(r["fixed"])))
        lines.append(f"{_LATEX_SYMBOLS.get(parameter, parameter)} & " + " & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}", ""]
    return "\n".join(lines)
