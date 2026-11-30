"""Synthetic scenarios used to freeze the output of the photometric membership pipeline.

The golden files in ``tests/data/golden`` are produced by ``tests/make_golden.py`` from
these scenarios with the library code at a given commit. ``tests/test_golden_membership.py``
re-runs the scenarios and compares the results with the stored files, so any change to the
numerical output of the pipeline is detected.

When a change of the results is intentional (e.g. a bug fix), regenerate the golden files
with ``uv run python tests/make_golden.py`` and document the change in the commit message.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mgcs_pytools.statistical_membership import compute_statistical_membership

GOLDEN_DIR = Path(__file__).parent / "data" / "golden"

# Extinction ratios A_lambda/A_V of ACS/WFC F606W and F814W (Casagrande & VandenBerg 2014)
RBAND1 = 0.928
RBAND2 = 0.608

# Cluster centre and turn-off of the synthetic cluster
RA0 = 150.0
DEC0 = 2.0
TO_MAG = 18.0
TO_COLOR = 0.6

# Region of interest (rotated abscissa/ordinate frame) enclosing the upper main sequence
ROI = np.array([[-0.15, 0.03], [0.45, 0.03], [3.6, 0.40], [3.0, 0.40]])

# Area of the synthetic parallel field (deg x deg, same convention as the cluster FoV)
PARALLEL_SIDE_DEG = 0.04

OUTPUT_COLUMNS = ("membership", "delta_ebv", "mag1_drcorr", "mag2_drcorr")


@dataclass(frozen=True)
class Scenario:
    """A synthetic dataset plus the pipeline settings used to process it."""

    name: str
    method: str = "analytical"
    which_voronoi: str = "dilation"
    do_dilation: bool = True
    membership_iter: int = 100
    min_star_per_cell: int = 3
    member_threshold: float = 0.6
    minstars: int = 200
    max_iter: int = 6
    seed: int = 12345
    extra: dict[str, Any] = field(default_factory=dict)


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(name="analytical_dilation"),
    Scenario(name="montecarlo_dilation", method="montecarlo"),
    Scenario(name="analytical_wkmeans", which_voronoi="wkmeans", do_dilation=False),
)


def _field_population(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (mag1, mag2) of a broad Galactic-field-like CMD population."""
    mag1 = rng.uniform(16.0, 22.5, n)
    color = rng.normal(1.0, 0.35, n)
    return mag1, mag1 - color


def make_catalogs(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a synthetic cluster catalog (with contaminants) and a parallel field catalog.

    The cluster main sequence is reddened by a linear differential reddening gradient
    along RA, so the differential reddening correction has a real signal to recover.

    Parameters
    ----------
    seed : int
        Seed of the random generator.

    Returns
    -------
    df_cluster : DataFrame
        Target catalog with columns ``ra``, ``dec``, ``mag1``, ``mag2``, ``mag1_err``,
        ``mag2_err`` and ``is_member`` (ground truth, not used by the pipeline).
    df_field : DataFrame
        Parallel field catalog with columns ``ra``, ``dec``, ``mag1``, ``mag2``.
    """
    rng = np.random.default_rng(seed)
    half = 0.03

    # cluster members: concentrated spatially, main sequence below the turn-off
    n_memb = 1500
    ra_m = np.clip(rng.normal(RA0, 0.012, n_memb), RA0 - half, RA0 + half)
    dec_m = np.clip(rng.normal(DEC0, 0.012, n_memb), DEC0 - half, DEC0 + half)
    mag1_m = rng.uniform(TO_MAG - 1.0, TO_MAG + 4.0, n_memb)
    color_m = TO_COLOR + 0.15 * (mag1_m - TO_MAG) + 0.02 * (mag1_m - TO_MAG) ** 2

    # differential reddening gradient: dE(B-V) in [-0.04, 0.04] across the field
    debv = 0.04 * (ra_m - RA0) / half
    a1 = 3.1 * RBAND1 * debv
    a2 = 3.1 * RBAND2 * debv
    err_m = 0.005 + 0.02 * np.exp(mag1_m - (TO_MAG + 4.0))
    mag1_m = mag1_m + a1 + rng.normal(0.0, err_m)
    mag2_m = mag1_m - color_m - (a1 - a2) + rng.normal(0.0, err_m)

    # contaminants in the cluster FoV
    n_cont = 1200
    ra_c = rng.uniform(RA0 - half, RA0 + half, n_cont)
    dec_c = rng.uniform(DEC0 - half, DEC0 + half, n_cont)
    mag1_c, mag2_c = _field_population(rng, n_cont)

    df_cluster = pd.DataFrame(
        {
            "ra": np.concatenate([ra_m, ra_c]),
            "dec": np.concatenate([dec_m, dec_c]),
            "mag1": np.concatenate([mag1_m, mag1_c]),
            "mag2": np.concatenate([mag2_m, mag2_c]),
            "is_member": np.concatenate([np.ones(n_memb, bool), np.zeros(n_cont, bool)]),
        }
    )
    df_cluster["mag1_err"] = 0.005 + 0.02 * np.exp(df_cluster["mag1"] - (TO_MAG + 4.0))
    df_cluster["mag2_err"] = df_cluster["mag1_err"]

    # parallel field: same contaminant density, smaller area, offset position
    density = n_cont / (2 * half) ** 2
    n_par = int(round(density * PARALLEL_SIDE_DEG**2))
    side = PARALLEL_SIDE_DEG / 2
    mag1_f, mag2_f = _field_population(rng, n_par)
    df_field = pd.DataFrame(
        {
            "ra": rng.uniform(RA0 + 0.1 - side, RA0 + 0.1 + side, n_par),
            "dec": rng.uniform(DEC0 + 0.1 - side, DEC0 + 0.1 + side, n_par),
            "mag1": mag1_f,
            "mag2": mag2_f,
        }
    )
    return df_cluster, df_field


def run_scenario(
    scenario: Scenario, mc_seed: int | None = None, **pipeline_kwargs: Any
) -> pd.DataFrame:
    """Run the photometric membership pipeline on a scenario.

    Parameters
    ----------
    scenario : Scenario
        Scenario to run.
    mc_seed : int or None, optional
        Seed of the random generator used by the Monte Carlo membership.
        Defaults to ``scenario.seed``.
    **pipeline_kwargs
        Extra keyword arguments of :func:`compute_statistical_membership`
        (e.g. ``progress_callback``).

    Returns
    -------
    DataFrame
        Pipeline output restricted to :data:`OUTPUT_COLUMNS`.
    """
    df_cluster, df_field = make_catalogs(scenario.seed)
    dr_params = {
        "rband1": RBAND1,
        "rband2": RBAND2,
        "TO_mag": TO_MAG,
        "TO_color": TO_COLOR,
        "nref": 20,
        "ord_step": 0.1,
    }
    out = compute_statistical_membership(
        df_cluster=df_cluster.drop(columns="is_member"),
        df_field=df_field,
        target_mag_col=["mag1", "mag2"],
        target_mag_col_error=["mag1_err", "mag2_err"],
        field_mag_col=["mag1", "mag2"],
        dr_params=dr_params,
        parallel_fov=PARALLEL_SIDE_DEG**2,
        member_threshold=scenario.member_threshold,
        minstars=scenario.minstars,
        racol="ra",
        deccol="dec",
        min_star_per_cell=scenario.min_star_per_cell,
        membership_iter=scenario.membership_iter,
        roi=ROI,
        which_voronoi=scenario.which_voronoi,
        do_dilation=scenario.do_dilation,
        membership_method=scenario.method,
        max_iter=scenario.max_iter,
        rng=scenario.seed if mc_seed is None else mc_seed,
        **pipeline_kwargs,
    )
    return out.loc[:, list(OUTPUT_COLUMNS)]


def golden_path(scenario: Scenario) -> Path:
    """Return the path of the golden file of a scenario."""
    return GOLDEN_DIR / f"{scenario.name}.npz"
