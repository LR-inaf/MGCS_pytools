"""Figures and numbers of the NGC 6749 examples of the documentation.

Runs the photometric membership (GUI recommended settings) on the HST catalog and the
two-component proper-motion fit on the GaiaHub catalog of MGCS paper II (A&A 707, A258,
2026), then saves the figures in ``docs/source/_static/images/ngc6749`` and the numbers
quoted in the text in ``test_catalogs/validation/ngc6749_docs_summary.json``.

The catalogs are not distributed with the package: put them in ``test_catalogs/`` and run

    python docs/scripts/ngc6749_examples.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np
import pandas as pd
import shapely
from matplotlib.figure import Figure
from scipy.spatial import cKDTree

from mgcs_pytools import plotting
from mgcs_pytools.io import read_catalog, select_rows
from mgcs_pytools.mcmc import MCMCEnsembleSampler, get_component_membership_from_mcmc_chain
from mgcs_pytools.statistical_membership import (
    ColumnMapping,
    PhotometricConfig,
    ReddeningParams,
    compute_statistical_membership,
    fit_fiducial_line,
    rotate_cmd,
)

ROOT = Path(__file__).resolve().parents[2]
CATALOGS = ROOT / "test_catalogs"
FIGURES = ROOT / "docs" / "source" / "_static" / "images" / "ngc6749"
SUMMARY = CATALOGS / "validation" / "ngc6749_docs_summary.json"

# --- photometric membership: the settings of the GUI user guide
CONFIG = PhotometricConfig.recommended(
    columns=ColumnMapping(
        ra="ra", dec="dec", target_band1="m6061c", target_band2="m8141c",
        target_err1="sm6061", target_err2="sm8141", field_band1="m6062c", field_band2="m8142c",
    ),
    reddening=ReddeningParams(  # ACS/WFC F606W and F814W presets
        to_mag=22.0, to_color=1.75,
        roi=[(1.0, 0.40), (2.1, 0.40), (0.3, -0.05), (-0.2, -0.05)],
    ),
    parallel_fov=0.00205,  # WFC3/UVIS, 163 x 163 arcsec
    minstars=1570,
    center=(286.314, 1.8999722),  # literature center
    seed=0,
)  # fmt: skip

# --- proper motions: selection and priors of the paper
PM_COLUMNS = [
    "hst_gaia_pmra_wmean_corr",
    "hst_gaia_pmdec_wmean_corr",
    "hst_gaia_pmra_wmean_corr_error",
    "hst_gaia_pmdec_wmean_corr_error",
]
MAX_PM_ERROR = 2 * 0.3315  # mas/yr, on sqrt(err_ra^2 + err_dec^2)
# cluster (mu_a, mu_d, sigma_a, sigma_d, rho), field (same), weight of the cluster
QMIN = np.array([-4.0, -7.0, 0.0, 0.0, -1.0, -4.0, -7.0, 1.0, 1.0, -1.0, 0.0])
QMAX = np.array([-2.0, -5.0, 2.0, 2.0, 1.0, -1.0, -3.0, 3.0, 3.0, 1.0, 1.0])
NWALKERS, NSTEPS, BURNIN, THIN = 50, 10_000, 500, 20
PARAM_LABELS = [
    r"$\mu_{\alpha*,c}$", r"$\mu_{\delta,c}$", r"$\sigma_{\alpha,c}$", r"$\sigma_{\delta,c}$",
    r"$\rho_c$", r"$\mu_{\alpha*,f}$", r"$\mu_{\delta,f}$", r"$\sigma_{\alpha,f}$",
    r"$\sigma_{\delta,f}$", r"$\rho_f$", r"$w_c$",
]  # fmt: skip


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Probability that a random positive scores higher than a random negative."""
    greater = (positive[:, None] > negative[None, :]).mean()
    ties = (positive[:, None] == negative[None, :]).mean()
    return float(greater + 0.5 * ties)


def save(fig: Figure, name: str) -> None:
    fig.savefig(FIGURES / name, dpi=110)
    print("saved", name)


def photometry() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    catalog = read_catalog(CATALOGS / "NGC6749.CAT.v1")
    target = select_rows(catalog, "m6061c > 0 and oktot == 1")
    parallel = select_rows(catalog, "m6062c > 0 and oktot == 1")
    t0 = time.time()
    result = compute_statistical_membership(target, parallel, **CONFIG.pipeline_kwargs())
    p = result["membership"].to_numpy()
    summary = {
        "n_target": len(target),
        "n_parallel": len(parallel),
        "run_time_s": round(time.time() - t0),
        "n_above_0.6": int((p > 0.6).sum()),
        "n_above_0.8": int((p > 0.8).sum()),
        "p_percentiles_16_50_84": [round(float(q), 2) for q in np.percentile(p, [16, 50, 84])],
        "delta_ebv_p5_p95": [
            round(float(q), 3) for q in np.percentile(result["delta_ebv"], [5, 95])
        ],
    }
    return result, parallel, summary


def photometry_figures(result: pd.DataFrame, parallel: pd.DataFrame) -> None:
    c, r = CONFIG.columns, CONFIG.reddening
    b1, b2 = result[c.target_band1 + "_drcorr"], result[c.target_band2 + "_drcorr"]
    f1, f2 = parallel[c.field_band1], parallel[c.field_band2]
    labels: dict[str, Any] = {"blabel": "F606W", "vlabel": "F814W"}
    limits: dict[str, Any] = {"xlim": (1.2, 3.1), "ylim": (26.8, 17.5)}
    fig = Figure(figsize=(10, 9), layout="constrained")
    plotting.plot_membership_overview(
        b1, b2, f1, f2, result["membership"], fig=fig, **labels, **limits
    )
    save(fig, "membership_overview.png")
    fig = Figure(figsize=(10, 9), layout="constrained")
    plotting.plot_decontamination_snapshot(
        b1, b2, f1, f2, result["membership"], 0.6, fig=fig, **labels, **limits
    )
    save(fig, "decontamination.png")
    fig = Figure(figsize=(7, 6), layout="constrained")
    center = CONFIG.center or (None, None)
    plotting.plot_reddening_map(
        result[c.ra], result[c.dec], ra0=center[0], dec0=center[1],
        delta_E_B_V=result["delta_ebv"], ax=fig.subplots(),
    )  # fmt: skip
    save(fig, "reddening_map.png")
    # rotated CMD of the uncorrected magnitudes, with the region of interest
    assert r.to_mag is not None and r.to_color is not None and r.roi is not None
    x, y = rotate_cmd(
        result[c.target_band1].to_numpy(), result[c.target_band2].to_numpy(),
        r.rband1, r.rband2, r.to_mag, r.to_color,
    )  # fmt: skip
    inside = shapely.contains_xy(shapely.Polygon(r.roi), x, y)
    fiducial = fit_fiducial_line(y[inside], x[inside], r.ord_step)
    fig = Figure(figsize=(6, 6), layout="constrained")
    ax = fig.subplots()
    plotting.plot_rotated_cmd(x, y, roi=r.roi, fiducial=fiducial, reference=inside, ax=ax)
    ax.set(xlim=(-1.5, 3.5), ylim=(1.0, -1.2))
    save(fig, "rotated_cmd.png")


def proper_motions() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, Any]]:
    gaiahub = read_catalog(CATALOGS / "NGC6749_GAIAHUB_REWIND_CORR.csv")
    error = np.hypot(gaiahub[PM_COLUMNS[2]], gaiahub[PM_COLUMNS[3]])
    sample = gaiahub[(error < MAX_PM_ERROR) & (gaiahub["oktot"] == 1)].copy()
    data = sample[PM_COLUMNS].to_numpy()
    np.random.seed(0)  # initial positions of the walkers
    sampler = MCMCEnsembleSampler(
        data=data, nwalkers=NWALKERS, nsteps=NSTEPS, ncomp=2, par_per_comp=5,
        qmin=QMIN, qmax=QMAX, pmodel="bivariate_normal",
    )  # fmt: skip
    t0 = time.time()
    sampler.run_emcee()
    chain = sampler.get_chain()
    flat = sampler.get_chain(flat=True, discard=BURNIN, thin=THIN)
    p_kin = get_component_membership_from_mcmc_chain(flat, data, ncomp=2, par_per_comp=5)[0]
    sample["membership_kin"] = p_kin
    q = np.percentile(flat, [16, 50, 84], axis=0)
    summary = {
        "n_pm_stars": len(sample),
        "run_time_s": round(time.time() - t0),
        "median": [round(float(v), 3) for v in q[1]],
        "err_minus": [round(float(v), 3) for v in q[1] - q[0]],
        "err_plus": [round(float(v), 3) for v in q[2] - q[1]],
        "n_kin_above_0.8": int((p_kin > 0.8).sum()),
        "n_kin_below_0.2": int((p_kin < 0.2).sum()),
    }
    return sample, chain, flat, summary


def proper_motion_figures(sample: pd.DataFrame, chain: np.ndarray, flat: np.ndarray) -> None:
    fig = Figure(layout="constrained")
    plotting.plot_vpd_and_mdist_component(
        sample[PM_COLUMNS[0]], sample[PM_COLUMNS[1]], flat, membership=sample["membership_kin"],
        ncomp=2, component_labels=["cluster", "field"], xlim=(-8, 3), ylim=(-11, 0), fig=fig,
        vpd_xlabel=r"$\mu_{\alpha*}$ [mas/yr]", vpd_ylabel=r"$\mu_{\delta}$ [mas/yr]",
    )  # fmt: skip
    save(fig, "vpd.png")
    fig = Figure(figsize=(8, 8))
    plotting.plot_corner(
        flat[:, [0, 1, 2, 3, 10]], labels=[PARAM_LABELS[i] for i in (0, 1, 2, 3, 10)], fig=fig
    )
    save(fig, "corner_cluster.png")
    fig = Figure(figsize=(9, 9), layout="constrained")
    plotting.traceplots(chain, burnin=BURNIN, labels=PARAM_LABELS, fig=fig)
    save(fig, "traces.png")


def cross_check(result: pd.DataFrame, sample: pd.DataFrame) -> tuple[dict[str, Any], Figure]:
    """Photometric membership of the stars with a proper-motion membership."""
    tree = cKDTree(result[["ra", "dec"]].to_numpy())
    dist, index = tree.query(sample[["ra.1", "dec.1"]].to_numpy())  # HST positions
    matched = dist < 1e-6
    p_phot = result["membership"].to_numpy()[index[matched]]
    p_kin = sample["membership_kin"].to_numpy()[matched]
    members, non_members = p_kin > 0.8, p_kin < 0.2
    fig = Figure(figsize=(6, 4), layout="constrained")
    ax = fig.subplots()
    bins = [i / 20 for i in range(21)]
    ax.hist(p_phot[members], bins=bins, alpha=0.7, label=f"PM members ({members.sum()})")
    ax.hist(
        p_phot[non_members], bins=bins, alpha=0.7, label=f"PM non-members ({non_members.sum()})"
    )
    ax.set(xlabel="photometric membership", ylabel="stars", yscale="log")
    ax.legend(loc="upper center")
    summary = {
        "n_matched": int(matched.sum()),
        "auc": round(auc(p_phot[members], p_phot[non_members]), 3),
        "pm_members_with_phot_above_0.6": round(float((p_phot[members] > 0.6).mean()), 3),
        "pm_non_members_with_phot_above_0.6": round(float((p_phot[non_members] > 0.6).mean()), 3),
    }
    return summary, fig


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({"font.size": 11}):
        result, parallel, phot = photometry()
        photometry_figures(result, parallel)
        sample, chain, flat, pm = proper_motions()
        proper_motion_figures(sample, chain, flat)
        check, fig = cross_check(result, sample)
        save(fig, "phot_vs_pm.png")
    summary = {"photometry": phot, "proper_motions": pm, "cross_check": check}
    SUMMARY.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
