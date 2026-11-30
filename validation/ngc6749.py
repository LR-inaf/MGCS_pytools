"""Validate the photometric membership pipeline against the NGC 6749 results of paper II.

Reference: "The Hubble Missing Globular Cluster Survey. II.", A&A 707, A258 (2026).

The script needs the (non versioned) catalogs in ``test_catalogs/``:

- ``NGC6749.CAT.v1``: HST photometry of the target (ACS/WFC) and parallel (WFC3/UVIS) fields;
- ``NGC6749_cat_v1_membership_paper.csv``: per-star results published in the paper
  (``membership_phot``, ``membership_kin``, ``delta_ebv``).

Run from the repository root::

    uv run python validation/ngc6749.py [--seed N] [--method montecarlo|analytical]

A summary is printed and saved, together with the per-star output, in
``test_catalogs/validation/``.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mgcs_pytools.statistical_membership import ProgressReport, compute_statistical_membership

ROOT = Path(__file__).resolve().parents[1]
CATALOG_DIR = ROOT / "test_catalogs"
HST_CATALOG = CATALOG_DIR / "NGC6749.CAT.v1"
REFERENCE_CATALOG = CATALOG_DIR / "NGC6749_cat_v1_membership_paper.csv"
OUTPUT_DIR = CATALOG_DIR / "validation"

# Parameters of the run published in paper II (see docs/GUI_PLAN.md, section 5)
DR_PARAMS: dict[str, Any] = {
    "rband1": 0.903,  # A(F606W)/A(V)
    "rband2": 0.597,  # A(F814W)/A(V)
    "TO_mag": 22.0,
    "TO_color": 1.75,
    "nref": 20,
    "ord_step": 0.2,
}
ROI = np.array([[1.0, 0.40], [2.1, 0.40], [0.3, -0.05], [-0.2, -0.05]])
WFC3_UVIS_SIDE_ARCSEC = 163.0
LITERATURE_CENTER = (286.314, 1.8999722)  # 19:05:15.36 +01:53:59.9 (deg)
PIPELINE_KWARGS: dict[str, Any] = {
    "target_mag_col": ["m6061c", "m8141c"],
    "target_mag_col_error": ["sm6061", "sm8141"],
    "field_mag_col": ["m6062c", "m8142c"],
    "parallel_fov": (WFC3_UVIS_SIDE_ARCSEC / 3600.0) ** 2,  # deg^2
    "racol": "ra",
    "deccol": "dec",
    "min_star_per_cell": 3,
    "member_threshold": 0.6,
    "which_voronoi": "dilation",
    "do_dilation": True,
}

# Values published in the paper
PAPER = {"n_stars": 50097, "n_phot_above_0.8": 41838, "n_kin_above_0.8": 1416}


def read_hst_catalog(path: Path) -> pd.DataFrame:
    """Read a whitespace-separated HST catalog whose header has ``name(N)`` columns."""
    with path.open() as fh:
        names = [re.sub(r"\(\d+\)$", "", h) for h in fh.readline().split()]
    return pd.read_csv(path, sep=r"\s+", skiprows=1, names=names)


def select_fields(cat: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the HST catalog into target (cluster) and parallel field stars."""
    good = cat[cat["oktot"] == 1]
    df_cluster = good[good["m6061c"] != 0.0].reset_index(drop=True)
    df_field = good[good["m6062c"] != 0.0].reset_index(drop=True)
    return df_cluster, df_field


class _ProgressRecorder:
    """Record iterations and spatial groups from the pipeline progress reports."""

    def __init__(self) -> None:
        self.iterations = 0
        self.n_groups = 0

    def __call__(self, report: ProgressReport) -> None:
        self.n_groups = report.n_groups
        if report.stage == "iteration":
            self.iterations = report.iteration


def _auc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Probability that a random positive scores higher than a random negative (ties 1/2)."""
    greater = (positive[:, None] > negative[None, :]).mean()
    ties = (positive[:, None] == negative[None, :]).mean()
    return float(greater + 0.5 * ties)


def compare(result: pd.DataFrame, reference: pd.DataFrame) -> dict[str, float | list[float]]:
    """Compute summary statistics of the new run and of its agreement with the paper."""
    p_new = result["membership"].to_numpy()
    p_ref = reference["membership_phot"].to_numpy()
    kin = reference["membership_kin"].to_numpy()
    e_new = result["delta_ebv"].to_numpy()
    e_ref = reference["delta_ebv"].to_numpy()
    kin_members = kin > 0.8
    kin_non_members = (kin >= 0) & (kin < 0.2)
    q_new = np.percentile(p_new, [16, 50, 84])
    q_ref = np.percentile(p_ref, [16, 50, 84])
    return {
        "n_stars": int(len(p_new)),
        "n_phot_above_0.8_new": int((p_new > 0.8).sum()),
        "n_phot_above_0.8_ref": int((p_ref > 0.8).sum()),
        "q16_q50_q84_new": [round(float(q), 3) for q in q_new],
        "q16_q50_q84_ref": [round(float(q), 3) for q in q_ref],
        "membership_corr": float(np.corrcoef(p_new, p_ref)[0, 1]),
        "membership_mean_abs_diff": float(np.abs(p_new - p_ref).mean()),
        "same_class_at_0.8": float(((p_new > 0.8) == (p_ref > 0.8)).mean()),
        "kin_members_with_phot_above_0.8_new": float((p_new[kin_members] > 0.8).mean()),
        "kin_members_with_phot_above_0.8_ref": float((p_ref[kin_members] > 0.8).mean()),
        # threshold-free quality: P(p_phot of a PM member > p_phot of a PM non-member)
        "kin_auc_new": _auc(p_new[kin_members], p_new[kin_non_members]),
        "kin_auc_ref": _auc(p_ref[kin_members], p_ref[kin_non_members]),
        "delta_ebv_corr": float(np.corrcoef(e_new, e_ref)[0, 1]),
        "delta_ebv_rms_diff": float(np.sqrt(np.mean((e_new - e_ref) ** 2))),
        "delta_ebv_std_new": float(e_new.std()),
        "delta_ebv_std_ref": float(e_ref.std()),
    }


def main() -> None:
    """Run the pipeline on NGC 6749 and compare with the published results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="NumPy seed (Monte Carlo)")
    parser.add_argument("--method", default="montecarlo", choices=["montecarlo", "analytical"])
    parser.add_argument("--iter", type=int, default=100, help="Monte Carlo realizations")
    parser.add_argument("--grids", type=int, default=1, help="grid realizations per region")
    parser.add_argument(
        "--literature-center",
        action="store_true",
        help="use the cluster center 19:05:15.36 +01:53:59.9 instead of the footprint center",
    )
    parser.add_argument(
        "--threshold-mode",
        default="per_star",
        choices=["per_star", "global"],
        help="correction threshold ('global' = original algorithm of the published run)",
    )
    parser.add_argument("--max-iter", type=int, default=20, help="maximum pipeline iterations")
    # 1000 in the published run, whose field density used the circle circumscribing the
    # parallel field (area overestimated by pi/2): 1570 gives the same regions (7 groups)
    parser.add_argument("--minstars", type=int, default=1570, help="field stars per region")
    parser.add_argument(
        "--parallel-side",
        type=float,
        default=WFC3_UVIS_SIDE_ARCSEC,
        help="side of the parallel field used to rescale field counts [arcsec]",
    )
    args = parser.parse_args()

    for path in (HST_CATALOG, REFERENCE_CATALOG):
        if not path.is_file():
            raise SystemExit(f"Missing catalog: {path}")

    df_cluster, df_field = select_fields(read_hst_catalog(HST_CATALOG))
    reference = pd.read_csv(REFERENCE_CATALOG)
    if len(reference) != len(df_cluster) or not np.allclose(
        reference["ra(1)"].to_numpy(), df_cluster["ra"].to_numpy(), rtol=0, atol=1e-9
    ):
        raise SystemExit("The reference catalog is not aligned with the selected target stars.")
    print(f"target stars: {len(df_cluster)}, parallel field stars: {len(df_field)}")

    recorder = _ProgressRecorder()
    t0 = time.perf_counter()
    result = compute_statistical_membership(
        df_cluster=df_cluster,
        df_field=df_field,
        dr_params={**DR_PARAMS, "threshold_mode": args.threshold_mode},
        roi=ROI,
        membership_method=args.method,
        membership_iter=args.iter,
        max_iter=args.max_iter,
        rng=args.seed,
        progress_callback=recorder,
        grid_realizations=args.grids,
        center=LITERATURE_CENTER if args.literature_center else None,
        **{
            **PIPELINE_KWARGS,
            "parallel_fov": (args.parallel_side / 3600.0) ** 2,
            "minstars": args.minstars,
        },
    )
    elapsed = time.perf_counter() - t0

    summary: dict[str, Any] = {
        "seed": args.seed,
        "method": args.method,
        "membership_iter": args.iter,
        "parallel_side_arcsec": args.parallel_side,
        "minstars": args.minstars,
        "grid_realizations": args.grids,
        "literature_center": args.literature_center,
        "threshold_mode": args.threshold_mode,
        "pipeline_iterations": recorder.iterations,
        "spatial_groups": recorder.n_groups,
        "runtime_s": round(elapsed, 1),
        "paper": PAPER,
        **compare(result, reference),
    }
    print(json.dumps(summary, indent=2))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = (
        f"{args.method}_seed{args.seed}_side{args.parallel_side:g}_min{args.minstars}_grids{args.grids}"
        + ("_litcenter" if args.literature_center else "")
        + f"_{args.threshold_mode}"
    )
    result.to_csv(OUTPUT_DIR / f"ngc6749_phot_{tag}.csv", index=False)
    (OUTPUT_DIR / f"ngc6749_summary_{tag}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
