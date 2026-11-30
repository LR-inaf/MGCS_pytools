"""Regression tests: the pipeline output must match the stored golden files.

Deterministic scenarios are compared star by star. The Monte Carlo scenario is compared
through summary statistics, with tolerances set to about three times the seed-to-seed
scatter measured on six random seeds, so that a different random stream passes while a
systematic change of the results fails.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from golden_scenarios import (
    OUTPUT_COLUMNS,
    SCENARIOS,
    Scenario,
    golden_path,
    make_catalogs,
    run_scenario,
)

DETERMINISTIC = [s for s in SCENARIOS if s.method == "analytical"]
MONTECARLO = [s for s in SCENARIOS if s.method == "montecarlo"]


def _load_golden(scenario: Scenario) -> pd.DataFrame:
    data = np.load(golden_path(scenario))
    return pd.DataFrame({col: data[col] for col in OUTPUT_COLUMNS}, index=data["index"])


def _summary(membership: np.ndarray, is_member: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(membership.mean()),
        "frac_above_0.8": float((membership > 0.8).mean()),
        "q16": float(np.percentile(membership, 16)),
        "q50": float(np.percentile(membership, 50)),
        "mean_true_members": float(membership[is_member].mean()),
        "mean_contaminants": float(membership[~is_member].mean()),
    }


MC_TOLERANCES = {
    "mean": 0.02,
    "frac_above_0.8": 0.03,
    "q16": 0.12,
    "q50": 0.03,
    "mean_true_members": 0.015,
    "mean_contaminants": 0.05,
}


@pytest.mark.parametrize("scenario", DETERMINISTIC, ids=lambda s: s.name)
def test_deterministic_scenario_matches_golden(scenario: Scenario) -> None:
    golden = _load_golden(scenario)
    result = run_scenario(scenario)

    np.testing.assert_array_equal(result.index.to_numpy(), golden.index.to_numpy())
    for col in OUTPUT_COLUMNS:
        np.testing.assert_allclose(
            result[col].to_numpy(), golden[col].to_numpy(), rtol=0, atol=1e-10, err_msg=col
        )


@pytest.mark.parametrize("scenario", MONTECARLO, ids=lambda s: s.name)
def test_montecarlo_scenario_matches_golden_statistically(scenario: Scenario) -> None:
    golden = _load_golden(scenario)
    # a different random stream than the one used to build the golden file
    result = run_scenario(scenario, mc_seed=scenario.seed + 1)
    is_member = make_catalogs(scenario.seed)[0]["is_member"].to_numpy()

    expected = _summary(golden["membership"].to_numpy(), is_member)
    obtained = _summary(result["membership"].to_numpy(), is_member)
    for key, tol in MC_TOLERANCES.items():
        assert abs(obtained[key] - expected[key]) <= tol, (key, obtained[key], expected[key])

    ebv_new = result["delta_ebv"].to_numpy()
    ebv_old = golden["delta_ebv"].to_numpy()
    assert np.corrcoef(ebv_new, ebv_old)[0, 1] > 0.8
    assert np.abs(ebv_new - ebv_old).mean() < 0.01


def test_golden_scenarios_recover_injected_reddening() -> None:
    """Sanity check of the scenarios themselves: the injected gradient must be recovered."""
    scenario = DETERMINISTIC[0]
    df_cluster, _ = make_catalogs(scenario.seed)
    golden = _load_golden(scenario)
    members = df_cluster["is_member"].to_numpy()
    truth = 0.04 * (df_cluster["ra"].to_numpy() - 150.0) / 0.03

    corr = np.corrcoef(golden["delta_ebv"].to_numpy()[members], truth[members])[0, 1]
    assert corr > 0.7
    # members must have a clearly higher membership than contaminants
    p = golden["membership"].to_numpy()
    assert p[members].mean() - p[~members].mean() > 0.4
