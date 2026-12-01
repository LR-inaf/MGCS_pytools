"""Tests of the Gaussian mixture configuration and of the stoppable MCMC run."""

from pathlib import Path

import numpy as np
import pytest

from mgcs_pytools.mcmc import (
    ComponentPrior,
    MCMCEnsembleSampler,
    MCMCProgress,
    MixtureConfig,
    VPDColumns,
    load_chain,
    save_chain,
    suggest_components,
)


def _vpd(seed: int = 0) -> np.ndarray:
    """Cluster (N=300, at (1, 2)) plus field (N=300, broad at (-1, 0)), with errors."""
    rng = np.random.default_rng(seed)
    cluster = rng.normal([1.0, 2.0], 0.2, (300, 2))
    field = rng.normal([-1.0, 0.0], 1.5, (300, 2))
    xy = np.vstack([cluster, field])
    return np.column_stack([xy, np.full((600, 2), 0.05)])


def _config(**kwargs) -> MixtureConfig:
    components = [
        ComponentPrior("cluster", (0, 2), (1, 3), (0, 1), (0, 1)),
        ComponentPrior("field", (-3, 1), (-2, 2), (0.5, 3), (0.5, 3)),
    ]
    values = {"components": components, "nwalkers": 30, "nsteps": 300, "burnin": 150, "thin": 5}
    return MixtureConfig(**{**values, **kwargs})


def test_layout_of_the_parameters() -> None:
    three = _config(components=[*_config().components, ComponentPrior("halo")], nwalkers=40)
    assert three.ndim == 17  # 5 x 3 + 2 fractions
    assert len(three.qmin()) == len(three.qmax()) == three.ndim
    assert three.parameter_names()[-2:] == ["cluster fraction", "field fraction"]
    assert three.fix_params() is None and three.lnk_params() is None
    three.components[0].fix_rho = True
    three.components[1].isotropic = True
    fixed = three.fix_params()
    assert fixed is not None and fixed[4] == 0 and np.isnan(fixed).sum() == 16
    links = three.lnk_params()
    assert links is not None and links.tolist() == [[7, 8]]


def test_validation_messages() -> None:
    assert _config().validate() == []
    bad = _config(nwalkers=10, burnin=400)
    bad.components[0].mu_x = (2, 1)
    bad.components[1].name = "cluster"
    fields = {i.field for i in bad.validate()}
    assert fields == {"components", "nwalkers", "burnin"}
    assert any(
        "at least 2" in i.message for i in MixtureConfig(components=[ComponentPrior()]).validate()
    )
    with pytest.raises(ValueError, match="walkers"):
        bad.sampler_kwargs(_vpd())


def test_suggested_components_bracket_the_cluster() -> None:
    data = _vpd()
    cluster, field, extra = suggest_components(data[:, 0], data[:, 1], ncomp=3)
    assert cluster.mu_x[0] < 1 < cluster.mu_x[1] and cluster.mu_y[0] < 2 < cluster.mu_y[1]
    assert field.sigma_x[1] > 1.5 and extra.name == "field 2"


def test_seeded_run_is_reproducible_and_recovers_the_cluster() -> None:
    config, data = _config(seed=7), _vpd()
    chains = []
    for _ in range(2):
        sampler = MCMCEnsembleSampler(**config.sampler_kwargs(data))
        assert sampler.run() == config.nsteps
        chains.append(sampler.get_chain())
    assert np.array_equal(chains[0], chains[1])
    flat = chains[0][config.burnin :: config.thin].reshape(-1, config.ndim)
    summary = config.summary(flat).set_index(["component", "parameter"])
    assert summary.loc[("cluster", "mu_x"), "median"] == pytest.approx(1.0, abs=0.05)
    assert summary.loc[("cluster", "fraction"), "median"] == pytest.approx(0.5, abs=0.06)
    fractions = summary.xs("fraction", level="parameter")["median"]
    assert fractions.sum() == pytest.approx(1.0, abs=1e-6)
    membership = config.membership(flat, data)
    assert membership.shape == (2, 600)
    assert np.allclose(membership.sum(axis=0), 1.0)
    assert membership[0, :300].mean() > 0.8 > membership[0, 300:].mean()


def test_stop_keeps_the_steps_done_and_reports_progress() -> None:
    config = _config(seed=1)
    sampler = MCMCEnsembleSampler(**config.sampler_kwargs(_vpd()))
    reports: list[MCMCProgress] = []
    calls = {"n": 0}

    def stop() -> bool:
        calls["n"] += 1
        return calls["n"] >= 40

    done = sampler.run(progress_callback=reports.append, should_stop=stop, report_every=25)
    assert done == 40 and sampler.get_chain().shape == (40, 30, config.ndim)
    assert [r.step for r in reports] == [25, 40]
    assert reports[0].walker_median.shape == (25, config.ndim)


def test_fixed_parameters_are_replaced_in_the_results() -> None:
    config = _config()
    config.components[0].fix_rho = True
    config.components[0].isotropic = True
    flat = np.random.default_rng(0).uniform(0.1, 0.9, (50, config.ndim))
    effective = config.effective_chain(flat)
    assert np.all(effective[:, 4] == 0) and np.array_equal(effective[:, 3], effective[:, 2])
    summary = config.summary(flat)
    assert summary.loc[
        summary.parameter.isin(["rho", "sigma_y"]) & (summary.component == "cluster"), "fixed"
    ].all()


def test_config_and_chain_roundtrip(tmp_path: Path) -> None:
    config = _config(columns=VPDColumns("a", "b", "c", "d"))
    config.components[0].fix_rho = True
    assert MixtureConfig.from_dict(config.to_dict()) == config
    chain = np.random.default_rng(0).normal(size=(20, 30, config.ndim))
    path = save_chain(tmp_path / "chain.h5", chain, config)
    loaded, stored = load_chain(path)
    assert np.array_equal(loaded, chain) and stored == config


def test_moves_presets_and_latex_table() -> None:
    import emcee

    from mgcs_pytools.mcmc.config import MOVES, build_moves, summary_to_latex

    for name in MOVES:
        assert all(isinstance(m, emcee.moves.Move) for m, _ in build_moves(name))
    with pytest.raises(ValueError, match="Unknown moves"):
        build_moves("teleport")
    config = _config(moves="stretch", seed=2, nsteps=200, burnin=50)
    assert MixtureConfig.from_dict(config.to_dict()).moves == "stretch"
    sampler = MCMCEnsembleSampler(**config.sampler_kwargs(_vpd()))
    sampler.run()
    flat = sampler.get_chain(flat=True, discard=50, thin=5)
    latex = summary_to_latex(config.summary(flat))
    assert latex.startswith(r"\begin{tabular}{lcc}") and r"$\mu_x$" in latex
    assert "cluster & field" in latex and latex.count(r"\\") == 7  # header + 6 parameter rows


def test_autocorrelation_time_ignores_fixed_parameters() -> None:
    from mgcs_pytools.mcmc import autocorrelation_time

    rng = np.random.default_rng(0)
    chain = rng.normal(size=(500, 20, 3))
    chain[..., 2] = 0.0  # a fixed parameter does not move
    tau = autocorrelation_time(chain, burnin=100)
    assert np.isnan(tau[2]) and np.all(tau[:2] < 5)
