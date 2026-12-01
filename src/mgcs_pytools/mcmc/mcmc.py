"""Wrapper around :mod:`emcee` to run ensemble MCMC fits of mixture models."""

import multiprocessing
from dataclasses import dataclass
from typing import Any, Callable

import emcee
import numpy as np
from emcee.backends import HDFBackend
from numpy.typing import NDArray

from .set_posterior import posterior


def default_moves() -> list[tuple[Any, float]]:
    """Differential evolution (80%) and snooker (20%) moves: the default of the sampler."""
    return [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]


@dataclass(frozen=True)
class MCMCProgress:
    """Progress of :meth:`MCMCEnsembleSampler.run`.

    Attributes
    ----------
    step : int
        Steps done.
    nsteps : int
        Steps requested.
    acceptance : float
        Mean acceptance fraction of the walkers so far.
    walker_median : NDArray
        Median over the walkers of every parameter, for each step since the previous
        report, shape (steps, ndim): enough to draw the evolution of the chain.
    """

    step: int
    nsteps: int
    acceptance: float
    walker_median: NDArray


class MCMCEnsembleSampler:
    """Class to run MCMC with emcee.

    This class is particularly designed to use multivariate functions as posterior,
    but it can be generalized to work with any function.
    It can manage one or more Gaussian components
    and their parameters can be either linked or frozen.

    Parameters
    ----------
    data : NDArray or None, optional
        Data to fit.
    nwalkers : int or None, optional
        Number of walkers initialized in the MCMC.
        Required unless ``from_previous_run`` is True.
    nsteps : int or None, optional
        Number of steps to run. Required unless ``from_previous_run`` is True.
    ncomp : int or None, optional
        Number of model components to use. Required unless ``from_previous_run`` is True.
    par_per_comp : int or None, optional
        Number of parameters per component.
        Required unless ``from_previous_run`` is True.
    qmin : NDArray or None, optional
        Lower limits for priors.
    qmax : NDArray or None, optional
        Upper limits for priors.
    pmodel : str or None, optional
        Model used by the posterior (see :func:`mgcs_pytools.mcmc.posterior`).
        Currently only ``"bivariate_normal"`` is supported; None raises a ``ValueError``
        at the first evaluation of the posterior.
    p0 : NDArray or None, optional
        Initial guess for the parameters.
        If None, a uniform distribution between ``qmin`` and ``qmax`` will be used,
        except for the last two parameters (the mixture weights), which are initialised
        in U(0.3, 0.6) and U(0, 0.3).
        Default is None.
    fix_params : NDArray or None, optional
        Array containing the fixed parameters. If None, no parameters will be fixed.
        Default is None.
    lnk_params : NDArray or None, optional
        Array containing the linked parameters. If None, no parameters will be linked together.
        Default is None.
    save_chains : bool, optional
        If True, the chains will be saved in an HDF5 file. Default is False.
    hdf_filename : str, optional
        Name of the HDF5 file to save the chains. Default is ``"mcmc_chains.h5"``.
    parallel : bool, optional
        If True, use multiprocessing to run the MCMC on multiple processors.
        If False, run the MCMC in a single process. Default is False.
    from_previous_run : bool, optional
        If True, load a previous MCMC run from an HDF5 file; all the other arguments
        except ``hdf_backend_kwargs`` are then ignored. Default is False.
    hdf_backend_kwargs : dict or None, optional
        Dictionary containing the parameters to use for the HDFBackend.
    moves : list or None, optional
        Moves of the walkers, as accepted by :class:`emcee.EnsembleSampler` (a move or a
        list of ``(move, weight)`` pairs). Default is None: differential evolution (80%)
        and differential-evolution snooker (20%) moves, robust for multimodal mixtures.
    seed : int or None, optional
        Seed of the initial positions of the walkers and of the moves of the sampler, for
        reproducible runs. Default is None (not reproducible).

    Attributes
    ----------
    data : NDArray or None
        Input dataset to fit.
    pmodel : str or None
        Posterior model identifier.
    nwalkers : int
        Number of ensemble walkers.
    nsteps : int
        Number of MCMC steps.
    ncomp : int
        Number of mixture components.
    par_per_comp : int
        Number of parameters per component.
    ndim : int
        Total dimensionality of the parameter space.
    qmin : NDArray or None
        Lower parameter bounds for priors.
    qmax : NDArray or None
        Upper parameter bounds for priors.
    p0 : NDArray
        Initial positions of walkers.
    fix_params : NDArray or None
        Array of fixed parameter values.
    lnk_params : NDArray or None
        Array of parameter link specifications.
    pool : Any
        Multiprocessing pool if parallel is True, else None.
    sampler : emcee.EnsembleSampler or emcee.backends.HDFBackend
        Underlying emcee sampler or backend instance.
    from_previous_run : bool
        Whether state was restored from a previous run file.

    Raises
    ------
    ValueError
        If the required sampler settings are missing, or if neither ``p0`` nor
        ``qmin``/``qmax`` are provided.
    """

    def __init__(
        self,
        data: NDArray | None = None,
        nwalkers: int | None = None,
        nsteps: int | None = None,
        ncomp: int | None = None,
        par_per_comp: int | None = None,
        qmin: NDArray | None = None,
        qmax: NDArray | None = None,
        pmodel: str | None = None,
        p0: NDArray | None = None,
        fix_params: NDArray | None = None,
        lnk_params: NDArray | None = None,
        save_chains: bool = False,
        hdf_filename: str = "mcmc_chains.h5",
        parallel: bool = False,  # TODO: now with parallel is slower!
        from_previous_run: bool = False,
        hdf_backend_kwargs: dict | None = None,
        moves: Any = None,
        seed: int | None = None,
    ) -> None:
        self.from_previous_run: bool = from_previous_run
        if not self.from_previous_run:
            if ncomp is None or par_per_comp is None or nwalkers is None or nsteps is None:
                raise ValueError(
                    "Must provide ncomp, par_per_comp, nwalkers and nsteps if from_previous_run is False"
                )
            self.data: NDArray | None = data
            self.pmodel: str | None = pmodel
            self.nwalkers: int = nwalkers
            self.nsteps: int = nsteps
            self.ncomp: int = ncomp
            self.par_per_comp: int = par_per_comp
            self.ndim: int = (
                (self.ncomp * self.par_per_comp) + self.ncomp - 1
                if self.ncomp > 1
                else (self.ncomp * self.par_per_comp) + self.ncomp
            )
            self.qmin: NDArray | None = qmin
            self.qmax: NDArray | None = qmax
            self.fix_params: NDArray | None = fix_params
            self.lnk_params: NDArray | None = lnk_params
            self.chain: NDArray | None = None

            # numpy.random module or a seeded RandomState: same uniform/dirichlet API
            random: Any = np.random if seed is None else np.random.RandomState(seed)
            if p0 is None:
                if self.qmin is None or self.qmax is None:
                    raise ValueError("Must provide qmin and qmax if p0 is not given.")
                self.p0: NDArray = np.array(
                    [random.uniform(self.qmin, self.qmax) for _ in range(self.nwalkers)]
                )
                # Ensure mixture weights sum to <= 1.0 when multiple components are used
                if self.ncomp == 2:
                    self.p0[:, -1] = np.clip(
                        random.uniform(0.2, 0.8, size=self.nwalkers),
                        self.qmin[-1],
                        self.qmax[-1],
                    )
                elif self.ncomp == 3:
                    self.p0[:, -2] = np.clip(
                        random.uniform(0.3, 0.6, size=self.nwalkers),
                        self.qmin[-2],
                        self.qmax[-2],
                    )
                    self.p0[:, -1] = np.clip(
                        random.uniform(0.0, 0.3, size=self.nwalkers),
                        self.qmin[-1],
                        self.qmax[-1],
                    )
                elif self.ncomp > 3:
                    n_weights = self.ncomp - 1
                    dirichlet_w = random.dirichlet(np.ones(self.ncomp), size=self.nwalkers)
                    self.p0[:, -n_weights:] = np.clip(
                        dirichlet_w[:, :n_weights],
                        self.qmin[-n_weights:],
                        self.qmax[-n_weights:],
                    )
            else:
                self.p0 = p0

            self.bpars = None

            self.pool: Any = None
            if parallel:
                self.pool = multiprocessing.Pool()

            backend: HDFBackend | None = None
            if save_chains:
                backend = emcee.backends.HDFBackend(hdf_filename)
                backend.reset(nwalkers=self.nwalkers, ndim=self.ndim)

            # set the sampler
            self.sampler: emcee.EnsembleSampler | HDFBackend = emcee.EnsembleSampler(
                nwalkers=self.nwalkers,
                ndim=self.ndim,
                log_prob_fn=posterior,
                kwargs={
                    "data": self.data,
                    "qmin": self.qmin,
                    "qmax": self.qmax,
                    "component": self.ncomp,
                    "stride": self.par_per_comp,
                    "fix_params": self.fix_params,
                    "lnk_params": self.lnk_params,
                    "pmodel": self.pmodel,
                },
                moves=moves if moves is not None else default_moves(),
                backend=backend,
                pool=self.pool,
            )
            if seed is not None:
                self.sampler.random_state = np.random.RandomState(seed + 1).get_state()
        else:
            if hdf_backend_kwargs is None:
                hdf_backend_kwargs = {}
            self.sampler = self.load_mcmc_run(**hdf_backend_kwargs)

    def run_emcee(self) -> None:
        """Run the MCMC using emcee.

        Raises
        ------
        TypeError
            If the sampler was loaded from a previous run and cannot be run again.
        """
        if isinstance(self.sampler, emcee.EnsembleSampler):
            try:
                self.sampler.run_mcmc(self.p0, self.nsteps, progress=True)
            finally:
                if self.pool is not None:
                    self.pool.close()
                    self.pool.join()
                    self.pool = None
        else:
            raise TypeError("Sampler is not an EnsembleSampler, cannot run MCMC.")

    def run(
        self,
        progress_callback: Callable[[MCMCProgress], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        report_every: int = 100,
    ) -> int:
        """Run the MCMC step by step, reporting the progress and allowing to stop.

        Unlike :meth:`run_emcee`, a stopped run keeps the steps already done: the chain
        returned by :meth:`get_chain` contains them.

        Parameters
        ----------
        progress_callback : callable or None, optional
            Called every ``report_every`` steps (and at the end) with an
            :class:`MCMCProgress`. Default is None.
        should_stop : callable or None, optional
            Checked after every step; when it returns True the run ends. Default is None.
        report_every : int, optional
            Number of steps between two progress reports. Default is 100.

        Returns
        -------
        int
            Number of steps done.

        Raises
        ------
        TypeError
            If the sampler was loaded from a previous run and cannot be run again.
        """
        if not isinstance(self.sampler, emcee.EnsembleSampler):
            raise TypeError("Sampler is not an EnsembleSampler, cannot run MCMC.")
        done, last_report = 0, 0
        try:
            for done, _ in enumerate(self.sampler.sample(self.p0, iterations=self.nsteps), 1):
                stop = should_stop is not None and should_stop()
                if done - last_report >= report_every or done == self.nsteps or stop:
                    if progress_callback is not None:
                        progress_callback(self._progress(last_report, done))
                    last_report = done
                if stop:
                    break
        finally:
            if self.pool is not None:
                self.pool.close()
                self.pool.join()
                self.pool = None
        return done

    def _progress(self, start: int, done: int) -> MCMCProgress:
        """Progress report with the walker medians of the steps ``start:done``."""
        chain = self.sampler.get_chain(discard=start)  # only the steps since the last report
        return MCMCProgress(
            step=done,
            nsteps=self.nsteps,
            acceptance=float(np.mean(self.sampler.acceptance_fraction)),
            walker_median=np.median(chain, axis=1),
        )

    def get_autocorr_time(self, **kwargs) -> NDArray:
        """Get the autocorrelation time of the chains.

        Parameters
        ----------
        **kwargs
            Keyword arguments forwarded to emcee's ``get_autocorr_time`` method.

        Returns
        -------
        NDArray
            Autocorrelation time of each dimension.
        """
        return self.sampler.get_autocorr_time(**kwargs)

    def get_chain(self, **kwargs) -> NDArray:
        """Get the chain of samples.

        Parameters
        ----------
        **kwargs
            Keyword arguments of emcee's ``get_chain`` method (``thin``, ``flat``, ``discard``).

        Returns
        -------
        NDArray
            Chain of samples.
        """
        return self.sampler.get_chain(**kwargs)

    @staticmethod
    def get_model_parameters(
        sampler: emcee.EnsembleSampler | emcee.backends.HDFBackend,
        which: str,
        percentile: list[float] = [16.0, 50.0, 84.0],
        **kwargs,
    ) -> NDArray:
        """Obtain the model parameters from the chain.

        Parameters
        ----------
        sampler : emcee.EnsembleSampler or emcee.backends.HDFBackend
            Emcee sampler object containing the MCMC run.
        which : str
            How to retrieve the model parameters:

            - ``"maxln"``: the parameters that maximize the log-probability.
            - any other value: the parameters at the requested ``percentile`` values.
        percentile : list of float, optional
            Percentiles to use, default are [16., 50., 84.].
        **kwargs
            Keyword arguments of emcee's ``get_chain`` and ``get_log_prob`` methods
            (``thin``, ``flat``, ``discard``).

        Returns
        -------
        NDArray
            Parameters set from the chain.
        """
        if which == "maxln":
            maxln = sampler.get_log_prob(**kwargs).argmax()
            return sampler.get_chain(**kwargs)[maxln]
        else:
            return np.percentile(sampler.get_chain(**kwargs), percentile, axis=0)

    @staticmethod
    def load_mcmc_run(**kwargs) -> HDFBackend:
        """Load a previous MCMC run saved in an HDF5 file.

        Parameters
        ----------
        **kwargs
            Keyword arguments of emcee's ``HDFBackend`` constructor (e.g. ``filename``).

        Returns
        -------
        emcee.backends.HDFBackend
            HDFBackend object containing the MCMC run.
        """
        return emcee.backends.HDFBackend(**kwargs)
