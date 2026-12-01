.. _tutorial-vpd:

Proper-motion membership of NGC 6749
====================================

This tutorial fits the vector point diagram (VPD) of NGC 6749 with a mixture of bivariate
Gaussians, as in paper II of the Missing Globular Cluster Survey
(`A&A 707, A258, 2026 <https://doi.org/10.1051/0004-6361/202558333>`_). The mixture can
have any number of components (see :ref:`method` and `More components`_ below); NGC 6749
needs two, the cluster and the field.

.. tip::

   The same analysis runs in the **Proper-motion membership** tab of the
   :ref:`GUI <gui-vpd-data>`, which also suggests the priors from the data.

Data
----

The catalog ``NGC6749_GAIAHUB_REWIND_CORR.csv`` contains the stars of the HST catalog with
a Gaia counterpart and the proper motions measured with GaiaHub, combining Gaia and HST
positions and corrected for the systematics (``hst_gaia_pm{ra,dec}_wmean_corr`` and their
errors, in mas/yr). Stars with a total error below 0.663 mas/yr and a good HST quality flag
are used:

.. code-block:: python

   import numpy as np
   from mgcs_pytools.io import read_catalog

   gaiahub = read_catalog("NGC6749_GAIAHUB_REWIND_CORR.csv")
   columns = [
       "hst_gaia_pmra_wmean_corr", "hst_gaia_pmdec_wmean_corr",
       "hst_gaia_pmra_wmean_corr_error", "hst_gaia_pmdec_wmean_corr_error",
   ]
   error = np.hypot(gaiahub[columns[2]], gaiahub[columns[3]])
   sample = gaiahub[(error < 0.663) & (gaiahub["oktot"] == 1)]
   data = sample[columns].to_numpy()  # 2 207 stars: pm_ra, pm_dec, error_ra, error_dec

Model and priors
----------------

The parameters are ordered component by component, ``(mu_a, mu_d, sigma_a, sigma_d, rho)``
of the first component, then of the second, and so on, followed by the fractions of the
first :math:`K - 1` components (the last one is one minus their sum). Each component has a
mean (:math:`\mu_{\alpha*}`, :math:`\mu_\delta`), two intrinsic dispersions and a
correlation coefficient; with two components the last parameter is the cluster fraction. The
errors of every star are added to the dispersions in the likelihood. The priors are uniform
within:

=========  ====================  ====================  =========================
Component  μ_α*, μ_δ [mas/yr]    σ_α, σ_δ [mas/yr]     ρ
=========  ====================  ====================  =========================
Cluster    [−4, −2], [−7, −5]    [0, 2], [0, 2]        [−1, 1]
Field      [−4, −1], [−7, −3]    [1, 3], [1, 3]        [−1, 1]
=========  ====================  ====================  =========================

and the cluster fraction is in [0, 1].

.. code-block:: python

   from mgcs_pytools.mcmc import MCMCEnsembleSampler

   qmin = np.array([-4.0, -7.0, 0.0, 0.0, -1.0, -4.0, -7.0, 1.0, 1.0, -1.0, 0.0])
   qmax = np.array([-2.0, -5.0, 2.0, 2.0, 1.0, -1.0, -3.0, 3.0, 3.0, 1.0, 1.0])

   sampler = MCMCEnsembleSampler(
       data=data, nwalkers=50, nsteps=10_000, ncomp=2, par_per_comp=5,
       qmin=qmin, qmax=qmax, pmodel="bivariate_normal",
   )
   sampler.run_emcee()  # about 70 s
   chain = sampler.get_chain()                                 # (steps, walkers, parameters)
   flat = sampler.get_chain(flat=True, discard=500, thin=20)   # posterior samples

With ``save_chains=True`` the chain is also written to an HDF5 file, which
``MCMCEnsembleSampler(from_previous_run=True, hdf_backend_kwargs=...)`` reads back.

Convergence
-----------

.. figure:: /_static/images/ngc6749/traces.png
   :width: 100%
   :alt: Trace plots of the 11 parameters.

   Walkers of the 11 parameters; the first 500 steps (red) are discarded.

.. figure:: /_static/images/ngc6749/corner_cluster.png
   :width: 70%
   :alt: Corner plot of the cluster parameters.

   Posterior of the cluster mean motion, dispersions and fraction.

.. code-block:: python

   from mgcs_pytools import plotting

   plotting.traceplots(chain, burnin=500)
   plotting.plot_corner(flat[:, [0, 1, 2, 3, 10]])

Results
-------

Medians and 16th–84th percentile uncertainties of the posterior:

==========================  ======================  ======================
Parameter                   Cluster                 Field
==========================  ======================  ======================
μ_α* [mas/yr]               −2.816 ± 0.008          −1.87 ± 0.06
μ_δ [mas/yr]                −5.991 ± 0.008          −4.41 ± 0.08
σ_α [mas/yr]                0.192 ± 0.010           1.88 ± 0.05
σ_δ [mas/yr]                0.177 ± 0.010           2.29 ± 0.05
ρ                           0.35 ± 0.07             0.39 ± 0.03
fraction                    0.668 ± 0.010           0.332
==========================  ======================  ======================

The mean motion of the cluster agrees with the value published in paper II,
(−2.82, −5.99) ± 0.008 mas/yr.

Membership
----------

The membership of a star to a component is the posterior probability of that component,
averaged over the chain; every star gets one probability per component, summing to one:

.. code-block:: python

   from mgcs_pytools.mcmc import get_component_membership_from_mcmc_chain

   membership = get_component_membership_from_mcmc_chain(flat, data, ncomp=2, par_per_comp=5)
   p_cluster, p_field = membership  # one row per component
   plotting.plot_vpd_and_mdist_component(
       data[:, 0], data[:, 1], flat, membership=p_cluster, ncomp=2,
       component_labels=["cluster", "field"],
   )

.. figure:: /_static/images/ngc6749/vpd.png
   :width: 80%
   :alt: Vector point diagram colored by membership with the marginal distributions.

   VPD colored by cluster membership, with the marginal distributions of the data and of
   the two components (5th–95th percentile bands).

1 438 stars have a cluster membership above 0.8 (1 416 in the paper, from a slightly
different selection of 2 184 stars) and 637 below 0.2. The
:ref:`photometric tutorial <tutorial-photometric>` uses them to check the photometric
membership.

More components
---------------

When the VPD shows more than two clumps, for example a field population with a distinct
motion or a second cluster, add one component per clump: five more parameters and one more
fraction each, so with :math:`K` components ``qmin`` and ``qmax`` have :math:`6K - 1`
entries and :func:`~mgcs_pytools.mcmc.get_component_membership_from_mcmc_chain` returns
:math:`K` probabilities per star. The order of the components is arbitrary for the
likelihood: give each one priors on its mean that cover only its own clump, so that the
components do not swap during the sampling.
