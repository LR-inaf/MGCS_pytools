Quickstart
==========

The two memberships in a few lines. The :ref:`tutorials <tutorials>` explain every step
on NGC 6749; the :ref:`GUI <gui-guide>` does the photometric part without code.

Photometric membership
----------------------

.. code-block:: python

   from mgcs_pytools.io import read_catalog, select_rows, write_catalog
   from mgcs_pytools.statistical_membership import (
       ColumnMapping,
       PhotometricConfig,
       ReddeningParams,
       compute_statistical_membership,
   )

   # HST catalog with both fields: different magnitude columns select them
   catalog = read_catalog("NGC6749.CAT.v1")
   target = select_rows(catalog, "m6061c > 0 and oktot == 1")
   parallel = select_rows(catalog, "m6062c > 0 and oktot == 1")

   config = PhotometricConfig.recommended(  # the GUI defaults
       columns=ColumnMapping(
           ra="ra", dec="dec",
           target_band1="m6061c", target_band2="m8141c",
           target_err1="sm6061", target_err2="sm8141",
           field_band1="m6062c", field_band2="m8142c",
       ),
       reddening=ReddeningParams(  # ACS/WFC F606W and F814W extinction ratios by default
           to_mag=22.0, to_color=1.75,
           roi=[(1.0, 0.40), (2.1, 0.40), (0.3, -0.05), (-0.2, -0.05)],
       ),
       parallel_fov=0.00205,  # deg^2
       minstars=1570,
   )
   for issue in config.validate():
       print(issue.severity, issue.message)

   result = compute_statistical_membership(target, parallel, **config.pipeline_kwargs())
   write_catalog(result, "ngc6749_membership.fits")

``result`` is the target catalog with the columns ``membership``, ``delta_ebv`` and the
reddening-corrected magnitudes ``m6061c_drcorr`` and ``m8141c_drcorr``. The turn-off and
the region of interest are easiest to choose in the GUI, which can also export this
script. Every parameter is described in the :ref:`parameter reference
<gui-parameter-reference>`.

Proper-motion membership
------------------------

A mixture of Gaussians in the vector point diagram; two components (cluster and field)
here, but any number can be used. The GUI does the same in its **Proper-motion
membership** tab.

.. code-block:: python

   import numpy as np
   from mgcs_pytools.mcmc import MCMCEnsembleSampler, get_component_membership_from_mcmc_chain
   from mgcs_pytools.plotting import plot_vpd_and_mdist_component

   # columns: pm_ra, pm_dec, error_ra, error_dec [mas/yr]
   data = stars[["pmra", "pmdec", "pmra_error", "pmdec_error"]].to_numpy()

   # uniform priors: cluster (mu_a, mu_d, sigma_a, sigma_d, rho), field (same), cluster fraction
   qmin = np.array([-4.0, -7.0, 0.0, 0.0, -1.0, -4.0, -7.0, 1.0, 1.0, -1.0, 0.0])
   qmax = np.array([-2.0, -5.0, 2.0, 2.0, 1.0, -1.0, -3.0, 3.0, 3.0, 1.0, 1.0])

   sampler = MCMCEnsembleSampler(
       data=data, nwalkers=50, nsteps=10_000, ncomp=2, par_per_comp=5,
       qmin=qmin, qmax=qmax, pmodel="bivariate_normal",
   )
   sampler.run_emcee()
   chain = sampler.get_chain(flat=True, discard=500, thin=20)
   membership = get_component_membership_from_mcmc_chain(chain, data, ncomp=2, par_per_comp=5)
   # one row per component: membership[0] is the cluster, membership[1] the field
   plot_vpd_and_mdist_component(data[:, 0], data[:, 1], chain, membership[0], ncomp=2)

Offline documentation
---------------------

.. code-block:: bash

   mgcs-docs            # open this documentation in the browser
   mgcs-docs --build    # rebuild it in a development checkout
