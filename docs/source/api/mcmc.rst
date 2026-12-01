Kinematic MCMC Modeling (``mgcs_pytools.mcmc``)
================================================

.. automodule:: mgcs_pytools.mcmc

Mixture Configuration
---------------------
See also the :ref:`parameter reference <mcmc-components>`.

.. autoclass:: mgcs_pytools.mcmc.MixtureConfig
   :members: ncomp, ndim, parameter_names, qmin, qmax, fix_params, lnk_params, sampler_kwargs, validate, effective_chain, summary, membership, to_dict, from_dict

.. autoclass:: mgcs_pytools.mcmc.ComponentPrior
   :members: ranges

.. autoclass:: mgcs_pytools.mcmc.VPDColumns
   :members: as_list

.. autofunction:: mgcs_pytools.mcmc.suggest_components
.. autofunction:: mgcs_pytools.mcmc.save_chain
.. autofunction:: mgcs_pytools.mcmc.load_chain

MCMC Ensemble Sampler
---------------------
.. autoclass:: mgcs_pytools.mcmc.MCMCEnsembleSampler
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: mgcs_pytools.mcmc.MCMCProgress

Bivariate Normal Distribution & Likelihood
------------------------------------------
.. autofunction:: mgcs_pytools.mcmc.bivariate_normal_pdf

Posterior Function
------------------
.. autofunction:: mgcs_pytools.mcmc.posterior

MCMC Component Membership Extraction
------------------------------------
.. autofunction:: mgcs_pytools.mcmc.get_component_membership_from_mcmc_chain
