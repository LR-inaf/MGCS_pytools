.. _gui-vpd-model:

Proper motions 2. Model
=======================

.. figure:: /_static/images/gui/vpd_model.png
   :width: 100%
   :alt: Model step: table of the components and VPD with the prior ranges of the means.

   Two components suggested from the NGC 6749 diagram, with their prior ranges.

Components
----------

Each row of the table is a bivariate Gaussian component with uniform priors (see
:ref:`mcmc-components`): ranges of the means, of the intrinsic dispersions, of the
correlation and of the fraction of stars (the last component takes the rest). Check
**ρ = 0** to fix the correlation, **Isotropic** to use one dispersion for both axes.

When the catalog is loaded the page suggests two components: a compact *cluster* centered on
the densest point of the diagram and a broad *field*. **Suggest from the data** repeats the
suggestion with the chosen number of components; **Add component** and
**Remove selected** change them by hand. The plot shows the prior range of each mean as a
rectangle of the color of the component: each rectangle should enclose only its own clump,
so that the components do not swap during the sampling.

Sampler
-------

Number of walkers (at least twice the parameters), steps, burn-in, thinning, moves of the
walkers and seed (see :ref:`mcmc-sampler`). The default moves mix differential evolution
with snooker moves, which can jump between separated modes and suit mixtures; the
affine-invariant *stretch* move of emcee is efficient for simpler, unimodal posteriors. Burn-in and thinning can also be changed after the run, in the
results.
