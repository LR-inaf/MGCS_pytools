.. _method:

Method
======

This page summarizes the two membership methods of ``mgcs_pytools``. They are
described in detail, and applied to NGC 6749, in paper II of the Missing Globular Cluster
Survey (`A&A 707, A258, 2026 <https://doi.org/10.1051/0004-6361/202558333>`_). The
:ref:`tutorials <tutorials>` repeat that analysis step by step.

Photometric membership
----------------------

The photometric membership is the probability that a star of the cluster field (the
*target*) belongs to the cluster rather than to the field population, estimated by
statistically subtracting the stars of a nearby *parallel field* from the color-magnitude
diagram (CMD). Differential reddening broadens the CMD sequences and changes from place to
place, so the subtraction is iterated with a differential reddening correction:

.. code-block:: text

   spatial regions  ->  repeat:  reddening correction  ->  CMD decontamination of each region
                                 (until the correction is below the photometric errors)

Spatial regions
~~~~~~~~~~~~~~~

The field contamination depends on the position (the cluster is concentrated, the field is
uniform), so the target is divided into concentric regions around the cluster center, each
expected to contain ``minstars`` parallel-field stars. The expected number comes from the
field density, the number of parallel-field stars divided by the parallel-field area. All
areas and distances are computed on a tangent plane in arcseconds (gnomonic projection
for RA/Dec, which includes the cos δ factor; a pixel scale for detector coordinates).

.. _method-field-selection:

Field stars from the target catalog
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Without a parallel field, the field stars can be taken from the outskirts of the target
catalog: a ring around the cluster, or a polygon. The configuration is a
:class:`~mgcs_pytools.statistical_membership.FieldSelection`, and
:func:`~mgcs_pytools.statistical_membership.split_catalog` separates the two samples:

.. code-block:: python

   config.field_selection = FieldSelection("radius", target_radius=60, field_inner=90)
   split = split_catalog(catalog, config)
   result = compute_statistical_membership(
       split.target, split.field, **split.config.pipeline_kwargs()
   )

The field area is the area of the region inside the catalog footprint, that is, the convex
hull of the stars without its gaps. A gap is an empty disc where the field density predicts
at least 20 stars, so gaps narrower than that (e.g. between two detectors) still count as
covered area. The result contains only the target stars.

A parallel field remains the better choice when it exists, because the outskirts of the
target have two limits:

- **Cluster stars in the field.** Inside the tidal radius some of the "field" stars are
  members. They are subtracted from the target, so the membership is underestimated. Set
  the tidal radius of the cluster to be warned.
- **Completeness.** Crowding hides faint stars in the center but not in the outskirts, so
  too many faint field stars are subtracted from the center. A magnitude cut at the
  completeness limit of the center reduces the effect.

CMD decontamination
~~~~~~~~~~~~~~~~~~~

In each region, the CMD of the target is divided into Voronoi cells. With the default
``"dilation"`` grid every star starts in its own cell, and neighboring cells are merged
until the median number of stars per cell reaches ``min_star_per_cell``. A cell absorbs
only neighbors at most ``max_merge_area_ratio`` times larger (10 by default), so that the
small cells of dense sequences are not merged with the large, almost empty cells at their
edges.

The parallel-field stars are counted in the same cells and rescaled to the area of the
region. In a cell with :math:`n_t` target stars and :math:`n_f` expected field stars, the
``"analytical"`` membership of the stars is

.. math::

   p = \max\left(0,\; 1 - \frac{n_f}{n_t}\right),

while the ``"montecarlo"`` method removes :math:`n_f` random stars from the cell many times
and counts how often each star survives (same expected value, with random noise).

A single Voronoi grid makes the result sensitive to small changes of the data: moving one
star between regions can change the class of a few percent of the stars. With
``grid_realizations`` above 1, the membership is averaged over grids built after perturbing
the magnitudes with their errors. The GUI and
:meth:`~mgcs_pytools.statistical_membership.PhotometricConfig.recommended` use 10 grids with
the analytical method.

Differential reddening
~~~~~~~~~~~~~~~~~~~~~~

.. figure:: /_static/images/ngc6749/rotated_cmd.png
   :width: 60%
   :alt: Rotated CMD of NGC 6749 with the region of interest and the fiducial line.

   Rotated CMD of NGC 6749: reference stars (orange) in the region of interest (blue) and
   their fiducial line (red).

Following Milone et al. (2012), the CMD is moved to the main-sequence turn-off and rotated
so that the reddening vector, whose direction is set by the extinction ratios of the two
bands, is horizontal. In this frame reddening only changes the abscissa.

1. The **reference stars** are the likely members (membership above ``member_threshold``)
   inside a region of interest drawn on the upper main sequence.
2. Their **fiducial line** is the running median of the abscissa in bins of the ordinate
   (``ord_step``), interpolated with a cubic spline. With fewer than three bins the line
   becomes almost straight and the correction degrades; the configuration warns about it.
3. Each star is corrected with the median offset, from the fiducial line, of its ``nref``
   nearest reference stars on the sky (the star itself excluded).
4. From the second iteration, only **significant** corrections are applied, so that
   photometric noise is not "corrected": with ``threshold_mode="per_star"`` (default) a
   correction must exceed ``threshold_sigma`` (2) times its own uncertainty, the standard
   error of the median of the neighbors; ``"global"`` uses the scatter of all the
   corrections, as in the original algorithm.

Foreground extinction
~~~~~~~~~~~~~~~~~~~~~

The correction above is relative: it brings every star to the mean reddening of the
reference stars, whose value the pipeline does not need. To obtain dereddened magnitudes, take
the total E(B-V) toward the cluster from a dust map:

.. code-block:: python

   dust = query_irsa(286.314, 1.89997)  # or read_extinction_map("map.fits", ra, dec)
   config.reddening.ebv_foreground = dust.ebv
   result = add_dereddened_magnitudes(result, config)  # columns <band>_0

:func:`~mgcs_pytools.statistical_membership.query_irsa` returns the values of Schlafly &
Finkbeiner (2011), and :func:`~mgcs_pytools.statistical_membership.query_ned` those of the NED
extinction calculator, from the same map. The foreground value is assigned to the stars with
``delta_ebv = 0``.

The dereddened magnitudes depend on the extinction ratios too. To reproduce the extinctions of
NED, take both ratios from ``NED_EXTINCTION_PRESETS``:

.. code-block:: python

   for name, band in (("rband1", "F606W"), ("rband2", "F814W")):
       preset = find_preset("ACS/WFC", band, NED_EXTINCTION_PRESETS)
       setattr(config.reddening, name, preset.ratio)

The default ratios differ from them by up to 6%, mostly in F814W. For NGC 6749, with
E(B-V) = 1.52, the dereddened F606W - F814W color changes by 0.16 mag, while the membership
changes less than between two random seeds (runs with 3 grids). Keep in mind that:

- all-sky maps have a resolution of about 6 arcmin, larger than an HST field, so they cannot
  replace the differential correction;
- they give the dust along the whole line of sight, and within about 5 degrees of the Galactic
  plane they are not reliable;
- the extinction ratios are constant, while at high reddening those of wide filters change
  with the reddening itself.

Convergence
~~~~~~~~~~~

After each iteration, the typical residual correction (the median of the estimated
:math:`|\Delta E(B-V)|`, converted into a color shift) is compared with the median color
error :math:`\sqrt{\sigma_1^2 + \sigma_2^2}`. When it is smaller, one more iteration is run
and the procedure stops (at most ``max_iter`` iterations). On NGC 6749 this takes three
iterations.

Validation on NGC 6749
~~~~~~~~~~~~~~~~~~~~~~

The proper motions give an independent check: a good photometric membership is high for
the proper-motion members and low for the proper-motion non-members. The *AUC* measures it
without choosing a threshold: it is the probability that a random proper-motion member
(:math:`p_{kin} > 0.8`) has a higher photometric membership than a random non-member
(:math:`p_{kin} < 0.2`); 0.5 means no separation, 1 a perfect one. These are the values
obtained during the development of the current version on the catalog of paper II (script
``validation/ngc6749.py``):

==========================================================  =====
Version                                                      AUC
==========================================================  =====
Published catalog of paper II                                0.771
Current algorithm, center of the catalog, 1 grid             0.807
\+ cluster center from the literature                        0.824
\+ 10 grid realizations, analytical method (GUI default)     0.838
==========================================================  =====

The improvements correct the area of the field density (previously the circle enclosing
the field, about π/2 times too large for a square detector), the choice of the reference
neighbors, the convergence criterion and the correction threshold; the
:ref:`tutorial <tutorial-photometric>` shows the result with the settings of the GUI.

Proper-motion membership
------------------------

In the vector point diagram (VPD) of the proper motions, every population with a common
motion forms a clump: the cluster a compact one, the field a broad one, and possibly other
groups (for example a second cluster, or a field population with a distinct motion). The
VPD is modeled as a mixture of :math:`K` bivariate Gaussians,

.. math::

   \mathcal{L}_i = \sum_{k=1}^{K} w_k\, \mathcal{N}\left(\boldsymbol\mu_i \mid
   \boldsymbol\mu_k, \Sigma_k + E_i\right), \qquad \sum_{k=1}^{K} w_k = 1,

where each component has a mean, two intrinsic dispersions and a correlation coefficient
(:math:`5K` parameters), :math:`w_k` are the fractions of the components (the last one is
:math:`1 - \sum_{k<K} w_k`, so :math:`6K - 1` free parameters in total) and :math:`E_i`
is the error covariance of star :math:`i`, so that the intrinsic dispersions are not
inflated by the measurement errors. The parameters are sampled with the ensemble sampler of
``emcee`` (differential-evolution moves) through
:class:`~mgcs_pytools.mcmc.MCMCEnsembleSampler`, with uniform priors between ``qmin`` and
``qmax``; single parameters can be fixed or linked to each other.

The membership of star :math:`i` to component :math:`k` is the posterior probability

.. math::

   p_{ik} = \frac{w_k\, \mathcal{N}_k(\boldsymbol\mu_i)}{\sum_j w_j\, \mathcal{N}_j(\boldsymbol\mu_i)},

averaged over the chain: every star gets one probability per component, summing to one
(:func:`~mgcs_pytools.mcmc.get_component_membership_from_mcmc_chain`). The NGC 6749
:ref:`tutorial <tutorial-vpd>` uses two components, cluster and field.
