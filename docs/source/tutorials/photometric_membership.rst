.. _tutorial-photometric:

Photometric membership of NGC 6749
==================================

NGC 6749 is a reddened bulge globular cluster observed by the Missing Globular Cluster
Survey with ACS/WFC (F606W, F814W) and, about 7 arcmin away, with WFC3/UVIS in parallel.
This tutorial computes the photometric membership of its 50 097 stars as in paper II
(`A&A 707, A258, 2026 <https://doi.org/10.1051/0004-6361/202558333>`_), with the settings
of the :ref:`GUI <gui-guide>`. The algorithm is described in :ref:`method`.

Catalogs
--------

The HST catalog ``NGC6749.CAT.v1`` contains both fields: the target stars have F606W
magnitudes in ``m6061c`` (ACS), the parallel-field stars in ``m6062c`` (WFC3), with the
F814W magnitudes in ``m8141c`` and ``m8142c``. Two row selections, with the quality flag
``oktot``, separate them:

.. code-block:: python

   from mgcs_pytools.io import read_catalog, select_rows

   catalog = read_catalog("NGC6749.CAT.v1")  # "name(N)" column suffixes are removed
   target = select_rows(catalog, "m6061c > 0 and oktot == 1")  # 50 097 stars
   parallel = select_rows(catalog, "m6062c > 0 and oktot == 1")  # 6 090 stars

Configuration
-------------

.. code-block:: python

   from mgcs_pytools.statistical_membership import (
       ColumnMapping, PhotometricConfig, ReddeningParams,
   )

   config = PhotometricConfig.recommended(
       columns=ColumnMapping(
           ra="ra", dec="dec",
           target_band1="m6061c", target_band2="m8141c",
           target_err1="sm6061", target_err2="sm8141",
           field_band1="m6062c", field_band2="m8142c",
       ),
       reddening=ReddeningParams(
           to_mag=22.0, to_color=1.75,
           roi=[(1.0, 0.40), (2.1, 0.40), (0.3, -0.05), (-0.2, -0.05)],
       ),
       parallel_fov=0.00205,           # WFC3/UVIS field, 163 x 163 arcsec, in deg^2
       minstars=1570,                  # 7 concentric regions, as in the paper
       center=(286.314, 1.8999722),    # cluster center from the literature
       seed=0,
   )

The choices, all described in the :ref:`parameter reference <gui-parameter-reference>`:

* **Extinction ratios**: the defaults are the ACS/WFC F606W and F814W values of
  Casagrande & VandenBerg (2014), 0.928 and 0.608. The paper used 0.903 and 0.597; what
  matters most is their ratio, which sets the direction of the reddening vector.
* **Parallel field area and regions**: the area rescales the field counts to each region;
  with 1570 expected field stars per region the target is divided into the 7 concentric
  regions of the paper.
* **Turn-off and region of interest**: the reference stars are the likely members of the
  upper main sequence, selected in the rotated CMD below. The region spans 0.45 mag in
  ordinate, four bins of the fiducial line with the default ``ord_step`` of 0.1 mag.
* **Recommended values**: membership averaged over 10 Voronoi grids with the analytical
  method, 3 stars per cell, reference membership threshold 0.6.

.. figure:: /_static/images/ngc6749/rotated_cmd.png
   :width: 60%
   :alt: Rotated CMD with region of interest, reference stars and fiducial line.

   Rotated CMD of NGC 6749 (uncorrected magnitudes): the region of interest, its stars
   and their fiducial line.

``config.validate()`` lists any problem (for example a missing turn-off, or a region of
interest with fewer than three fiducial bins) before running.

Run
---

.. code-block:: python

   from mgcs_pytools.statistical_membership import compute_statistical_membership

   def show(report):
       if report.stage == "iteration":
           print(report.message, "(converged)" if report.converged else "")

   result = compute_statistical_membership(
       target, parallel, **config.pipeline_kwargs(), progress_callback=show,
   )

The run takes about 2 minutes. The differential reddening converges after two iterations
and a third one completes the decontamination. ``result`` is the target catalog with the
columns ``membership``, ``delta_ebv`` and the corrected magnitudes ``m6061c_drcorr`` and
``m8141c_drcorr``.

Results
-------

.. figure:: /_static/images/ngc6749/membership_overview.png
   :width: 100%
   :alt: Target and field CMDs, membership-colored CMD and membership distribution.

   Corrected target CMD, parallel-field CMD, target colored by membership and membership
   distribution (16th, 50th and 84th percentiles: 0.69, 0.93 and 0.99).

.. figure:: /_static/images/ngc6749/decontamination.png
   :width: 100%
   :alt: Target, members, rejected stars and parallel field at membership 0.6.

   Decontamination at membership 0.6: 43 665 members, the rejected stars and, for
   comparison, the parallel field.

.. figure:: /_static/images/ngc6749/reddening_map.png
   :width: 70%
   :alt: Differential reddening map of NGC 6749.

   Differential reddening ΔE(B−V) across the field, between −0.09 and +0.11 mag (5th and
   95th percentiles); East is to the left.

The plots are produced by :mod:`mgcs_pytools.plotting`:

.. code-block:: python

   from mgcs_pytools import plotting

   plotting.plot_membership_overview(
       result["m6061c_drcorr"], result["m8141c_drcorr"],
       parallel["m6062c"], parallel["m8142c"], result["membership"],
       blabel="F606W", vlabel="F814W",
   )
   plotting.plot_reddening_map(
       result["ra"], result["dec"], 286.314, 1.8999722, delta_E_B_V=result["delta_ebv"],
   )

Check with the proper motions
-----------------------------

About 2 200 stars have HST+Gaia proper motions and a proper-motion membership
(:ref:`next tutorial <tutorial-vpd>`), which is independent of the photometry. The
photometric membership separates them well: 81% of the proper-motion members
(:math:`p_{kin} > 0.8`) have a photometric membership above 0.6, against 21% of the
non-members (:math:`p_{kin} < 0.2`). The AUC, the probability that a random member has a
higher photometric membership than a random non-member, is 0.84 (0.77 for the catalog
published in the paper; see :ref:`method`).

.. figure:: /_static/images/ngc6749/phot_vs_pm.png
   :width: 60%
   :alt: Photometric membership of proper-motion members and non-members.

   Photometric membership of the proper-motion members and non-members.

The remaining non-members with a high photometric membership are field stars that fall on
the cluster sequences in the CMD: a purely photometric method cannot reject them, which is
why the survey combines the two memberships.
