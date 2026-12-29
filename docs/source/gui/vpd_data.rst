.. _gui-vpd-data:

Proper motions 1. Data
======================

.. figure:: /_static/images/gui/vpd_data.png
   :width: 100%
   :alt: Data step of the proper-motion workflow with the NGC 6749 GaiaHub catalog.

   NGC 6749: GaiaHub proper motions with the error cut of paper II.

The **Proper motions** tab analyzes the vector point diagram (VPD) with a mixture of
Gaussians: the parameters of every component (mean motion, dispersions, correlation,
fraction) and the membership of every star to each. Load a catalog with the two coordinates of the diagram and their errors (usually
the proper motions in RA and Dec, in mas/yr), in any of the formats of the photometric
workflow.

**Row selection**
   A ``pandas`` query for the quality cuts, which can use arithmetic. For NGC 6749:
   ``(hst_gaia_pmra_wmean_corr_error**2 + hst_gaia_pmdec_wmean_corr_error**2)**0.5 < 0.663
   and oktot == 1``.

**Columns of the diagram**
   x, y and their errors (see :ref:`mcmc-columns`). Common names such as ``pmra``,
   ``pmdec``, ``pmra_error`` are recognized; Gaia correlation columns (``ra_pmra_corr``)
   are ignored. The columns can be searched by typing, as in the photometric workflow.

Stars with a missing value in the four columns are skipped (a warning tells how many). The
preview shows the diagram of the stars that will be fitted.
