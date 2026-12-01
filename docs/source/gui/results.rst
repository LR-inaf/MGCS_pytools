.. _gui-results:

5. Results
==========

.. figure:: /_static/images/gui/results_overview.png
   :width: 100%
   :alt: Results step, overview tab.

   Overview of the NGC 6749 membership.

Membership threshold
--------------------

The slider sets the membership above which a star is counted as a member in the plots and
in the filtered export; the number of members is shown next to it. It does not change the
computed membership, which is a probability between 0 (field) and 1 (member).

Plots
-----

Overview
   Target and field CMDs, the target colored by membership and the membership
   distribution.
Decontamination
   Target, members, rejected stars and parallel field at the chosen threshold.
Spatial distribution
   Positions of the rejected stars and of the members.
Differential reddening
   Map of the differential reddening ΔE(B−V) on the sky, next to the CMD before and after
   the correction: the sequences should become narrower.

The CMDs show the reddening-corrected magnitudes. The colormaps of the membership and of
the reddening map are chosen above the plots; the **Aspect** menu of each plot is
described in the :ref:`user guide <gui-guide>`.

.. figure:: /_static/images/gui/results_reddening.png
   :width: 100%
   :alt: Differential reddening tab: map and CMD before and after the correction.

   NGC 6749: differential reddening map, observed CMD and corrected CMD.

.. figure:: /_static/images/gui/results_decontamination.png
   :width: 100%
   :alt: Results step, decontamination tab.

   Decontamination of NGC 6749 at the 0.6 membership threshold.

Exports
-------

Export catalog
   The target catalog with the columns ``membership``, ``delta_ebv`` and the corrected
   magnitudes ``<band>_drcorr``, as CSV, TSV, FITS or HDF5 (from the file extension).
   Check **Only stars above the threshold** to write the members only.
Export figures
   Every plot of the page in a folder, as PNG, PDF or SVG, on a white background and with
   the aspect of each tab.
Export Python script
   A script that repeats the analysis without the GUI: same catalogs, selections and
   parameters, written with :mod:`mgcs_pytools.io` and
   :func:`~mgcs_pytools.statistical_membership.compute_statistical_membership`. Useful
   to run large analyses on a server or to document the analysis of a paper.
