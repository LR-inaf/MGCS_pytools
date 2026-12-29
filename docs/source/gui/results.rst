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
Regions and grids
   How the decontamination worked, from the last iteration (see below).

The CMDs show the magnitudes corrected for the differential reddening. When the foreground
E(B−V) is set in step 2, **Dereddened CMDs** also removes the foreground extinction from
those of the Overview and Decontamination tabs. The colormaps of the membership and of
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

Regions and grids
-----------------

.. figure:: /_static/images/gui/results_regions.png
   :width: 100%
   :alt: Regions and grids tab: spatial regions, Voronoi grid of region 1, reference stars with those of region 1 in orange.

   NGC 6749: the seven regions, the Voronoi grid of the central one and the reference
   stars of the last iteration, those of the central region in orange.

This tab shows the internals of the last iteration, to check or explain the result:

Spatial regions
   The concentric regions on the sky, each expected to contain the same number of
   parallel-field stars (:ref:`param-minstars`). Choose one in **Region**, in the table or
   by clicking it on the map.
Voronoi grid
   The CMD of the selected region (corrected magnitudes) with its Voronoi cells, colored
   by the expected number of field stars divided by the target stars of the cell: dark
   cells are almost free of field stars, at 1 and above all their stars are removed.
   **Field stars** overlays the field. When several grids are averaged
   (:ref:`param-grid`), one of them is shown, built on the magnitudes perturbed with their
   errors.
Reference stars
   The rotated CMD of the last reddening correction, with the region of interest and the
   fiducial line. The reference stars (likely members in the region of interest) are
   shared by the whole field: every star is corrected with its nearest ones on the sky,
   so the stars of a region rely mostly on the references inside it, shown in orange; the
   others are faded.

The table lists, for every region, its area, the target stars, the expected field stars,
the Voronoi cells and the mean membership: regions with few stars or many cells per star
stand out.

Exports
-------

Export catalog
   The target catalog with the columns ``membership``, ``delta_ebv`` and the corrected
   magnitudes ``<band>_drcorr``, as CSV, TSV, FITS or HDF5 (from the file extension). When
   the foreground E(B−V) is set, the columns ``<band>_0`` hold the dereddened magnitudes.
   Check **Only stars above the threshold** to write the members only.
Export figures
   Every plot of the page in a folder, as PNG, PDF or SVG, on a white background and with
   the aspect of each tab.
Export Python script
   A script that repeats the analysis without the GUI: same catalogs, selections and
   parameters, written with :mod:`mgcs_pytools.io` and
   :func:`~mgcs_pytools.statistical_membership.compute_statistical_membership`. Useful
   to run large analyses on a server or to document the analysis of a paper.
