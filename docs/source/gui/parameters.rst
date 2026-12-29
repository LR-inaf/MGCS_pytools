.. _gui-parameters:

2. Parameters
=============

.. figure:: /_static/images/gui/parameters.png
   :width: 100%
   :alt: Parameters step.

   The parameters of the NGC 6749 run of the paper.

The page groups the settings of the pipeline. Hover a field for its explanation, or press
its **?** button for the full description in the :ref:`parameter reference
<gui-parameter-reference>`. Values are checked as you type; **Restore recommended values**
resets the page (the catalog columns, turn-off and region of interest are kept).

Extinction
   Pick the HST filter of each band to fill the extinction ratios A(band)/A(V), or type
   them. The two values set the direction of the reddening vector. See
   :ref:`param-extinction`.

Field area and spatial regions
   The **parallel field area** rescales the field star counts to each region of the
   target. Prefer the nominal area of the detector; **Estimate from the parallel-field
   stars** uses the convex hull of the stars, a slight underestimate for sparse fields.
   **Field stars per region** sets the size of the concentric regions, and the optional
   **cluster center** their center. See :ref:`param-parallel-fov`, :ref:`param-minstars`
   and :ref:`param-center`. With field stars selected by position, the area and the
   center come from step 1 and are only shown.

Decontamination
   Size and construction of the Voronoi cells of the CMD and method of the membership
   probability. The recommended values average the membership over 10 Voronoi grids with
   the analytical method: more stable memberships at about ten times the run time of a
   single grid. See :ref:`param-stars-per-cell`, :ref:`param-grid` and
   :ref:`param-method`.

Differential reddening and iterations
   Number of reference neighbors, bin size of the fiducial line, significance threshold
   of the corrections, membership threshold of the reference stars and maximum number of
   iterations. See :ref:`param-nref`, :ref:`param-ord-step`, :ref:`param-threshold`,
   :ref:`param-member-threshold` and :ref:`param-iterations`.
