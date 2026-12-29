.. _gui-data:

1. Data
=======

.. figure:: /_static/images/gui/data.png
   :width: 100%
   :alt: Data step with the NGC 6749 catalog loaded for both fields.

   NGC 6749: target and parallel field come from the same HST catalog, selected with two
   row selections.

Catalogs
--------

Load the **target** catalog (the cluster field), then choose where the field stars, used to
estimate the contamination, come from (see :ref:`gui-field-stars`). Supported formats are CSV, TSV,
whitespace-separated ASCII (including the HST reduction catalogs, whose ``name(N)``
column suffixes are removed), FITS and HDF5. For FITS and HDF5 files with several tables,
choose one in **Table**. Files are read in the background, and a preview of the selected
rows is shown below each panel.

**Row selection**
   A ``pandas`` query that keeps only some rows, for example
   ``m6061c > 0 and oktot == 1``. Column names are those shown in the preview.

**Missing-value codes**
   Values that mean "no measurement", written as ``column = value`` pairs separated by
   commas (``sm6061 = 10, m6061c = 0``). They become NaN before the row selection.

.. _gui-field-stars:

Field stars
-----------

**Separate file**
   The parallel field (a control field near the cluster) is another catalog.

**Target file, selected by rows**
   Some catalogs contain both fields, with different magnitude columns (in
   ``NGC6749.CAT.v1`` the target stars have ``m6061c > 0`` and the parallel-field stars
   ``m6062c > 0``). Write a different row selection for each field.

**Target file, selected by position**
   Without a parallel field, take the field stars from the outskirts of the target catalog.
   The field magnitudes are then those of the target, and the field area is computed from
   the regions.

.. figure:: /_static/images/gui/data_position.png
   :width: 100%
   :alt: Data step with the target and field stars selected by position.

   Target (inside the orange circle) and field (outside the blue one) in the same catalog.

With **Circle and ring**, type the radii or drag the circles on the map. The stars between
the two circles are not used. With **Polygons**, press *Draw target* or *Draw field* and
click on the map to add the vertices; click the first one to close the polygon, then drag
the vertices to adjust it. The **cluster center** is the center of the circles and of the
spatial regions of the analysis.

Take the field as far from the cluster as possible: cluster stars in the field are
subtracted from the target and lower its membership. Type the **tidal radius** to see it on
the map and to be warned when the field starts inside it. See
:ref:`method-field-selection` for the limits of this choice and
:ref:`param-field-selection` for the parameters.

Columns and coordinates
-----------------------

Choose the columns of the positions, of the two target magnitudes and their errors, and of
the two field magnitudes; RA and Dec are recognized automatically when their
names are common. See :ref:`param-columns`.

The **coordinate frame** tells how the positions are measured: RA/Dec in degrees, a
tangent plane in any unit, or detector pixels. For the last two, give the **coordinate
scale** in arcseconds per unit (for example the pixel scale). See
:ref:`param-coordinates`.

Checks
------

The messages below the mapping are updated as you edit:

* errors (red) block the next steps: missing columns, empty selections, target and
  parallel field taken from the same file with the same row selection, or regions that are
  not consistent;
* warnings (orange) do not: stars with missing values in the chosen columns,
  magnitudes equal to 0 or above 90 (usually missing-value codes), or photometric errors of
  1 mag or more. Exclude those stars with the row selection: when several Voronoi grids are
  averaged (:ref:`param-grid`) the magnitudes are perturbed with their errors, and a star
  with a huge error lands at a random position of the CMD. In ``NGC6749.CAT.v1`` for
  example ``sm6061`` is 10 for stars without a measured error: add
  ``and sm6061 < 1 and sm8141 < 1`` to the target selection.

The preview shows the CMDs of the two fields with the chosen columns.
