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

Load the **target** catalog (the cluster field) and the **parallel field** catalog (a
control field used to estimate the contamination). Supported formats are CSV, TSV,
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

**Parallel field stars are in the target file**
   Some catalogs contain both fields, with different magnitude columns (in
   ``NGC6749.CAT.v1`` the target stars have ``m6061c > 0`` and the parallel-field stars
   ``m6062c > 0``). Check this box to use the target file for the parallel field too, then
   write a different row selection for each field.

Columns and coordinates
-----------------------

Choose the columns of the positions, of the two target magnitudes and their errors, and of
the two parallel-field magnitudes; RA and Dec are recognized automatically when their
names are common. See :ref:`param-columns`.

The **coordinate frame** tells how the positions are measured: RA/Dec in degrees, a
tangent plane in any unit, or detector pixels. For the last two, give the **coordinate
scale** in arcseconds per unit (for example the pixel scale). See
:ref:`param-coordinates`.

Checks
------

The messages below the mapping are updated as you edit:

* errors (red) block the next steps: missing columns, empty selections, or target and
  parallel field taken from the same file with the same row selection;
* warnings (orange) do not: stars with missing values in the chosen columns,
  magnitudes equal to 0 or above 90 (usually missing-value codes), or photometric errors of
  1 mag or more. Exclude those stars with the row selection: when several Voronoi grids are
  averaged (:ref:`param-grid`) the magnitudes are perturbed with their errors, and a star
  with a huge error lands at a random position of the CMD. In ``NGC6749.CAT.v1`` for
  example ``sm6061`` is 10 for stars without a measured error: add
  ``and sm6061 < 1 and sm8141 < 1`` to the target selection.

The preview shows the CMDs of the two fields with the chosen columns.
