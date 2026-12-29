.. _gui-data:

1. Data
=======

.. figure:: /_static/images/gui/data.png
   :width: 100%
   :alt: Data step with the NGC 6749 catalog loaded for both fields.

   The target of NGC 6749, with the CMDs of the target and of the parallel field.

The target and the field stars have a tab each, with their file, row selection and columns. The
messages and the CMDs on the right refer to both.

Catalogs
--------

Load the **target** catalog (the cluster field), then choose where the field stars, used to
estimate the contamination, come from (see :ref:`gui-field-stars`). Text tables, VOTable, FITS and HDF5
files are supported (see :ref:`gui-formats`). For FITS and HDF5 files with several tables,
choose one in **Table**. Files are read in the background, and a preview of the selected
rows is shown in each tab.

**Row selection**
   A ``pandas`` query that keeps only some rows, for example
   ``mag1 > 0 and flag == 1``. Column names are those shown in the preview.

**Missing-value codes**
   Values that mean "no measurement", written as ``column = value`` pairs separated by
   commas (``mag1 = 99.99, err1 = 9.99``). They become NaN before the row selection.

While you type in these two fields, the columns that match are listed under the cursor. Press
:kbd:`Tab` to insert the first one, or choose another with the arrows and :kbd:`Enter`. Names
that a query cannot contain as they are, such as ``E(B-V)``, are quoted with backticks.

.. _gui-formats:

Text catalogs
-------------

The program finds the separator (spaces, tabs, commas, semicolons or vertical bars), the line
of the column names and the first row of data. It skips comments, titles and lines of units,
and reads files compressed with gzip, bzip2 or xz. The names can be in a comment, as in
``# ra dec mag1 mag2``. These tables are also recognized:

- VizieR (tab-separated), CDS, and the machine-readable tables of the AAS journals;
- SExtractor, DAOPHOT/ALLSTAR and IRAF DAOPHOT;
- IPAC and ECSV.

The suffixes ``(N)`` in the names of some HST catalogs are removed. A file without names is
read with the names ``col1``, ``col2``...: the text above the preview says so.

The rows must have as many values as the column names, otherwise the values would end up in
the wrong columns. If they do not, the line with the problem is shown and nothing is read. In
a table separated by spaces, missing values need a code (``nan``, ``INDEF``, ``--``...): a
blank would shift the next values.

If a file is not read, or the columns are wrong, press **Reading options...** and choose the
separator, the line of the column names (0 if there are none) and the first line of data. The
dialog shows the first lines of the file and the columns found with these options, which are
saved in the session.

.. figure:: /_static/images/gui/data_reading_options.png
   :width: 80%
   :alt: Dialog with the first lines of a text catalog and its reading options.

   Reading options of a catalog with comments and units.

.. note::

   Coordinates in sexagesimal format (``19 05 15.3``) are not converted: the catalog needs
   RA and Dec in degrees, or positions in pixels.

.. _gui-field-stars:

Field stars
-----------

**Separate file**
   The parallel field (a control field near the cluster) is another catalog.

**Target file, selected by rows**
   Some catalogs contain both fields, with different magnitude columns (in
   ``NGC6749.CAT.v1`` the target stars have ``m6061c > 0`` and the parallel-field stars
   ``m6062c > 0``). Write a different row selection for each field.

.. figure:: /_static/images/gui/data_field.png
   :width: 100%
   :alt: Parallel field catalog tab, with the field stars taken from the target file.

   The parallel field of NGC 6749: same file as the target, other rows and magnitudes.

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

In each tab, choose the columns of the positions and of the two magnitudes; the target also
needs their errors. The names can differ between the two catalogs. RA and Dec are recognized
automatically when their names are common. See :ref:`param-columns`.

Choose a column from the list, or type part of its name: :kbd:`Tab` or :kbd:`Enter` take the
first match, the arrows select another. A name that is not in the catalog is not accepted, and
the previous column comes back.

The **coordinate frame** tells how the positions are measured: RA/Dec in degrees, a
tangent plane in any unit, or detector pixels. For the last two, give the **coordinate
scale** in arcseconds per unit (for example the pixel scale). The parallel field uses the
frame and the scale of the target, unless you choose others in its tab: for example, a target
with RA/Dec and a field in pixels. See :ref:`param-coordinates`.

Checks
------

The messages above the CMDs are updated as you edit:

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
