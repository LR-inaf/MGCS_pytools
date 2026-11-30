.. _gui-roi:

3. Region of interest
=====================

.. figure:: /_static/images/gui/roi.png
   :width: 100%
   :alt: Region of interest step: target CMD with the turn-off and rotated CMD with the
         reference region.

   Turn-off (red cross) and region of interest on the rotated CMD of NGC 6749.

The differential reddening correction compares every star with the **fiducial line** of
the main sequence. It works in a rotated CMD whose origin is the main-sequence turn-off and
whose abscissa is parallel to the reddening vector, so that reddening moves the stars only
horizontally.

1. **Turn-off.** Press **Pick turn-off** and click the turn-off (the bluest point of the
   main sequence) on the CMD on the left, or type its magnitude and color. See
   :ref:`param-turnoff`.
2. **Region of interest.** On the rotated CMD, draw a polygon around the main sequence
   below the turn-off: click to add the vertices and click the first vertex to close the
   polygon. Drag the vertices to adjust it, or edit their coordinates in the table; press
   **Esc** (with the mouse on the plot) to start again. See :ref:`param-roi`.

The stars inside the region are highlighted and their fiducial line is drawn in red,
together with the number of stars and of fiducial bins. Use a region spanning at least
three bins of the fiducial line (see :ref:`param-ord-step`): with fewer bins the line
becomes almost straight and the correction degrades. During the run only the stars of the
region with membership above the reference threshold are used.

**Export** saves turn-off and region of interest to a JSON file and **Import** reads them
back, for example to reuse a region in another session. The region depends on the
extinction ratios, which define the rotation: the program warns if an imported region was
drawn with different ones.

.. tip::

   The navigation toolbar of the plots (zoom, pan) and the polygon tool share the mouse:
   deselect zoom or pan in the toolbar before drawing.
