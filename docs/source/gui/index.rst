.. _gui-guide:

GUI user guide
==============

The graphical interface runs both memberships without writing code, in two tabs:

**Photometric membership**
   Load the catalogs, set the parameters, draw the reference region, run the iterative
   differential reddening correction and decontamination, then inspect and export the
   results.
**Proper motions**
   2D analysis of the vector point diagram: load the proper motions, define the Gaussian
   components, sample their posterior and get the parameters of every component and the
   membership of every star to each.

Every setting has a tooltip; the **?** buttons open the matching section of the
:ref:`parameter reference <gui-parameter-reference>`, and **F1** the page of the current
step.

Installation and start
----------------------

The GUI needs the optional ``gui`` dependencies (PySide6):

.. code-block:: bash

   pip install "mgcs-pytools[gui]"
   mgcs-gui

``python -m mgcs_pytools.gui`` works as well, and ``mgcs-gui analysis.mgcs.json`` opens a
saved session directly.

The window
----------

The list on the left of each tab shows the steps of its workflow. A step becomes available
when the previous ones are valid: the steps after **Data** need loaded catalogs and mapped
columns, **Results** needs a completed run. The **Log** panel at the bottom shows the
messages of the pipeline; choose the level of detail or hide it from the **View** menu.

.. toctree::
   :maxdepth: 1
   :caption: Photometric membership

   data
   parameters
   roi
   run
   results

.. toctree::
   :maxdepth: 1
   :caption: Proper-motion membership

   vpd_data
   vpd_model
   vpd_run
   vpd_results

.. toctree::
   :maxdepth: 1

   parameter_reference

Sessions
--------

**File > Save session** writes a ``.mgcs.json`` file with the catalog files, row
selections, missing-value codes, column mapping and every parameter of both tabs (turn-off,
region of interest and mixture components included). **File > Open session** restores it and reads the catalogs again;
catalog paths are also looked up next to the session file, so a folder with the session
and its catalogs can be moved or shared. The results are not stored in the session:
export them from the :ref:`results step <gui-results>`.

Appearance
----------

**View > Theme** follows the system theme or forces a light or dark one; the plots follow
the theme, while exported figures always have a white background. The colormaps of the
membership and of the reddening maps are chosen in the results step. Every plot has an
**Aspect** menu next to its toolbar:

``As plotted``
   Sky maps with the same scale on both axes, diagrams filling the panel.
``Equal``
   One unit has the same length on both axes (CMDs become narrow).
``Auto``
   Every plot fills its panel.

The aspect also applies to the images saved with the toolbar and to the exported figures.

.. figure:: /_static/images/gui/results_dark.png
   :width: 100%
   :alt: Results step with the dark theme and the viridis colormap.

   The results step with the dark theme and the ``viridis`` membership colormap.

Help
----

**Help > Documentation** opens this documentation in the web browser; it is installed
with the package (build it with ``mgcs-docs --build`` in a development checkout).
**Help > How to cite** shows the references to cite in a publication.
