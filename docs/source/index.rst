MGCS_pytools
============

.. image:: /_static/images/logo.svg
   :width: 120px
   :align: right
   :alt: MGCS_pytools logo

**MGCS_pytools** separates the stars of a globular cluster from the field population
along the same line of sight. It was developed for the *Missing Globular Cluster Survey*
(MGCS, `Massari et al. 2025 <https://doi.org/10.1051/0004-6361/202554007>`_), an HST
program targeting faint, reddened Galactic globular clusters, and it is described and
applied to NGC 6749 in paper II of the survey
(`A&A 707, A258, 2026 <https://doi.org/10.1051/0004-6361/202558333>`_).

It provides two complementary memberships:

**Photometric membership** (:mod:`mgcs_pytools.statistical_membership`)
   Statistical subtraction of a parallel field from the color-magnitude diagram on
   adaptive Voronoi cells, iterated with a differential reddening correction. Available
   from Python and from a :ref:`graphical interface <gui-guide>`.

**Proper-motion membership** (:mod:`mgcs_pytools.mcmc`)
   Gaussian mixture of the vector point diagram with any number of components (cluster,
   field and other populations), including the error of every star, sampled with MCMC:
   every star gets its probability of belonging to each component. Available from Python
   and from the :ref:`graphical interface <gui-vpd-data>`.

.. list-table::
   :widths: 50 50

   * - .. figure:: /_static/images/ngc6749/decontamination.png
          :alt: CMD decontamination of NGC 6749.

          CMD decontamination of NGC 6749.
     - .. figure:: /_static/images/ngc6749/vpd.png
          :alt: Proper-motion mixture fit of NGC 6749.

          Proper-motion membership of NGC 6749.

Where to start
--------------

* :doc:`installation`, then the :doc:`quickstart` for a first analysis in a few lines.
* The :ref:`GUI user guide <gui-guide>` to work without writing code.
* The :ref:`tutorials <tutorials>`, which repeat the NGC 6749 analysis of paper II.
* The :ref:`method <method>` page for the algorithms and their validation.

Supporting tools: catalog reading and writing in CSV, TSV, ASCII, FITS and HDF5
(:mod:`mgcs_pytools.io`) and the diagnostic plots (:mod:`mgcs_pytools.plotting`). This
documentation is installed with the package and opens offline with ``mgcs-docs`` (or
**Help** in the GUI).

Citation
--------

If you use MGCS_pytools in a publication, please cite paper II of the survey
(`A&A 707, A258, 2026 <https://doi.org/10.1051/0004-6361/202558333>`_) and the survey
paper (`Massari et al. 2025, A&A <https://doi.org/10.1051/0004-6361/202554007>`_).

.. toctree::
   :maxdepth: 2
   :caption: Getting started
   :hidden:

   installation
   quickstart

.. toctree::
   :maxdepth: 2
   :caption: Graphical interface
   :hidden:

   gui/index

.. toctree::
   :maxdepth: 2
   :caption: Tutorials and method
   :hidden:

   tutorials/index
   method

.. toctree::
   :maxdepth: 2
   :caption: API reference
   :hidden:

   api/index

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
