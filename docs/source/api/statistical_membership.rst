Statistical Membership & Reddening (``mgcs_pytools.statistical_membership``)
=============================================================================

.. automodule:: mgcs_pytools.statistical_membership

Configuration
-------------
See also the :ref:`parameter reference <gui-parameter-reference>`.

.. autoclass:: mgcs_pytools.statistical_membership.PhotometricConfig
   :members: recommended, validate, validate_catalogs, pipeline_kwargs, to_dict, from_dict, to_json, from_json

.. autoclass:: mgcs_pytools.statistical_membership.ColumnMapping
   :members:

.. autoclass:: mgcs_pytools.statistical_membership.ReddeningParams
   :members:

.. autoclass:: mgcs_pytools.statistical_membership.FieldSelection
   :members:

.. autoclass:: mgcs_pytools.statistical_membership.ValidationIssue

Field Stars from the Target Catalog
-----------------------------------
.. autofunction:: mgcs_pytools.statistical_membership.split_catalog
.. autoclass:: mgcs_pytools.statistical_membership.CatalogSplit

Extinction presets
------------------
.. automodule:: mgcs_pytools.statistical_membership.extinction
   :members: ExtinctionPreset, find_preset, PRESETS, NED_PRESETS, PRESET_SETS

Foreground extinction
---------------------
.. automodule:: mgcs_pytools.statistical_membership.dust
   :members: ForegroundExtinction, query_irsa, query_ned, read_extinction_map, add_dereddened_magnitudes

Centroidal Voronoi Tessellation (CVT) Grid
------------------------------------------
.. autoclass:: mgcs_pytools.statistical_membership.CVTGrid
   :members:
   :undoc-members:
   :show-inheritance:

Statistical Membership Decontamination
--------------------------------------
.. autofunction:: mgcs_pytools.statistical_membership.compute_statistical_membership
.. autoclass:: mgcs_pytools.statistical_membership.ProgressReport
.. autoclass:: mgcs_pytools.statistical_membership.GroupGrid
.. autoexception:: mgcs_pytools.statistical_membership.PipelineCancelled

Spatial Grouping and Coordinates
--------------------------------
.. autofunction:: mgcs_pytools.statistical_membership.spatial_groupby
.. autofunction:: mgcs_pytools.statistical_membership.coordinates.to_tangent_arcsec
.. autofunction:: mgcs_pytools.statistical_membership.coordinates.from_tangent_arcsec
.. autofunction:: mgcs_pytools.statistical_membership.coordinates.frame_center
.. autofunction:: mgcs_pytools.statistical_membership.coordinates.footprint_area

Cell Membership Probabilities
-----------------------------
.. autofunction:: mgcs_pytools.statistical_membership.get_membership

Differential Reddening Correction
---------------------------------
.. autofunction:: mgcs_pytools.statistical_membership.differential_reddening
.. autoclass:: mgcs_pytools.statistical_membership.DifferentialReddeningResult
.. autofunction:: mgcs_pytools.statistical_membership.rotate_cmd
.. autofunction:: mgcs_pytools.statistical_membership.unrotate_cmd
.. autofunction:: mgcs_pytools.statistical_membership.reddening_angle
.. autofunction:: mgcs_pytools.statistical_membership.fit_fiducial_line
.. autoclass:: mgcs_pytools.statistical_membership.FiducialLine

``compute_differential_reddening`` is kept for compatibility: it returns the same results
as a tuple.

.. autofunction:: mgcs_pytools.statistical_membership.compute_differential_reddening

Interactive Region of Interest (ROI) Selector
---------------------------------------------
.. autoclass:: mgcs_pytools.statistical_membership.ROISelector
   :members:
   :undoc-members:
   :show-inheritance:

Region Point Query Tools
------------------------
.. autofunction:: mgcs_pytools.statistical_membership.get_regions_count
.. autofunction:: mgcs_pytools.statistical_membership.get_pts_in_regions
