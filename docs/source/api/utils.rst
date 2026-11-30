Diagnostic Plots (``mgcs_pytools.plotting``)
============================================

.. automodule:: mgcs_pytools.plotting

Every function returns a :class:`matplotlib.figure.Figure` and accepts ``ax`` (single
panel) or ``fig`` (multi-panel) to draw on an existing figure. The former location
``mgcs_pytools.utils.plotting`` still works but is deprecated.

Color-Magnitude Diagrams
------------------------
.. autofunction:: mgcs_pytools.plotting.plot_cmd
.. autofunction:: mgcs_pytools.plotting.plot_rotated_cmd

Photometric Membership
----------------------
.. autofunction:: mgcs_pytools.plotting.plot_membership_overview
.. autofunction:: mgcs_pytools.plotting.plot_decontamination_snapshot
.. autofunction:: mgcs_pytools.plotting.plot_spatial_membership
.. autofunction:: mgcs_pytools.plotting.plot_membership_histogram

Reddening & Spatial Maps
------------------------
.. autofunction:: mgcs_pytools.plotting.plot_reddening_map
.. autofunction:: mgcs_pytools.plotting.sky_offsets

Voronoi Grids
-------------
.. autofunction:: mgcs_pytools.plotting.plot_voronoi_grid
.. autofunction:: mgcs_pytools.plotting.plot_cmd_and_vorgrid
.. autofunction:: mgcs_pytools.plotting.show_cmds_with_voronoi

MCMC Diagnostics & Vector Point Diagrams
----------------------------------------
.. autofunction:: mgcs_pytools.plotting.traceplots
.. autofunction:: mgcs_pytools.plotting.plot_corner
.. autofunction:: mgcs_pytools.plotting.plot_vpd_and_mdist_component
.. autofunction:: mgcs_pytools.plotting.univar_norm_pdf

Offline Documentation Utilities (``mgcs_pytools.docs``)
=======================================================

.. automodule:: mgcs_pytools.docs
   :members: open_docs, get_docs_path, build_docs, open_docs_cli
