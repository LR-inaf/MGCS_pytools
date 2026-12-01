.. _gui-vpd-results:

Proper motions 4. Results
=========================

.. figure:: /_static/images/gui/vpd_results.png
   :width: 100%
   :alt: Results step: VPD colored by the cluster membership with the marginal distributions.

   NGC 6749: VPD colored by the membership to the cluster component.

**Burn-in** and **Thin** select the posterior samples; changing them recomputes the
results. Every star gets a membership to every component (the probabilities sum to one):
**Component** chooses the one that colors the diagram and is counted above the
**membership threshold**.

Tabs
----

Parameters
   Median and 16th–84th percentile errors of every parameter, fractions of all the
   components included; fixed and linked parameters are marked.
Traces
   Walkers of every parameter, with the burn-in in red.
Corner
   Posterior of the free parameters and of the fraction of the chosen component.
Vector point diagram
   Stars colored by the membership, with the marginal distributions of the data and of the
   components.

.. figure:: /_static/images/gui/vpd_results_parameters.png
   :width: 100%
   :alt: Parameter table of the NGC 6749 fit.

   Posterior of the NGC 6749 fit: cluster mean motion (−2.817, −5.991) mas/yr.

Exports
-------

Export catalog
   The fitted stars with one column per component, ``membership_<name>``; optionally only
   the members of the chosen component.
Export figures
   The parameter table (CSV) and the plots, on a white background.
Save chain…
   The chain with its model (HDF5), to reload it in the run step.
Export Python script
   A script that repeats the fit without the GUI.
