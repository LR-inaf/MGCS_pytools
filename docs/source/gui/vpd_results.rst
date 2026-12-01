.. _gui-vpd-results:

Proper motions 4. Results
=========================

.. figure:: /_static/images/gui/vpd_results.png
   :width: 100%
   :alt: Results step: VPD colored by the cluster membership, with component contours and
         marginal distributions.

   NGC 6749: VPD colored by the membership to the cluster, with the 1σ, 2σ and 3σ
   contours of the two components.

**Burn-in** and **Thin** select the posterior samples; changing them recomputes the
results. The line below reports the autocorrelation time of the chain: emcee recommends a
chain at least 50 times longer, otherwise the line turns orange and suggests more steps. Every star gets a membership to every component (the probabilities sum to one):
**Component** chooses the one that colors the diagram and is counted above the
**membership threshold**.

Tabs
----

Parameters
   Median and 16th–84th percentile errors of every parameter, fractions of all the
   components included; fixed and linked parameters are marked. **Export table…** saves
   it as CSV, TSV or a LaTeX ``tabular`` (``.tex``) with one column per component, ready
   for a paper.
Traces
   Walkers of every parameter, with the burn-in in red.
Corner
   Posterior of the free parameters and of the fraction of the chosen component.
Vector point diagram
   Its layers are switched on and off above the plot: the **points**, their **membership
   colors** (colormap chosen above the tabs) with a color bar, the **marginal
   distributions** of the data and of the components (locked to the diagram axes), and the
   **component contours**, ellipses at 1, 2 and 3 standard deviations of the intrinsic
   distribution of every component (posterior medians). The exported figure uses the same
   layers.

.. figure:: /_static/images/gui/vpd_results_parameters.png
   :width: 100%
   :alt: Parameter table of the NGC 6749 fit.

   Posterior of the NGC 6749 fit: cluster mean motion (−2.817, −5.991) mas/yr.

Exports
-------

Export catalog
   The fitted stars with one column per component, ``membership_<name>``.
Export figures
   The parameter table (CSV) and the plots, on a white background.
Save chain…
   The chain with its model (HDF5), to reload it in the run step.
Export Python script
   A script that repeats the fit without the GUI.
