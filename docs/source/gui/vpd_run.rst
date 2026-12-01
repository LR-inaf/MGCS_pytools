.. _gui-vpd-run:

Proper motions 3. Run
=====================

.. figure:: /_static/images/gui/vpd_run.png
   :width: 100%
   :alt: Run step: evolution of the component means during the sampling.

   The component means of NGC 6749 settle after about 150 steps; the dashed line is the
   burn-in.

**Run** starts the sampling in the background. The plot follows the median over the
walkers of the component means: when the curves become flat the walkers have reached the
high-probability region, which tells whether the burn-in is long enough. The acceptance
fraction is shown above the plot (typically 0.2–0.5).

**Stop** ends the sampling and keeps the steps already done, which are passed to the
results: useful to stop a long run once it has converged.

**Load chain…** reads a chain saved from the results (HDF5): the model stored with it
replaces the current one, and the results open without sampling again.

For the 2 207 stars of NGC 6749, 2 000 steps with 50 walkers take about 20 s.
