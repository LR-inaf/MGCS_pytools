.. _gui-run:

4. Run
======

.. figure:: /_static/images/gui/run.png
   :width: 100%
   :alt: Run step during the first iteration.

   First iteration on NGC 6749: differential reddening map and target CMD.

The page summarizes the input and lists any remaining problem; **Run** is enabled when
there are no errors. Each iteration

1. corrects the differential reddening of every star with its nearest reference stars;
2. decontaminates the corrected CMD of each spatial region, subtracting the expected number
   of field stars in every Voronoi cell.

The progress bar follows the regions of the current iteration. After each iteration the
plots show the reddening map accumulated so far and the target CMD colored by membership.
The iterations stop when the typical residual correction is smaller than the median color
error, after one more iteration, or at the maximum number of iterations
(:ref:`param-iterations`).

**Stop** ends the run at the end of the current region; no result is kept. The run happens
in the background: you can browse the other steps, but changes apply to the next run only.

At the end the results step opens automatically.

Run time
--------

The time grows with the number of stars and with the **grid realizations**. For the 50 097
stars of NGC 6749 one run takes about 15 s with one grid and about 2 minutes with the
recommended 10 grids.
