.. _gui-run:

4. Run
======

.. figure:: /_static/images/gui/run.png
   :width: 100%
   :alt: Run step at the end of the run: reddening maps, corrected CMD and convergence.

   End of the NGC 6749 run: the third iteration, and a hypothetical fourth one, only add
   noise to the reddening map, and the residual correction is well below the median color
   error.

The page summarizes the input and lists any remaining problem; **Run** is enabled when
there are no errors. Each iteration

1. corrects the differential reddening of every star with its nearest reference stars;
2. decontaminates the corrected CMD of each spatial region, subtracting the expected number
   of field stars in every Voronoi cell.

The progress bar follows the regions of the current iteration. The four plots follow the
iterations:

Differential reddening
   The correction accumulated up to the current iteration.
Added in iteration N
   The correction added by the current iteration alone: large and structured at first,
   only scattered noise once the reddening has converged.
Would be added in iteration N + 1
   Shown at the end of the run: the correction that one more iteration would apply,
   obtained by repeating only the reddening step on the final magnitudes and memberships.
   Scattered noise means that the map has converged; a coherent patch means that some area
   still needs correcting (run more iterations, or check the reference stars there).
Corrected CMD
   The CMD corrected up to the current iteration, colored by the membership of the last
   completed decontamination.
Convergence
   The typical residual correction of every iteration, as a color shift, against the
   median color error; the empty point is the one of the further iteration above. The
   iterations stop when the correction falls below the error,
   after one more iteration, or at the maximum number of iterations
   (:ref:`param-iterations`).

**Stop** ends the run at the end of the current region; no result is kept. The run happens
in the background: you can browse the other steps, but changes apply to the next run only.

At the end the results step opens automatically.

Run time
--------

The time grows with the number of stars and with the **grid realizations**. For the 50 097
stars of NGC 6749 one run takes about 15 s with one grid and about 2 minutes with the
recommended 10 grids.
