# Changelog

All notable changes to MGCS_pytools are listed here. Versions follow
[PEP 440](https://peps.python.org/pep-0440/): `b` marks a beta release.

## 0.4.0b2 — beta

### New

- **Field stars from the target catalog.** When there is no parallel field, target and field
  can be two regions of the same catalog: a circle and a ring, or two polygons. In the GUI
  they are drawn on a map of the stars in the Data step; in the library use `FieldSelection`
  and `split_catalog`. The field area is measured from the footprint of the stars.
- **Foreground extinction.** E(B-V) toward the cluster from the IRSA dust service or the NED
  calculator (Schlafly & Finkbeiner 2011), from a FITS image or a table, or typed. It gives
  dereddened CMDs in the Results step and the columns `<band>_0` in the exported catalog; the
  membership does not depend on it. In the library: `query_irsa`, `query_ned`,
  `read_extinction_map` and `add_dereddened_magnitudes`.
- **Extinction ratios of NED** for 38 HST filters, as an alternative to the default ones, which
  do not change. *Query NED* selects them. They give a smaller F814W extinction (by 6%), so the
  differential reddening and the dereddened colors change.
- **Data step with two tabs**, one for the target and one for the field. The parallel field can
  have its own RA/Dec columns, coordinate frame and scale; by default the frame and the scale are
  those of the target.
- **Column names suggested while typing** the row selection, the missing-value codes and the
  columns of the catalogs: Tab inserts the first one.
- **Text catalogs with any common header.** The separator, the column names and the first row
  are found automatically; the formats of VizieR, CDS, the AAS journals, SExtractor, DAOPHOT,
  IPAC and ECSV, VOTable and compressed text are read. *Reading options...* in the GUI, or
  `TextLayout` in the library, are for the files that are not recognized.

### Fixed

- Text catalogs with more values than column names were read with the columns shifted, and
  the first star of those without names was lost. The first is now an error, and the columns
  of the second are called `col1`, `col2`...
- Proper motions: redrawing the MCMC traces after a change of the model used the new model
  instead of that of the run.
- The GUI could close suddenly while reading a catalog or during a computation.
- User guide: the screenshot of the *Regions and grids* tab was wrong.

### Compatibility

- Sessions saved by 0.4.0b1 still open. Those saved by this version do not open in 0.4.0b1.

### Known limitations

- The field area measured from a catalog region does not exclude small gaps, such as the
  halo of a bright star.
- A field region inside the cluster still contains members, which lowers the memberships:
  choose it as far from the center as the catalog allows.

## 0.4.0b1 — beta

First beta of the graphical interface. The library API is usable, but it may still change
before 0.4.0. Please report problems and suggestions on the
[issue tracker](https://github.com/LR-inaf/MGCS_pytools/issues), mentioning the version
(shown in *Help → About*) and, when possible, the session file and the Log panel output.

### Install

```bash
pip install --pre "mgcs-pytools[gui]"
mgcs-gui
```

`--pre` is needed because pip skips beta releases by default; without it pip keeps
installing the latest stable release.

### Graphical interface (new)

- `mgcs-gui`: a PySide6 application with light and dark themes, colormap choices, equal or
  auto aspect for every plot, sessions that can be saved and reopened, and help buttons that
  open the matching documentation page.
- **Photometric membership**, in five steps:
  - **Data**: read and inspect the target and parallel-field catalogs, map the columns and
    select rows. Warnings flag magnitude sentinels and photometric errors of 1 mag or more.
  - **Parameters**: grouped options with HST extinction presets.
  - **Region of interest**: drawn on the CMD.
  - **Run**: live plots of the cumulative reddening map, the correction added at each
    iteration, the corrected CMD colored by membership and the convergence criterion. After
    the last iteration it also shows the correction a further iteration would add.
  - **Results**: membership CMD, differential reddening (map and CMD before and after the
    correction) and the *Regions and grids* tab (concentric regions, Voronoi grid of each
    region, reference stars). Export of the catalog, the figures and a Python script that
    repeats the run.
- **Proper motions**, in four steps: a Gaussian mixture of the vector point diagram with any
  number of components.
  - **Model**: per-component priors and the selectable emcee walker moves.
  - **Run**: stoppable, reproducible with a seed.
  - **Results**: autocorrelation time, a parameter table exported as CSV, TSV or LaTeX, and
    traces and corner plots. The customizable VPD shows points, marginal histograms with the
    fit, a membership color bar and component contours. Per-component memberships can be
    exported.

### Library (new)

- `mgcs_pytools.io`: read, inspect and write star catalogs.
- `mgcs_pytools.plotting`: a GUI-safe plotting package split by topic.
- `PhotometricConfig` with validation, paper-run defaults and a recommended interactive
  configuration. It includes HST extinction presets and coordinate frames with true
  tangent-plane areas.
- Progress callbacks and cooperative cancellation for long runs. Progress reports include
  regions, grids, reference stars and convergence values.
- Explicit random generators, so runs are reproducible.
- Optional averaging over jittered Voronoi grid realizations, an optional cluster center for
  the concentric regions, a configurable maximum area ratio of merged Voronoi cells and a
  per-star significance threshold for the reddening corrections.
- `MixtureConfig` for Gaussian mixtures with any number of components, selectable walker
  moves, autocorrelation time, LaTeX parameter tables and HDF5 chains.
- Sphinx documentation with a GUI user guide, NGC 6749 tutorials (Paper II, A&A 707, A258,
  2026) and a method page, bundled offline in the wheel.

### Changed results

These fixes change the memberships compared with 0.2.x:

- The field star density uses the area of the parallel field.
- Convergence is judged on the estimated residual color shift.
- The reddening correction excludes only the star itself from its reference neighbors.
- A point lying on a shared Voronoi cell edge is counted once.

### Known limitations

- The MCMC sampling runs on a single CPU core.
- Stars with very large photometric errors get meaningless memberships when several Voronoi
  grids are averaged: exclude them with the row selection, as the Data step suggests.
