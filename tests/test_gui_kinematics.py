"""Tests of the proper-motion (Gaussian mixture) workflow of the GUI."""

import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QLineEdit, QSpinBox, QTableWidget, QTableWidgetItem

from mgcs_pytools.gui.kinematics.data_page import VpdDataPage, guess_vpd_columns
from mgcs_pytools.gui.kinematics.model_page import FIX_RHO_COLUMN, ModelPage
from mgcs_pytools.gui.kinematics.panel import RESULTS, RUN
from mgcs_pytools.gui.kinematics.run_page import McmcRunPage, MixtureRun
from mgcs_pytools.gui.main_window import MainWindow
from mgcs_pytools.gui.script import kinematics_script
from mgcs_pytools.gui.session import CatalogSource, Session
from mgcs_pytools.mcmc.config import ComponentPrior, MixtureConfig, VPDColumns

TIMEOUT = 10_000


def _cell(table: QTableWidget, row: int, column: int) -> QTableWidgetItem:
    item = table.item(row, column)
    assert item is not None
    return item


COLUMNS = VPDColumns("pmra", "pmdec", "pmra_error", "pmdec_error")


@pytest.fixture
def pm_catalog(tmp_path: Path) -> Path:
    """Cluster (300 stars at (1, 2)) and field (300 broad stars), plus 5 without errors."""
    rng = np.random.default_rng(0)
    xy = np.vstack([rng.normal([1.0, 2.0], 0.2, (300, 2)), rng.normal([-1.0, 0.0], 1.5, (300, 2))])
    df = pd.DataFrame(
        {"pmra": xy[:, 0], "pmdec": xy[:, 1], "pmra_error": 0.05, "pmdec_error": 0.05}
    )
    df.loc[:4, "pmra_error"] = np.nan
    df["ra_pmra_corr"] = 0.1
    path = tmp_path / "pm.csv"
    df.to_csv(path, index=False)
    return path


def _fast(config: MixtureConfig, steps: int = 300) -> MixtureConfig:
    config.nsteps, config.burnin, config.thin, config.nwalkers, config.seed = steps, 100, 5, 30, 3
    return config


def test_guess_columns_prefers_values_and_skips_correlations() -> None:
    names = ["ra_pmra_corr", "pmra", "pmra_error", "pmdec", "pmdec_error", "pmra_pmdec_corr"]
    assert guess_vpd_columns(names) == {
        "x": "pmra", "err_x": "pmra_error", "y": "pmdec", "err_y": "pmdec_error",
    }  # fmt: skip
    gaiahub = ["hst_gaia_pmra_wmean_corr", "hst_gaia_pmra_wmean_corr_error"]
    assert guess_vpd_columns(gaiahub)["err_x"] == "hst_gaia_pmra_wmean_corr_error"


def test_data_page_guesses_columns_and_skips_incomplete_rows(qtbot, pm_catalog: Path) -> None:
    page = VpdDataPage()
    qtbot.addWidget(page)
    with qtbot.waitSignal(page.ready_changed, timeout=TIMEOUT):
        page.catalog.open_file(str(pm_catalog))
    assert page.columns() == COLUMNS
    data = page.data()
    assert data is not None and data.shape == (595, 4)
    assert any("5 selected stars" in i.message for i in page.issues_list())
    page.update_preview()
    assert page.canvas.figure.axes


def test_model_page_suggests_edits_and_validates(qtbot, pm_catalog: Path) -> None:
    page = ModelPage()
    qtbot.addWidget(page)
    data = pd.read_csv(pm_catalog).dropna().to_numpy()
    page.set_data(data)
    config = page.config()
    assert [c.name for c in config.components] == ["cluster", "field"]
    assert config.components[0].mu_x[0] < 1 < config.components[0].mu_x[1]
    assert _cell(page.table, 1, 11).text() == "rest"

    page.add_component()
    assert page.config().ncomp == 3
    _cell(page.table, 0, FIX_RHO_COLUMN).setCheckState(Qt.CheckState.Checked)
    assert page.config().components[0].fix_rho
    _cell(page.table, 0, 1).setText("abc")
    assert any("not a number" in i.message for i in page.issues_list())
    page.table.selectRow(2)
    page.remove_selected()
    assert page.config().ncomp == 2

    walkers = page.sampler_form.editors["nwalkers"]
    assert isinstance(walkers, QSpinBox)
    walkers.setValue(10)
    assert any(i.field == "nwalkers" for i in page.issues_list())


def test_whole_proper_motion_workflow(qtbot, tmp_path: Path, pm_catalog: Path) -> None:
    window = MainWindow(settings=QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(window)
    window.workflows.setCurrentIndex(1)
    panel = window.kinematics
    with qtbot.waitSignal(panel.data_page.ready_changed, timeout=TIMEOUT):
        panel.data_page.catalog.open_file(str(pm_catalog))
    panel.go_to_step(1)
    form = panel.model_page.sampler_form
    for name, value in (("nsteps", 300), ("burnin", 100), ("thin", 5), ("nwalkers", 30)):
        editor = form.editors[name]
        assert isinstance(editor, QSpinBox)
        editor.setValue(value)
    seed = form.editors["seed"]
    assert isinstance(seed, QLineEdit)
    seed.setText("3")

    panel.go_to_step(RUN)
    run = panel.run_page
    assert run.start_button.isEnabled(), run.issues.text()
    with qtbot.waitSignal(run.result_ready, timeout=120_000):
        run.start()
    assert panel.pages.currentIndex() == RESULTS
    results = panel.results_page
    qtbot.waitUntil(lambda: results.summary() is not None, timeout=60_000)

    summary_table = results.summary()
    assert summary_table is not None
    summary = summary_table.set_index(["component", "parameter"])
    assert summary.loc[("cluster", "mu_x"), "median"] == pytest.approx(1.0, abs=0.05)
    memberships = results.memberships()
    assert memberships is not None
    assert list(memberships.columns) == ["membership_cluster", "membership_field"]
    assert np.allclose(memberships.sum(axis=1), 1.0)

    assert "Autocorrelation time" in results.status.text()
    latex = results.export_table(tmp_path / "parameters.tex").read_text()
    assert latex.startswith(r"\begin{tabular}") and "cluster & field" in latex
    assert len(pd.read_csv(results.export_table(tmp_path / "parameters.csv"))) == 12
    catalog = results.export_catalog(tmp_path / "members.csv")
    assert "membership_cluster" in pd.read_csv(catalog).columns
    results.tabs.setCurrentIndex(3)  # the vector point diagram
    results.layers["contours"].setChecked(True)
    results.layers["marginals"].setChecked(False)
    vpd_axes = results.canvases["Vector point diagram"].figure.axes
    assert len(vpd_axes) == 2 and vpd_axes[0].patches  # diagram + color bar, with contours
    files = results.export_figures(tmp_path, "png")
    assert len(files) == 4 and all(f.stat().st_size > 0 for f in files)
    chain = results.export_chain(tmp_path / "chain.h5")

    # a saved chain reloads into the results without running again
    with qtbot.waitSignal(run.result_ready, timeout=TIMEOUT):
        run.load(str(chain))

    # the session keeps catalog, columns and model
    assert window._write_session(tmp_path / "pm")
    reloaded = Session.load(tmp_path / "pm.mgcs.json")
    assert reloaded.mixture.columns == COLUMNS and reloaded.mixture.ncomp == 2
    assert reloaded.kinematics.path == str(pm_catalog)
    window.close()


def test_run_can_be_stopped_keeping_the_chain(qtbot, pm_catalog: Path) -> None:
    page = McmcRunPage()
    qtbot.addWidget(page)
    data = pd.read_csv(pm_catalog).dropna()[COLUMNS.as_list()].to_numpy()
    config = _fast(
        MixtureConfig(
            columns=COLUMNS,
            components=[
                ComponentPrior("cluster", (0, 2), (1, 3), (0, 1), (0, 1)),
                ComponentPrior("field", (-3, 1), (-2, 2), (0.5, 3), (0.5, 3)),
            ],
        ),
        steps=100_000,
    )
    page.set_inputs(data, config)
    results: list[MixtureRun] = []
    page.result_ready.connect(results.append)
    page.start()
    qtbot.waitUntil(lambda: page.progress.value() > 0, timeout=TIMEOUT)
    page.stop()
    qtbot.waitUntil(lambda: bool(results), timeout=60_000)
    assert results[0].stopped and 0 < results[0].chain.shape[0] < 100_000


def test_trace_redraw_keeps_the_model_of_the_run(qtbot, pm_catalog: Path) -> None:
    """A redraw after the model changes shows the chain with the components it was run with."""
    page = McmcRunPage()
    qtbot.addWidget(page)
    data = pd.read_csv(pm_catalog).dropna()[COLUMNS.as_list()].to_numpy()
    cluster = ComponentPrior("cluster", (0, 2), (1, 3), (0, 1), (0, 1))
    field = ComponentPrior("field", (-3, 1), (-2, 2), (0.5, 3), (0.5, 3))
    page.set_inputs(data, _fast(MixtureConfig(columns=COLUMNS, components=[cluster, field])))
    with qtbot.waitSignal(page.result_ready, timeout=120_000):
        page.start()
    extra = ComponentPrior("halo", (-5, 5), (-5, 5), (1, 5), (1, 5))
    page.set_inputs(data, MixtureConfig(columns=COLUMNS, components=[cluster, field, extra]))
    page.refresh_plots()  # e.g. a change of theme
    legend = page.canvas.figure.axes[0].get_legend()
    assert legend is not None
    assert [t.get_text() for t in legend.get_texts()] == ["cluster", "field"]


def test_exported_kinematics_script_runs(tmp_path: Path, pm_catalog: Path) -> None:
    config = _fast(MixtureConfig(columns=COLUMNS))
    config.components = [
        ComponentPrior("cluster", (0, 2), (1, 3), (0, 1), (0, 1)),
        ComponentPrior("field", (-3, 1), (-2, 2), (0.5, 3), (0.5, 3)),
    ]
    session = Session(kinematics=CatalogSource(path=str(pm_catalog)), mixture=config)
    output = tmp_path / "out.csv"
    script = tmp_path / "vpd.py"
    script.write_text(kinematics_script(session, str(output)), encoding="utf-8")
    runpy.run_path(str(script), run_name="__main__")
    result = pd.read_csv(output)
    assert len(result) == 595
    assert np.allclose(result["membership_cluster"] + result["membership_field"], 1.0)
