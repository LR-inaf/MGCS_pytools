"""Data step: one tab for the target and one for the field, each with its own columns."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from golden_scenarios import make_catalogs
from PySide6.QtWidgets import QWidget

from mgcs_pytools.gui.pages.data_page import DataPage
from mgcs_pytools.gui.pages.parameters_page import ParametersPage
from mgcs_pytools.gui.session import CatalogSource, Session
from mgcs_pytools.statistical_membership import ColumnMapping, PhotometricConfig

TIMEOUT = 10_000
TARGET_ROLES = {
    "ra": "ra", "dec": "dec", "target_band1": "mag1", "target_band2": "mag2",
    "target_err1": "mag1_err", "target_err2": "mag2_err",
}  # fmt: skip


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path]:
    """Target in RA/Dec, field in pixels and with other column names."""
    target, field = make_catalogs(12345)
    pixels = pd.DataFrame(
        {
            "XPIX": (field["ra"] - field["ra"].min()) * 72_000,
            "YPIX": (field["dec"] - field["dec"].min()) * 72_000,
            "B": field["mag1"],
            "V": field["mag2"],
        }
    )
    target.drop(columns="is_member").to_csv(tmp_path / "target.csv", index=False)
    pixels.to_csv(tmp_path / "field.csv", index=False)
    return tmp_path / "target.csv", tmp_path / "field.csv"


@pytest.fixture
def page(qtbot, files: tuple[Path, Path]) -> DataPage:
    page = DataPage()
    qtbot.addWidget(page)
    page.target.open_file(str(files[0]))
    page.parallel.open_file(str(files[1]))
    for panel in (page.target, page.parallel):
        qtbot.waitUntil(lambda p=panel: p.selected() is not None, timeout=TIMEOUT)
    return page


def _choose(page: DataPage, roles: dict[str, str]) -> None:
    for role, column in roles.items():
        page.column_combos[role].setCurrentText(column)


def _tab_of(page: DataPage, widget: QWidget) -> int:
    tabs = [page.tabs.widget(i) for i in range(page.tabs.count())]
    return next(i for i, tab in enumerate(tabs) if tab is not None and tab.isAncestorOf(widget))


def test_each_tab_has_the_settings_of_its_catalog(page: DataPage) -> None:
    assert [page.tabs.tabText(i) for i in range(2)] == ["Target catalog", "Parallel field catalog"]
    target = [page.target, page.frame_combo, page.scale_spin]
    target += [page.column_combos[role] for role in TARGET_ROLES]
    field = [page.source_combo, page.parallel, page.field_frame_combo, page.field_scale_spin]
    field += [page.column_combos[r] for r in ("field_ra", "field_dec", "field_band1")]
    assert {_tab_of(page, w) for w in target} == {0}
    assert {_tab_of(page, w) for w in field} == {1}
    page.set_field_source("position")
    assert page.tabs.tabText(1) == "Field region"
    assert _tab_of(page, page.region_editor) == 1


def test_field_columns_come_from_the_field_catalog(page: DataPage) -> None:
    combo = page.column_combos["field_ra"]
    assert [combo.itemText(i) for i in range(1, combo.count())] == ["XPIX", "YPIX", "B", "V"]
    _choose(page, TARGET_ROLES)
    assert "Field X / RA column" in page.issues.text()
    _choose(page, {"field_ra": "XPIX", "field_dec": "YPIX", "field_band1": "B", "field_band2": "V"})
    assert page.is_ready(), page.issues.text()


def test_field_frame_and_scale_are_saved_in_the_session(qtbot, page: DataPage) -> None:
    session = Session()
    page.update_session(session)
    assert session.config.field_coordinate_frame is None  # the same as the target
    assert not page.field_scale_spin.isEnabled()

    page.field_frame_combo.setCurrentIndex(page.field_frame_combo.findData("detector"))
    assert page.field_scale_spin.isEnabled() and not page.scale_spin.isEnabled()
    page.field_scale_spin.setValue(0.05)
    _choose(page, {"field_ra": "XPIX", "field_dec": "YPIX"})
    page.update_session(session)
    config = session.config
    assert (config.field_coordinate_frame, config.field_coordinate_scale) == ("detector", 0.05)
    assert config.coordinate_frame == "sky"

    other = DataPage()
    qtbot.addWidget(other)
    other.load_session(Session.from_dict(session.to_dict()))
    restored = Session()
    other.update_session(restored)
    assert restored.config.field_coordinates() == ("XPIX", "YPIX", "detector", 0.05)


def test_old_sessions_show_the_columns_of_the_target(qtbot, files: tuple[Path, Path]) -> None:
    columns = ColumnMapping(**TARGET_ROLES, field_band1="mag1", field_band2="mag2")
    source = CatalogSource(path=str(files[0]))
    page = DataPage()
    qtbot.addWidget(page)
    page.load_session(
        Session(target=source, parallel=source, config=PhotometricConfig(columns=columns))
    )
    qtbot.waitUntil(page.is_ready, timeout=TIMEOUT)
    assert page.column_combos["field_ra"].currentText() == "ra"
    assert page.column_combos["field_dec"].currentText() == "dec"


def test_area_estimate_uses_the_coordinates_of_the_field(qtbot, files: tuple[Path, Path]) -> None:
    field = pd.read_csv(files[1])
    config = PhotometricConfig(
        columns=ColumnMapping(
            **TARGET_ROLES, field_band1="B", field_band2="V", field_ra="XPIX", field_dec="YPIX"
        ),
        field_coordinate_frame="detector",
        field_coordinate_scale=0.05,
    )
    page = ParametersPage()
    qtbot.addWidget(page)
    page.set_context(field, config)
    page.estimate_parallel_fov()
    # the hull of uniform stars is slightly smaller than their bounding box
    box = float(np.ptp(field["XPIX"]) * np.ptp(field["YPIX"])) * (0.05 / 3600) ** 2
    area = page.config().parallel_fov
    assert area is not None and 0.95 * box < area <= box
