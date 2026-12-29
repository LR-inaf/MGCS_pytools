"""Consistency between the configuration metadata, the GUI help and the documentation."""

import re
from dataclasses import fields
from pathlib import Path

import pytest
from docutils.core import publish_doctree
from docutils.utils import SystemMessage

from mgcs_pytools.gui import help as gui_help
from mgcs_pytools.gui.kinematics.panel import STEP_ANCHORS as VPD_STEP_ANCHORS
from mgcs_pytools.gui.main_window import STEP_ANCHORS
from mgcs_pytools.mcmc.config import (
    MIXTURE_SECTIONS,
    MixtureConfig,
    VPDColumns,
    mixture_reference_rst,
)
from mgcs_pytools.statistical_membership.config import (
    PARAMETER_SECTIONS,
    ColumnMapping,
    FieldSelection,
    PhotometricConfig,
    ReddeningParams,
    parameter_reference_rst,
)

DOCS = Path(__file__).resolve().parents[1] / "docs" / "source"


def _documented_fields() -> list:
    return [
        f
        for cls in (ColumnMapping, ReddeningParams, FieldSelection, PhotometricConfig)
        for f in fields(cls)
        if f.metadata
    ]


def test_every_parameter_anchor_has_a_section() -> None:
    used = {f.metadata["anchor"] for f in _documented_fields()}
    assert used == set(PARAMETER_SECTIONS)


def test_parameter_reference_is_valid_rst_with_all_parameters() -> None:
    rst = parameter_reference_rst()
    for f in _documented_fields():
        assert f"**{f.metadata['label']}**" in rst
    for anchor in PARAMETER_SECTIONS:
        assert f".. _{anchor}:" in rst
    try:  # any docutils warning or error fails the test
        publish_doctree(rst, settings_overrides={"halt_level": 2, "report_level": 5})
    except SystemMessage as exc:
        pytest.fail(f"Invalid reStructuredText: {exc}")
    assert "GUI default: ``10``" in rst  # grid_realizations of PhotometricConfig.recommended


def test_gui_help_anchors_exist_in_the_user_guide() -> None:
    labels = set()
    for page in (DOCS / "gui").glob("*.rst"):
        labels |= set(re.findall(r"^\.\. _([\w-]+):", page.read_text(encoding="utf-8"), re.M))
    for anchor in STEP_ANCHORS + VPD_STEP_ANCHORS + tuple(gui_help.GUI_PAGES):
        assert anchor in labels, anchor
        html_page = gui_help.documentation_page(anchor)
        assert (DOCS / html_page.replace(".html", ".rst")).is_file(), html_page


def test_guide_images_exist() -> None:
    for page in (DOCS / "gui").glob("*.rst"):
        for image in re.findall(r"figure:: /(\S+)", page.read_text(encoding="utf-8")):
            assert (DOCS / image).is_file(), image


def test_mixture_reference_covers_every_setting() -> None:
    documented = [f for cls in (VPDColumns, MixtureConfig) for f in fields(cls) if f.metadata]
    assert {f.metadata["anchor"] for f in documented} == set(MIXTURE_SECTIONS)
    rst = mixture_reference_rst()
    for f in documented:
        assert f"**{f.metadata['label']}**" in rst
    for anchor in (*MIXTURE_SECTIONS, "mcmc-components"):
        assert f".. _{anchor}:" in rst
        assert gui_help.documentation_page(anchor) == "gui/parameter_reference.html"
    try:
        publish_doctree(rst, settings_overrides={"halt_level": 2, "report_level": 5})
    except SystemMessage as exc:
        pytest.fail(f"Invalid reStructuredText: {exc}")
