"""Help: offline documentation, citation and "about" information."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QMessageBox, QWidget

import mgcs_pytools
from mgcs_pytools.docs import get_docs_path

CITATION = (
    "If you use MGCS_pytools in a publication, please cite:\n\n"
    "• The Hubble Missing Globular Cluster Survey. II. Survey membership tools and "
    "kinematic analysis of NGC 6749, A&A 707, A258 (2026), doi:10.1051/0004-6361/202558333\n\n"
    "• The Missing Globular Cluster Survey: D. Massari et al. (2025), A&A, "
    "doi:10.1051/0004-6361/202554007"
)


ICON_SIZES = (16, 24, 32, 48, 64, 128, 256)
LOGO_DESCRIPTION = (
    "The logo shows a cluster and the field stars as two Gaussian components, drawn as a "
    "Voronoi tessellation colored by membership probability: the two ideas behind the "
    "CMD decontamination and the proper-motion analysis."
)


def logo_path() -> Path:
    """Path of the logo (SVG) installed with the package."""
    return Path(str(files("mgcs_pytools.gui") / "resources" / "logo.svg"))


def logo_pixmap(size: int) -> QPixmap:
    """The logo rendered as a square pixmap of ``size`` pixels."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    QSvgRenderer(str(logo_path())).render(painter, QRectF(0, 0, size, size))
    painter.end()
    return pixmap


def app_icon() -> QIcon:
    """Application icon, with the logo rendered at the usual icon sizes."""
    icon = QIcon()
    for size in ICON_SIZES:
        icon.addPixmap(logo_pixmap(size))
    return icon


GUI_PAGES = {
    "gui-guide": "gui/index.html",
    "gui-data": "gui/data.html",
    "gui-parameters": "gui/parameters.html",
    "gui-roi": "gui/roi.html",
    "gui-run": "gui/run.html",
    "gui-results": "gui/results.html",
    "gui-parameter-reference": "gui/parameter_reference.html",
    "gui-vpd-data": "gui/vpd_data.html",
    "gui-vpd-model": "gui/vpd_model.html",
    "gui-vpd-run": "gui/vpd_run.html",
    "gui-vpd-results": "gui/vpd_results.html",
}
"""Documentation page of each GUI anchor; ``param-*`` and ``mcmc-*`` anchors are in the
parameter reference."""


def documentation_page(anchor: str | None) -> str:
    """Page of the HTML documentation, relative to its root, holding ``anchor``."""
    if anchor is None:
        return "index.html"
    if anchor.startswith(("param-", "mcmc-")):
        return GUI_PAGES["gui-parameter-reference"]
    return GUI_PAGES.get(anchor, "index.html")


def documentation_url(anchor: str | None = None) -> QUrl | None:
    """URL of the offline documentation (optionally at a section anchor), or None."""
    path = get_docs_path()
    if path is None:
        return None
    page = path.parent / documentation_page(anchor)
    url = QUrl.fromLocalFile(str(page if page.is_file() else path))
    if anchor and page.is_file():
        url.setFragment(anchor)
    return url


def open_documentation(parent: QWidget | None = None, anchor: str | None = None) -> bool:
    """Open the offline documentation in the web browser.

    Returns
    -------
    bool
        True if the documentation was found and opened.
    """
    url = documentation_url(anchor)
    if url is None:
        QMessageBox.information(
            parent,
            "Documentation not found",
            "The offline documentation is not installed.\nBuild it with:  mgcs-docs --build",
        )
        return False
    if anchor is not None and not url.hasFragment():
        QMessageBox.information(
            parent,
            "Documentation out of date",
            "The installed documentation is older than this program and does not contain "
            "this page: the main page is opened instead.\n\n"
            "Rebuild it with:  mgcs-docs --build",
        )
    return QDesktopServices.openUrl(url)


def show_citation(parent: QWidget | None = None) -> None:
    """Show how to cite the software."""
    QMessageBox.information(parent, "How to cite", CITATION)


def show_about(parent: QWidget | None = None) -> None:
    """Show version and license."""
    box = QMessageBox(parent)
    box.setWindowTitle("About MGCS_pytools")
    box.setIconPixmap(logo_pixmap(96))
    box.setText(
        f"<b>MGCS_pytools {mgcs_pytools.__version__}</b><br>"
        "Membership and kinematic tools of the Missing Globular Cluster Survey.<br><br>"
        f"<small>{LOGO_DESCRIPTION}</small><br><br>MIT license."
    )
    box.exec()
