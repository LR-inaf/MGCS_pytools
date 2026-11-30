"""Help: offline documentation, citation and "about" information."""

from __future__ import annotations

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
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


def documentation_url(anchor: str | None = None) -> QUrl | None:
    """URL of the offline documentation (optionally at a section anchor), or None."""
    path = get_docs_path()
    if path is None:
        return None
    url = QUrl.fromLocalFile(str(path))
    if anchor:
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
    return QDesktopServices.openUrl(url)


def show_citation(parent: QWidget | None = None) -> None:
    """Show how to cite the software."""
    QMessageBox.information(parent, "How to cite", CITATION)


def show_about(parent: QWidget | None = None) -> None:
    """Show version and license."""
    QMessageBox.about(
        parent,
        "About MGCS_pytools",
        f"<b>MGCS_pytools {mgcs_pytools.__version__}</b><br>"
        "Membership and kinematic tools of the Missing Globular Cluster Survey.<br><br>"
        "MIT license.",
    )
