"""Sphinx directive ``.. mgcs-parameter-reference::``.

Inserts the parameter reference generated from the metadata of
:class:`mgcs_pytools.statistical_membership.PhotometricConfig`, so that the documentation
always matches the GUI tooltips.
"""

from __future__ import annotations

from typing import Any

from docutils import nodes
from docutils.statemachine import StringList
from sphinx.util.docutils import SphinxDirective

from mgcs_pytools.statistical_membership.config import parameter_reference_rst


class ParameterReference(SphinxDirective):
    """Parse the generated reStructuredText in place."""

    def run(self) -> list[nodes.Node]:
        container = nodes.section()
        container.document = self.state.document
        lines = StringList(parameter_reference_rst().splitlines(), source="mgcs-parameters")
        self.state.nested_parse(lines, self.content_offset, container, match_titles=True)
        return list(container.children)


def setup(app: Any) -> dict[str, Any]:
    app.add_directive("mgcs-parameter-reference", ParameterReference)
    return {"version": "1.0", "parallel_read_safe": True}
