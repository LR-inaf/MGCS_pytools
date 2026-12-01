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

from mgcs_pytools.mcmc.config import mixture_reference_rst
from mgcs_pytools.statistical_membership.config import parameter_reference_rst


class ParameterReference(SphinxDirective):
    """Parse the generated reStructuredText in place."""

    def generate(self) -> str:
        return parameter_reference_rst()

    def run(self) -> list[nodes.Node]:
        container = nodes.section()
        container.document = self.state.document
        lines = StringList(self.generate().splitlines(), source="mgcs-parameters")
        self.state.nested_parse(lines, self.content_offset, container, match_titles=True)
        return list(container.children)


class MixtureReference(ParameterReference):
    """Reference of the Gaussian mixture settings."""

    def generate(self) -> str:
        return mixture_reference_rst()


def setup(app: Any) -> dict[str, Any]:
    app.add_directive("mgcs-parameter-reference", ParameterReference)
    app.add_directive("mgcs-mixture-reference", MixtureReference)
    return {"version": "1.0", "parallel_read_safe": True}
