"""Step 2 of the proper-motion workflow: mixture components, priors and sampler settings."""

from __future__ import annotations

import copy
import html
from typing import Any

import matplotlib as mpl
from matplotlib.patches import Rectangle
from numpy.typing import NDArray
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mgcs_pytools.mcmc.config import ComponentPrior, MixtureConfig, suggest_components
from mgcs_pytools.plotting._figure import foreground
from mgcs_pytools.statistical_membership.config import ValidationIssue

from .. import help as gui_help
from ..widgets.config_form import ConfigForm, format_number
from ..widgets.mpl_canvas import MplCanvas
from .data_page import robust_limits

RANGE_COLUMNS = (
    ("mu_x", "mean x"),
    ("mu_y", "mean y"),
    ("sigma_x", "dispersion x"),
    ("sigma_y", "dispersion y"),
    ("rho", "correlation"),
    ("fraction", "fraction"),
)
HEADERS = ["Name"]
for _, label in RANGE_COLUMNS:
    HEADERS += [f"{label} min", f"{label} max"]
HEADERS += ["ρ = 0", "Isotropic"]
FIX_RHO_COLUMN, ISOTROPIC_COLUMN = len(HEADERS) - 2, len(HEADERS) - 1
HEADER_TIPS = {
    "Name": "Name of the component, used in the plots and in the exported columns.",
    "mean": "Uniform prior range of the mean of the component.",
    "dispersion": "Uniform prior range of the intrinsic dispersion (errors excluded).",
    "correlation": "Uniform prior range of the correlation coefficient, within [-1, 1].",
    "fraction": "Uniform prior range of the fraction of stars in the component. The last "
    "component takes the rest.",
    "ρ = 0": "Fix the correlation coefficient to 0.",
    "Isotropic": "Use the same dispersion along x and y.",
}
SAMPLER_FIELDS = ("nwalkers", "nsteps", "burnin", "thin", "moves", "seed")


def component_color(index: int) -> Any:
    """Color of a component in every plot (the ``Set1`` palette)."""
    return mpl.colormaps["Set1"](index % 9)


def _color_icon(index: int) -> QIcon:
    pixmap = QPixmap(12, 12)
    pixmap.fill(QColor.fromRgbF(*component_color(index)))
    return QIcon(pixmap)


class ModelPage(QWidget):
    """Define the mixture components and the sampler.

    Signals
    -------
    changed()
        Emitted when a value is edited.
    """

    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._config = MixtureConfig()
        self._data: NDArray | None = None
        self._updating = False
        self._preview_timer = QTimer(self, singleShot=True, interval=300)
        self._preview_timer.timeout.connect(self.update_preview)
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        self.table = QTableWidget(0, len(HEADERS))
        self.table.setHorizontalHeaderLabels(HEADERS)
        for column, name in enumerate(HEADERS):
            tip = next((t for k, t in HEADER_TIPS.items() if name.startswith(k)), "")
            item = self.table.horizontalHeaderItem(column)
            if item is not None:
                item.setToolTip(tip)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.itemChanged.connect(self._on_edited)
        self.add_button = QPushButton("Add component")
        self.add_button.setToolTip("Add a broad component, e.g. a second field population.")
        self.add_button.clicked.connect(self.add_component)
        self.remove_button = QPushButton("Remove selected")
        self.remove_button.clicked.connect(self.remove_selected)
        self.suggest_count = QSpinBox(minimum=2, maximum=9, value=2)
        self.suggest_count.setPrefix("components: ")
        self.suggest_button = QPushButton("Suggest from the data")
        self.suggest_button.setToolTip(
            "Replace the components with priors guessed from the diagram: a compact cluster "
            "on the densest point and broad field components. Check them on the plot."
        )
        self.suggest_button.clicked.connect(lambda: self.suggest(self.suggest_count.value()))
        help_button = QPushButton("?")
        help_button.setFixedWidth(28)
        help_button.setToolTip("Open the documentation of the mixture model.")
        help_button.clicked.connect(lambda: gui_help.open_documentation(self, "mcmc-components"))
        buttons = QHBoxLayout()
        for widget in (
            self.add_button,
            self.remove_button,
            self.suggest_count,
            self.suggest_button,
        ):
            buttons.addWidget(widget)
        buttons.addStretch(1)
        buttons.addWidget(help_button)
        components = QGroupBox("Components (uniform priors)")
        box_layout = QVBoxLayout(components)
        box_layout.addWidget(self.table)
        box_layout.addLayout(buttons)

        self.sampler_form = ConfigForm(
            MixtureConfig, SAMPLER_FIELDS, "", lambda a: gui_help.open_documentation(self, a)
        )
        self.sampler_form.changed.connect(self._on_changed)
        sampler = QGroupBox("Sampler")
        QVBoxLayout(sampler).addWidget(self.sampler_form)
        self.issues = QLabel(wordWrap=True, textFormat=Qt.TextFormat.RichText)
        self.canvas = MplCanvas()

        left = QWidget()
        left_column = QVBoxLayout(left)
        left_column.addWidget(components, stretch=1)
        left_column.addWidget(sampler)
        left_column.addWidget(self.issues)
        splitter = QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(self.canvas)
        splitter.setSizes([800, 450])
        QHBoxLayout(self).addWidget(splitter)

    # ------------------------------------------------------------------ components
    def _fill_table(self, components: list[ComponentPrior]) -> None:
        self._updating = True
        self.table.setRowCount(len(components))
        for row, c in enumerate(components):
            name = QTableWidgetItem(c.name)
            name.setIcon(_color_icon(row))
            self.table.setItem(row, 0, name)
            for k, (attr, _) in enumerate(RANGE_COLUMNS):
                lo, hi = getattr(c, attr)
                for j, value in enumerate((lo, hi)):
                    item = QTableWidgetItem(format_number(value))
                    if attr == "fraction" and row == len(components) - 1:
                        item = QTableWidgetItem("rest")
                        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                        item.setToolTip("The last component takes the remaining fraction.")
                    self.table.setItem(row, 1 + 2 * k + j, item)
            for column, flag in ((FIX_RHO_COLUMN, c.fix_rho), (ISOTROPIC_COLUMN, c.isotropic)):
                item = QTableWidgetItem()
                item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
                item.setCheckState(Qt.CheckState.Checked if flag else Qt.CheckState.Unchecked)
                self.table.setItem(row, column, item)
        self._updating = False

    def components(self) -> tuple[list[ComponentPrior], list[ValidationIssue]]:
        """Components read from the table, and the cells that cannot be parsed."""
        components, issues = [], []
        for row in range(self.table.rowCount()):
            c = ComponentPrior(name=_text(self.table.item(row, 0)).strip())
            for k, (attr, label) in enumerate(RANGE_COLUMNS):
                if attr == "fraction" and row == self.table.rowCount() - 1:
                    continue
                try:
                    lo = float(_text(self.table.item(row, 1 + 2 * k)))
                    hi = float(_text(self.table.item(row, 2 + 2 * k)))
                except ValueError:
                    issues.append(
                        ValidationIssue(
                            "components", f"{c.name or row + 1}: the {label} range is not a number."
                        )
                    )
                    continue
                setattr(c, attr, (lo, hi))
            c.fix_rho = _checked(self.table.item(row, FIX_RHO_COLUMN))
            c.isotropic = _checked(self.table.item(row, ISOTROPIC_COLUMN))
            components.append(c)
        return components, issues

    def add_component(self) -> None:
        """Append a broad component (copy of the last one, renamed)."""
        components, _ = self.components()
        new = copy.deepcopy(components[-1]) if components else ComponentPrior()
        new.name = f"component {len(components) + 1}"
        if components:
            components[-1].fraction = (0.0, 1.0)
        self._fill_table([*components, new])
        self._on_changed()

    def remove_selected(self) -> None:
        """Remove the selected components."""
        rows = {index.row() for index in self.table.selectedIndexes()}
        components, _ = self.components()
        self._fill_table([c for i, c in enumerate(components) if i not in rows])
        self._on_changed()

    def suggest(self, ncomp: int = 2) -> None:
        """Replace the components with priors guessed from the data."""
        if self._data is None:
            return
        self._fill_table(suggest_components(self._data[:, 0], self._data[:, 1], ncomp))
        self._on_changed()

    # ------------------------------------------------------------------ values
    def set_data(self, data: NDArray | None) -> None:
        """Stars of the diagram (N, 4); suggests two components if none is defined."""
        self._data = data
        self.suggest_button.setEnabled(data is not None)
        if data is not None and self.table.rowCount() == 0:
            self.suggest(2)
        self._show_issues()
        self._preview_timer.start()

    def set_config(self, config: MixtureConfig) -> None:
        """Show the components and sampler settings of ``config``."""
        self._config = copy.deepcopy(config)
        self._fill_table(config.components)
        self.sampler_form.set_values(config)
        self._show_issues()
        self._preview_timer.start()

    def update_config(self, config: MixtureConfig) -> list[ValidationIssue]:
        """Write components and sampler settings into ``config``; return parsing problems."""
        components, issues = self.components()
        config.components = components
        issues += self.sampler_form.apply_to(config)
        return issues

    def config(self) -> MixtureConfig:
        """Copy of the configuration with the edited values."""
        config = copy.deepcopy(self._config)
        self.update_config(config)
        return config

    def issues_list(self) -> list[ValidationIssue]:
        """Problems of the model (columns are checked in the data step)."""
        config = copy.deepcopy(self._config)
        issues = self.update_config(config)
        return issues + [i for i in config.validate() if i.field != "columns"]

    # ------------------------------------------------------------------ events
    def _on_edited(self) -> None:
        if not self._updating:
            self._on_changed()

    def _on_changed(self) -> None:
        self._show_issues()
        self._preview_timer.start()
        self.changed.emit()

    def _show_issues(self) -> None:
        lines = [
            f"<span style='color:{'#c62828' if i.severity == 'error' else '#b36b00'}'>"
            f"• {html.escape(i.message)}</span>"
            for i in self.issues_list()
        ]
        config = self.config()
        ok = f"✔ {config.ncomp} components, {config.ndim} parameters."
        self.issues.setText(
            "<br>".join(lines) if lines else f"<span style='color:#2e7d32'>{ok}</span>"
        )

    # ------------------------------------------------------------------ preview
    def update_preview(self) -> None:
        """Diagram with the prior ranges of the component means."""
        fig = self.canvas.clear()
        ax = fig.subplots()
        if self._data is not None and len(self._data):
            x, y = self._data[:, 0], self._data[:, 1]
            ax.scatter(x, y, s=4, lw=0, alpha=0.5, color=foreground())
            ax.set(xlim=robust_limits(x), ylim=robust_limits(y))
        components, _ = self.components()
        for i, c in enumerate(components):
            (x0, x1), (y0, y1) = c.mu_x, c.mu_y
            color = component_color(i)
            ax.add_patch(
                Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color, lw=2, label=c.name)
            )
        if components:
            ax.legend(loc="upper right", title="prior of the mean")
        ax.set(aspect="equal", title="Prior ranges of the component means")
        self.canvas.draw()

    def refresh_plots(self) -> None:
        """Redraw after a change of theme."""
        self.update_preview()


def _text(item: QTableWidgetItem | None) -> str:
    return item.text() if item is not None else ""


def _checked(item: QTableWidgetItem | None) -> bool:
    return item is not None and item.checkState() == Qt.CheckState.Checked
