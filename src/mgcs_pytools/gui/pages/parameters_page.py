"""Step 2 of the photometric workflow: extinction, spatial regions and decontamination."""

from __future__ import annotations

import copy
import html
from dataclasses import fields, replace

import pandas as pd
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from mgcs_pytools.statistical_membership.config import (
    PhotometricConfig,
    ReddeningParams,
    ValidationIssue,
)
from mgcs_pytools.statistical_membership.coordinates import footprint_area
from mgcs_pytools.statistical_membership.extinction import PRESETS

from .. import help as gui_help
from ..widgets.config_form import ConfigForm, format_number

CUSTOM_PRESET = "Custom value"
ROI_FIELDS = ("reddening.to_mag", "reddening.to_color", "reddening.roi")
"""Fields edited in the region-of-interest step, not here."""


class ParametersPage(QWidget):
    """Edit the pipeline parameters, with tooltips, documentation links and validation.

    Signals
    -------
    changed()
        Emitted when a value is edited.
    """

    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._config = PhotometricConfig.recommended()
        self._parallel: pd.DataFrame | None = None
        self.forms: list[ConfigForm] = []
        content = QWidget()
        column = QVBoxLayout(content)
        column.addWidget(self._extinction_box())
        column.addWidget(self._regions_box())
        column.addWidget(self._decontamination_box())
        column.addWidget(self._reddening_box())
        column.addStretch(1)
        scroll = QScrollArea(widgetResizable=True)
        scroll.setWidget(content)

        self.issues = QLabel(wordWrap=True, textFormat=Qt.TextFormat.RichText)
        self.reset_button = QPushButton("Restore recommended values")
        self.reset_button.setToolTip(
            "Reset the parameters of this page to the recommended values (catalog columns, "
            "turn-off and region of interest are kept)."
        )
        self.reset_button.clicked.connect(self.restore_defaults)
        bottom = QHBoxLayout()
        bottom.addWidget(self.issues, stretch=1)
        bottom.addWidget(self.reset_button, alignment=Qt.AlignmentFlag.AlignTop)
        layout = QVBoxLayout(self)
        layout.addWidget(scroll, stretch=1)
        layout.addLayout(bottom)
        for form in self.forms:
            form.changed.connect(self._on_changed)
        self.set_config(self._config)

    # ------------------------------------------------------------------ layout
    def _form(self, cls: type, names: tuple[str, ...], prefix: str = "") -> ConfigForm:
        form = ConfigForm(cls, names, prefix, lambda a: gui_help.open_documentation(self, a))
        self.forms.append(form)
        return form

    def _extinction_box(self) -> QGroupBox:
        box = QGroupBox("Extinction")
        box.setToolTip(
            "Extinction ratios of the two bands. They set the direction of the reddening "
            "vector: what matters most is their ratio."
        )
        self.extinction_form = self._form(ReddeningParams, ("rband1", "rband2"), "reddening.")
        self.preset_combos: dict[str, QComboBox] = {}
        presets = QFormLayout()
        for name, band in (("rband1", "band 1"), ("rband2", "band 2")):
            combo = QComboBox()
            combo.addItem(CUSTOM_PRESET, None)
            for preset in PRESETS:
                combo.addItem(preset.label, preset.ratio)
                combo.setItemData(combo.count() - 1, preset.source, Qt.ItemDataRole.ToolTipRole)
            combo.setToolTip(
                f"Fill A({band})/A(V) with the value of an HST filter (R_V = 3.1, turn-off "
                "stars). The values depend on the stellar spectrum by a few percent."
            )
            combo.activated.connect(lambda _=0, n=name, c=combo: self._apply_preset(n, c))
            self._editor(self.extinction_form, name).textEdited.connect(self._sync_presets)
            self.preset_combos[name] = combo
            presets.addRow(f"Filter of {band}:", combo)
        layout = QVBoxLayout(box)
        layout.addLayout(presets)
        layout.addWidget(self.extinction_form)
        return box

    def _regions_box(self) -> QGroupBox:
        box = QGroupBox("Field area and spatial regions")
        box.setToolTip(
            "The target is divided in concentric regions, each containing the expected "
            "number of field stars."
        )
        self.computed_field = QLabel(wordWrap=True)
        self.regions_form = self._form(PhotometricConfig, ("parallel_fov", "minstars"))
        self.footprint_button = QPushButton("Estimate from the parallel-field stars")
        self.footprint_button.setToolTip(
            "Area of the convex hull of the parallel-field stars. Prefer the nominal area of "
            "the detector when known (e.g. 0.00205 deg^2 for a 162 x 162 arcsec field)."
        )
        self.footprint_button.clicked.connect(self.estimate_parallel_fov)
        self.footprint_status = QLabel()
        self.footprint_button.setEnabled(False)
        meta = {f.name: f.metadata for f in fields(PhotometricConfig)}["center"]
        self.center_edits = (QLineEdit(), QLineEdit())
        center = QHBoxLayout()
        for edit, axis in zip(self.center_edits, ("X / RA", "Y / Dec")):
            edit.setPlaceholderText(f"{axis}: catalog center")
            edit.setToolTip(meta["help"])
            edit.textEdited.connect(self._on_changed)
            center.addWidget(edit)
        extra = QFormLayout()
        estimate = QHBoxLayout()
        estimate.addWidget(self.footprint_button)
        estimate.addWidget(self.footprint_status, stretch=1)
        extra.addRow("", estimate)
        center_label = QLabel(meta["label"] + ":")
        center_label.setToolTip(meta["help"])
        extra.addRow(center_label, center)
        self._regions_extra = extra
        self._center_label = center_label
        self._estimate_row = estimate
        layout = QVBoxLayout(box)
        layout.addWidget(self.computed_field)
        layout.addWidget(self.regions_form)
        layout.addLayout(extra)
        return box

    def _decontamination_box(self) -> QGroupBox:
        box = QGroupBox("Decontamination")
        box.setToolTip(
            "The CMD is divided in Voronoi cells; in each cell the expected number of field "
            "stars is subtracted from the target."
        )
        self.grid_form = self._form(
            PhotometricConfig,
            (
                "min_star_per_cell",
                "which_voronoi",
                "do_dilation",
                "max_merge_area_ratio",
                "grid_realizations",
                "membership_method",
                "membership_iter",
                "seed",
            ),
        )
        layout = QVBoxLayout(box)
        layout.addWidget(self.grid_form)
        return box

    def _reddening_box(self) -> QGroupBox:
        box = QGroupBox("Differential reddening and iterations")
        box.setToolTip(
            "Each star is corrected with the median offset from the fiducial line of its "
            "nearest reference stars (likely members in the region of interest)."
        )
        self.reference_form = self._form(PhotometricConfig, ("member_threshold", "max_iter"))
        self.dr_form = self._form(
            ReddeningParams, ("nref", "ord_step", "threshold_mode", "threshold_sigma"), "reddening."
        )
        layout = QVBoxLayout(box)
        layout.addWidget(self.dr_form)
        layout.addWidget(self.reference_form)
        return box

    @staticmethod
    def _editor(form: ConfigForm, name: str) -> QLineEdit:
        editor = form.editors[name]
        assert isinstance(editor, QLineEdit)
        return editor

    # ------------------------------------------------------------------ presets
    def _apply_preset(self, name: str, combo: QComboBox) -> None:
        ratio = combo.currentData()
        if ratio is None:
            return
        self._editor(self.extinction_form, name).setText(format_number(ratio))
        self._on_changed()

    def _sync_presets(self) -> None:
        """Show the preset matching the typed values (or "Custom value")."""
        for name, combo in self.preset_combos.items():
            text = self._editor(self.extinction_form, name).text()
            index = combo.currentIndex()
            if combo.currentData() is None or format_number(combo.currentData()) != text:
                matches = [
                    i for i in range(1, combo.count()) if format_number(combo.itemData(i)) == text
                ]
                index = matches[0] if matches else 0
            combo.setCurrentIndex(index)

    # ------------------------------------------------------------------ values
    def set_config(self, config: PhotometricConfig) -> None:
        """Show the values of ``config``."""
        self._config = copy.deepcopy(config)
        if config.field_selection.is_spatial:  # from step 1: not copied to the hidden inputs
            config = replace(config, parallel_fov=None, center=None)
        for form in (self.extinction_form, self.dr_form):
            form.set_values(config.reddening)
        for form in (self.regions_form, self.grid_form, self.reference_form):
            form.set_values(config)
        center = config.center or (None, None)
        for edit, value in zip(self.center_edits, center):
            edit.setText(format_number(value))
        self._sync_presets()
        self._update_state()

    def update_config(self, config: PhotometricConfig) -> list[ValidationIssue]:
        """Write the edited values into ``config``; return the unparsable values.

        With field stars selected by position, the field area and the center belong to
        step 1 and are left as they are.
        """
        step1 = config.parallel_fov, config.center
        issues = []
        for form in (self.extinction_form, self.dr_form):
            issues += form.apply_to(config.reddening)
        for form in (self.regions_form, self.grid_form, self.reference_form):
            issues += form.apply_to(config)
        try:
            config.center = self._center()
        except ValueError as exc:
            issues.append(ValidationIssue("center", str(exc)))
        if config.field_selection.is_spatial:
            config.parallel_fov, config.center = step1
            issues = [i for i in issues if i.field not in ("parallel_fov", "center")]
        return issues

    def _center(self) -> tuple[float, float] | None:
        texts = [edit.text().strip() for edit in self.center_edits]
        if not any(texts):
            return None
        if not all(texts):
            raise ValueError("Give both coordinates of the cluster center, or none.")
        try:
            return float(texts[0]), float(texts[1])
        except ValueError:
            raise ValueError("The cluster center coordinates must be numbers.") from None

    def restore_defaults(self) -> None:
        """Recommended values for the parameters of this page."""
        current = self.config()
        recommended = PhotometricConfig.recommended(
            columns=current.columns,
            coordinate_frame=current.coordinate_frame,
            coordinate_scale=current.coordinate_scale,
            field_selection=current.field_selection,
        )
        if current.field_selection.is_spatial:
            recommended.parallel_fov, recommended.center = current.parallel_fov, current.center
        recommended.reddening.to_mag = current.reddening.to_mag
        recommended.reddening.to_color = current.reddening.to_color
        recommended.reddening.roi = current.reddening.roi
        self.set_config(recommended)
        self.changed.emit()

    def config(self) -> PhotometricConfig:
        """Copy of the last configuration shown, updated with the edited values."""
        config = copy.deepcopy(self._config)
        self.update_config(config)
        return config

    def issues_list(self) -> list[ValidationIssue]:
        """Problems of the parameters of this page."""
        config = copy.deepcopy(self._config)
        issues = self.update_config(config)
        parsed = {issue.field for issue in issues}
        issues += [
            issue
            for issue in config.validate()
            if issue.field not in ROI_FIELDS and issue.field not in parsed
        ]
        return issues

    # ------------------------------------------------------------------ parallel field
    def set_context(self, parallel: pd.DataFrame | None, config: PhotometricConfig) -> None:
        """Settings of the other steps (columns, coordinates, field selection, turn-off and
        ROI) and the field stars, used by the validation and by the area estimate."""
        self._parallel = parallel
        self._config.columns = copy.deepcopy(config.columns)
        self._config.coordinate_frame = config.coordinate_frame
        self._config.coordinate_scale = config.coordinate_scale
        self._config.field_selection = copy.deepcopy(config.field_selection)
        if config.field_selection.is_spatial:
            self._config.parallel_fov, self._config.center = config.parallel_fov, config.center
        for name in ("to_mag", "to_color", "roi"):
            setattr(self._config.reddening, name, copy.deepcopy(getattr(config.reddening, name)))
        self.footprint_button.setEnabled(parallel is not None)
        self._update_state()

    def estimate_parallel_fov(self) -> None:
        """Fill the parallel field area with the convex hull of its stars."""
        if self._parallel is None:
            return
        c = self._config
        try:
            area = footprint_area(
                self._parallel[c.columns.ra].to_numpy(dtype=float),
                self._parallel[c.columns.dec].to_numpy(dtype=float),
                c.coordinate_frame,
                c.coordinate_scale,
            )
        except (KeyError, ValueError) as exc:
            self.footprint_status.setText(f"Cannot estimate the area: {exc}")
            return
        self._editor(self.regions_form, "parallel_fov").setText(f"{area:.6g}")
        side = area**0.5 * 3600
        self.footprint_status.setText(f"Convex hull: {area:.6g} deg^2 (~{side:.0f} arcsec side).")
        self._on_changed()

    def _show_field_area(self, config: PhotometricConfig) -> None:
        """Hide the inputs that step 1 computes for field stars selected by position."""
        spatial = config.field_selection.is_spatial
        self.regions_form.set_visible("parallel_fov", not spatial)
        self._regions_extra.setRowVisible(self._estimate_row, not spatial)
        self._regions_extra.setRowVisible(self._center_label, not spatial)
        self.computed_field.setVisible(spatial)
        if spatial and config.parallel_fov is not None and config.center is not None:
            self.computed_field.setText(
                f"Field area: {config.parallel_fov:.4g} deg^2, cluster center: "
                f"({config.center[0]:.6f}, {config.center[1]:.6f}). Both come from the "
                "regions chosen in step 1."
            )

    # ------------------------------------------------------------------ state
    def _on_changed(self) -> None:
        self._update_state()
        self.changed.emit()

    def _update_state(self) -> None:
        config = self.config()
        self._show_field_area(config)
        self.grid_form.set_enabled("membership_iter", config.membership_method == "montecarlo")
        dilation = config.which_voronoi == "dilation"
        self.grid_form.set_enabled("do_dilation", dilation)
        self.grid_form.set_enabled("max_merge_area_ratio", dilation and config.do_dilation)
        issues = self.issues_list()
        lines = [
            f"<span style='color:{'#c62828' if i.severity == 'error' else '#b36b00'}'>"
            f"• {html.escape(i.message)}</span>"
            for i in issues
        ]
        self.issues.setText(
            "<br>".join(lines)
            if lines
            else "<span style='color:#2e7d32'>✔ Parameters valid.</span>"
        )
