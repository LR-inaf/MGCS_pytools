"""Read-only Qt table model showing the first rows of a pandas DataFrame."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QPersistentModelIndex, Qt


class DataFrameModel(QAbstractTableModel):
    """Table model of a DataFrame preview (at most ``max_rows`` rows are shown).

    Parameters
    ----------
    df : pandas.DataFrame or None, optional
        Data to show.
    max_rows : int, optional
        Number of rows shown. Default is 200.
    """

    def __init__(self, df: pd.DataFrame | None = None, max_rows: int = 200) -> None:
        super().__init__()
        self.max_rows = max_rows
        self._df = pd.DataFrame()
        self.set_dataframe(df)

    def set_dataframe(self, df: pd.DataFrame | None) -> None:
        """Replace the data shown."""
        self.beginResetModel()
        self._df = pd.DataFrame() if df is None else df.head(self.max_rows)
        self.endResetModel()

    def rowCount(self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()) -> int:  # noqa: B008, N802
        """Number of rows shown."""
        return 0 if parent.isValid() else len(self._df)

    def columnCount(self, parent: QModelIndex | QPersistentModelIndex = QModelIndex()) -> int:  # noqa: B008, N802
        """Number of columns."""
        return 0 if parent.isValid() else self._df.shape[1]

    def data(
        self, index: QModelIndex | QPersistentModelIndex, role: int = Qt.ItemDataRole.DisplayRole
    ) -> Any:
        """Cell text (numbers with up to 6 significant digits)."""
        if role != Qt.ItemDataRole.DisplayRole or not index.isValid():
            return None
        value = self._df.iat[index.row(), index.column()]
        if isinstance(value, (float, np.floating)):
            return "" if np.isnan(value) else f"{value:.6g}"
        return str(value)

    def headerData(  # noqa: N802
        self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole
    ) -> Any:
        """Column names and original row indices."""
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            return str(self._df.columns[section])
        return str(self._df.index[section])
