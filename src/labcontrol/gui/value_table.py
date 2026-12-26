"""以表格檢視一個變數的數值；只在顯示時轉成文字，因此可以開啟很長的資料。"""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtWidgets import QLabel, QTableView, QVBoxLayout, QWidget

from labcontrol.analysis.workspace import Variable
from labcontrol.core.errors import visible
from labcontrol.gui.labels import Hint

MAX_COLUMNS = 1000
MAX_ROWS = 10_000_000  # 表格的高度以像素計算，更多時會超出 Qt 的範圍
_ROOT = QModelIndex()


class ValueModel(QAbstractTableModel):
    """時間序列的第一欄是時間，其後每個元素一欄；矩陣依原本的列與欄。"""

    def __init__(self) -> None:
        super().__init__()
        self._variable: Variable | None = None
        self._cells = np.empty((0, 0))

    def show(self, variable: Variable | None) -> None:
        self.beginResetModel()
        self._variable = variable
        if variable is None:
            self._cells = np.empty((0, 0))
        else:
            values = variable.values
            rows = 1 if values.ndim == 0 else len(values)
            columns = int(np.prod(values.shape[1:], dtype=int))
            self._cells = values.reshape(rows, columns)
        self.endResetModel()

    @property
    def _shift(self) -> int:
        """數值前面的欄數。"""
        return 1 if self._variable is not None and self._variable.time is not None else 0

    @property
    def hidden(self) -> tuple[int, int]:
        """沒有列出的列數與欄數。"""
        rows, columns = self._cells.shape
        return max(0, rows - MAX_ROWS), max(0, columns - MAX_COLUMNS)

    def rowCount(self, parent: QModelIndex = _ROOT) -> int:
        return 0 if parent.isValid() else min(len(self._cells), MAX_ROWS)

    def columnCount(self, parent: QModelIndex = _ROOT) -> int:
        if parent.isValid() or self._variable is None:
            return 0
        return min(self._cells.shape[1], MAX_COLUMNS) + self._shift

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid() or self._variable is None:
            return None
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        row, column = index.row(), index.column() - self._shift
        if column < 0:
            return _number(self._variable.time[row])
        value = self._cells[row, column].item()
        if self._variable.enum is not None:
            return visible(self._variable.enum.members[value])
        if isinstance(value, bool):
            return "真" if value else "假"
        if isinstance(value, complex):
            return f"{_number(value.real)}{value.imag:+.10g}j"
        return _number(value)

    def headerData(
        self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole
    ) -> Any:
        if role != Qt.ItemDataRole.DisplayRole or self._variable is None:
            return None
        if orientation is Qt.Orientation.Vertical:
            return str(section + 1)
        column = section - self._shift
        if column < 0:
            return "時間 (s)"
        shape = self._variable.shape if self._shift else self._variable.values.shape[1:]
        if not shape:
            return "值"
        return ",".join(str(k + 1) for k in np.unravel_index(column, shape))


class ValueTable(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.title = QLabel()
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.model = ValueModel()
        self.view = QTableView()
        self.view.setModel(self.model)
        self.view.verticalHeader().setDefaultSectionSize(24)
        self.view.horizontalHeader().setDefaultSectionSize(130)
        self.note = Hint()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.title)
        layout.addWidget(self.view, 1)
        layout.addWidget(self.note)
        self.show_variable(None)

    def show_variable(self, variable: Variable | None, others: int = 0) -> None:
        """``others`` 是同時選取、但沒有顯示的變數個數。"""
        self.model.show(variable)
        if variable is None:
            self.title.setText("在左側選取要檢視的變數")
            self.note.show_text("")
            return
        unit = "" if variable.unit is None else f"，單位 {variable.unit}"
        self.title.setText(visible(f"{variable.name}：{variable.describe()}{unit}"))
        rows, columns = self.model.hidden
        notes = ["最多顯示 10 位有效數字"]
        if others:
            notes.append(f"只顯示第一個選取的變數，另有 {others} 個")
        if rows or columns:
            notes.append(f"資料太多，沒有列出最後 {rows} 列與 {columns} 欄")
        self.note.show_text("；".join(notes))


def _number(value: float) -> str:
    return f"{value:.10g}"
