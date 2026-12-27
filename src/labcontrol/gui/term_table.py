"""算式中每個名稱一列的表格，用來填寫係數、參數與初始值。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTableWidget, QTableWidgetItem

NAME = 0  # 名稱的欄


class TermTable(QTableWidget):
    """最後一欄是溫度的種類，需要時才顯示；``widths`` 是沒有顯示與顯示時各欄的寬度。"""

    def __init__(self, titles: Sequence[str], widths: Mapping[bool, Sequence[int]]) -> None:
        super().__init__(0, len(titles))
        self.setHorizontalHeaderLabels(titles)
        self.verticalHeader().hide()
        self.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.AllEditTriggers)
        self.setMinimumHeight(190)
        self.itemClicked.connect(self._edit_again)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self._widths = widths
        self._kind_shown: bool | None = None
        self.show_kind(False)

    def _edit_again(self, item: QTableWidgetItem) -> None:
        """目前的格再按一次時，Qt 不會自動開始編輯。"""
        editable = item.flags() & Qt.ItemFlag.ItemIsEditable
        if editable and self.state() != QAbstractItemView.State.EditingState:
            self.editItem(item)

    def show_kind(self, shown: bool) -> None:
        if shown is self._kind_shown:  # 保留使用者調整過的寬度
            return
        self._kind_shown = shown
        self.setColumnHidden(self.columnCount() - 1, not shown)
        for column, width in enumerate(self._widths[shown]):
            if width:
                self.setColumnWidth(column, width)

    def add_name(self, name: str) -> int:
        """在最後加上一列，傳回它的位置；名稱不能修改。"""
        row = self.rowCount()
        self.insertRow(row)
        self.set_fixed(row, NAME, name)
        return row

    def set_fixed(self, row: int, column: int, text: str) -> None:
        """只顯示、不能修改的格。"""
        item = QTableWidgetItem(text)
        item.setFlags(Qt.ItemFlag.ItemIsEnabled if column == NAME else Qt.ItemFlag.NoItemFlags)
        self.setItem(row, column, item)

    def names(self) -> tuple[str, ...]:
        return tuple(self.item(row, NAME).text() for row in range(self.rowCount()))
