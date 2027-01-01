"""算式中每個名稱一列的表格，用來填寫係數、參數與初始值。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
)

from labcontrol.analysis.workspace import Variable
from labcontrol.apps.workbench import SettingsError
from labcontrol.core.errors import visible
from labcontrol.core.units import Temperature
from labcontrol.gui.variable_dialog import may_be_temperature, temperature_box

NAME = 0  # 名稱的欄


class EditTable(QTableWidget):
    """直接在格中填寫的表格。"""

    def __init__(self, titles: Sequence[str], height: int = 190) -> None:
        super().__init__(0, len(titles))
        self.setHorizontalHeaderLabels(titles)
        self.verticalHeader().hide()
        self.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.AllEditTriggers)
        self.setMinimumHeight(height)
        self.itemClicked.connect(self._edit_again)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)

    def _edit_again(self, item: QTableWidgetItem) -> None:
        """目前的格再按一次時，Qt 不會自動開始編輯。"""
        editable = item.flags() & Qt.ItemFlag.ItemIsEditable
        if editable and self.state() != QAbstractItemView.State.EditingState:
            self.editItem(item)


class EntryTable(EditTable):
    """第一欄是名稱、不能修改；內容改變時發出 ``edited``。"""

    edited = Signal()

    def __init__(self, titles: Sequence[str], widths: Sequence[int], height: int) -> None:
        super().__init__(titles, height)
        self.verticalHeader().setDefaultSectionSize(26)
        self.horizontalHeader().setStretchLastSection(True)
        for column, width in enumerate(widths):
            self.setColumnWidth(column, width)

    def put(self, row: int, column: int, text: str, *, editable: bool = False) -> None:
        item = QTableWidgetItem(text if editable else visible(text))
        flags = Qt.ItemFlag.ItemIsEnabled
        if editable:
            flags |= Qt.ItemFlag.ItemIsEditable | Qt.ItemFlag.ItemIsSelectable
        item.setFlags(flags)
        if text and not editable:  # 提示會被當成 HTML；名稱可能來自別人的檔案
            safe = visible(text).replace("&", "&amp;").replace("<", "&lt;")
            item.setToolTip(f"<span>{safe}</span>")
        self.setItem(row, column, item)


class TermTable(EditTable):
    """最後一欄是溫度的種類，需要時才顯示；``widths`` 是沒有顯示與顯示時各欄的寬度。"""

    def __init__(self, titles: Sequence[str], widths: Mapping[bool, Sequence[int]]) -> None:
        super().__init__(titles)
        self._widths = widths
        self._kind_shown: bool | None = None
        self.show_kind(False)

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


@dataclass(frozen=True)
class TypedRow:
    """表格中填過的內容。``source`` 是第幾種用途，或工作區變數的名稱；None 表示沒有選過。"""

    texts: Mapping[int, str] = field(default_factory=dict)
    source: int | str | None = None
    kind: Temperature | None = None


class SourceTable(TermTable):
    """每個名稱的數值直接輸入，或使用工作區中的變數 ``scalars``。

    ``uses`` 是直接輸入時的各種用途，以及它要填寫的欄；沒有選過時使用同名的變數，否則是第一種。
    ``remembered`` 是填過的內容，名稱暫時消失時仍保留。內容改變時發出 ``edited``。
    """

    edited = Signal()

    def __init__(
        self,
        titles: Sequence[str],
        widths: Mapping[bool, Sequence[int]],
        uses: Mapping[str, Sequence[int]],
        columns: tuple[int, int, int],
        scalars: Sequence[Variable],
        remembered: Mapping[str, TypedRow],
    ) -> None:
        """``columns`` 是來源、數值與單位的欄。"""
        self.remembered = dict(remembered)
        self._uses = uses
        self._source, self._value, self._unit = columns
        self._scalars = scalars
        super().__init__(titles, widths)
        self.itemChanged.connect(self._text_edited)

    @property
    def _typed_columns(self) -> list[int]:
        return sorted({column for columns in self._uses.values() for column in columns})

    def list_names(self, names: Sequence[str], fixed: Mapping[int, Sequence[str]] = {}) -> None:
        """重新列出各列；``fixed`` 是只顯示的欄。"""
        self.blockSignals(True)
        self.setRowCount(0)
        for i, name in enumerate(names):
            row = self.add_name(name)
            before = self.remembered.get(name, TypedRow())
            for column, texts in fixed.items():
                self.set_fixed(row, column, texts[i])
            source = QComboBox()
            for use, title in enumerate(self._uses):
                source.addItem(title, use)
            chosen = name if before.source is None else before.source
            if isinstance(chosen, int):
                source.setCurrentIndex(chosen)
            for variable in self._scalars:
                source.addItem(visible(variable.name), variable)
                if variable.name == chosen:
                    source.setCurrentIndex(source.count() - 1)
            source.currentIndexChanged.connect(partial(self._source_chosen, name))
            self.setCellWidget(row, self._source, source)
            kind = temperature_box(before.kind)
            kind.currentIndexChanged.connect(partial(self._kind_chosen, name))
            self.setCellWidget(row, self.columnCount() - 1, kind)
            self._fill_row(row)
        self.blockSignals(False)
        self._update_kinds()

    def _fill_row(self, row: int) -> None:
        """直接輸入時可以填寫；使用工作區的變數時只顯示它的內容。"""
        chosen = self.chosen(row)
        texts = self.remembered.get(self.names()[row], TypedRow()).texts
        used = tuple(self._uses.values())[chosen] if isinstance(chosen, int) else ()
        for column in self._typed_columns:
            if column in used:
                self.setItem(row, column, QTableWidgetItem(texts.get(column, "")))
            else:
                self.set_fixed(row, column, "")
        if isinstance(chosen, Variable):
            self.set_fixed(row, self._value, f"{float(chosen.values):.6g}")
            self.set_fixed(row, self._unit, visible(chosen.unit or ""))

    # --- 目前的內容 ---

    def chosen(self, row: int) -> int | Variable:
        """第幾種用途，或工作區的變數。"""
        return self.cellWidget(row, self._source).currentData()

    def text(self, row: int, column: int) -> str:
        return self.item(row, column).text().strip()

    def unit(self, row: int) -> tuple[str | None, Temperature | None]:
        """直接輸入的單位；可能是溫度或溫差而還沒有選擇時丟出錯誤。"""
        unit = self.text(row, self._unit) or None
        if not self._thermal(row):
            return unit, None
        kind = self.cellWidget(row, self.columnCount() - 1).currentData()
        if kind is None:
            raise SettingsError(
                f"「{self.names()[row]}」的單位「{unit}」可能是溫度或溫差", fix="選擇溫度的種類"
            )
        return unit, kind

    def _thermal(self, row: int) -> bool:
        typed = isinstance(self.chosen(row), int)
        return typed and may_be_temperature(self.text(row, self._unit) or None)

    # --- 修改 ---

    def _source_chosen(self, name: str, *_: object) -> None:
        row = self.names().index(name)
        chosen = self.chosen(row)
        self._remember(name, source=chosen if isinstance(chosen, int) else chosen.name)
        self.blockSignals(True)
        self._fill_row(row)
        self.blockSignals(False)
        self._changed()

    def _kind_chosen(self, name: str, *_: object) -> None:
        box = self.cellWidget(self.names().index(name), self.columnCount() - 1)
        self._remember(name, kind=box.currentData())
        self._changed()

    def _text_edited(self, item: QTableWidgetItem) -> None:
        name = self.names()[item.row()]
        texts = self.remembered.get(name, TypedRow()).texts
        # 填過就視為選過這種用途，之後工作區出現同名的變數時不會換掉。
        self._remember(
            name,
            source=self.chosen(item.row()),
            texts={**texts, item.column(): item.text()},
        )
        self._changed()

    def _remember(self, name: str, **changes: Any) -> None:
        self.remembered[name] = replace(self.remembered.get(name, TypedRow()), **changes)

    def _changed(self) -> None:
        self._update_kinds()
        self.edited.emit()

    def _update_kinds(self) -> None:
        """只有用到溫度的單位時，才需要指明種類。"""
        thermal = [self._thermal(row) for row in range(self.rowCount())]
        for row, needed in enumerate(thermal):
            self.cellWidget(row, self.columnCount() - 1).setEnabled(needed)
        self.show_kind(any(thermal))
