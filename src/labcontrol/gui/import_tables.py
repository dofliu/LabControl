"""匯入精靈的兩個表格：檔案的內容，以及要匯入的各欄。"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import Any

from PySide6.QtCore import QAbstractItemModel, QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHeaderView,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableView,
    QWidget,
)

from labcontrol.analysis.importing import Field, FieldKind
from labcontrol.analysis.textfile import Table, known_unit
from labcontrol.core.errors import visible
from labcontrol.core.units import Temperature, UnitError, is_temperature
from labcontrol.gui.display_base import themed_color
from labcontrol.gui.value_table import MAX_COLUMNS, MAX_ROWS

_ROOT = QModelIndex()
_Role = Qt.ItemDataRole
_SHOWN = 200  # 一格最多顯示的字數
_IMPORTABLE = (FieldKind.NUMBER, FieldKind.BOOLEAN, FieldKind.ENUM)
_TEMPERATURES = {None: "請選擇", Temperature.ABSOLUTE: "溫度", Temperature.DIFFERENCE: "溫差"}


def _problem_color() -> QColor:
    return themed_color("red", QGuiApplication.palette())


class PreviewModel(QAbstractTableModel):
    """檔案的原始文字；列的標題是檔案中的行號，有問題的行以紅字顯示。"""

    def __init__(self) -> None:
        super().__init__()
        self._table: Table | None = None
        self._bad: frozenset[int] = frozenset()

    def show(self, table: Table | None) -> None:
        self.beginResetModel()
        self._table, self._bad = table, frozenset()
        self.endResetModel()

    def mark(self, lines: Iterable[int]) -> None:
        self._bad = frozenset(lines)
        if self.rowCount():
            last = self.index(self.rowCount() - 1, self.columnCount() - 1)
            self.dataChanged.emit(self.index(0, 0), last, [_Role.ForegroundRole])

    def row_of(self, line: int) -> int:
        """這一行，沒有收入表格時是它之後的一列；沒有資料時是 -1。"""
        if self._table is None or not self.rowCount():
            return -1
        return min(bisect_left(self._table.lines, line), self.rowCount() - 1)

    def rowCount(self, parent: QModelIndex = _ROOT) -> int:
        if parent.isValid() or self._table is None:
            return 0
        return min(len(self._table.lines), MAX_ROWS)

    def columnCount(self, parent: QModelIndex = _ROOT) -> int:
        if parent.isValid() or self._table is None:
            return 0
        return min(len(self._table.columns), MAX_COLUMNS)

    def data(self, index: QModelIndex, role: int = _Role.DisplayRole) -> Any:
        if not index.isValid() or self._table is None:
            return None
        if role == _Role.DisplayRole:
            return visible(self._table.columns[index.column()].cells[index.row()][:_SHOWN])
        if role == _Role.ForegroundRole and self._table.lines[index.row()] in self._bad:
            return _problem_color()
        return None

    def headerData(
        self, section: int, orientation: Qt.Orientation, role: int = _Role.DisplayRole
    ) -> Any:
        if role != _Role.DisplayRole or self._table is None:
            return None
        if orientation is Qt.Orientation.Vertical:
            return str(self._table.lines[section])
        return visible(self._table.columns[section].title[:_SHOWN])


class FieldModel(QAbstractTableModel):
    """每個變數一列。時間欄不會成為變數，因此不能修改。"""

    edited = Signal()
    TITLES = ("匯入", "檔案中的標題", "變數名稱", "內容", "單位", "溫度的種類")
    USE, TITLE, NAME, KIND, UNIT, TEMPERATURE = range(6)

    def __init__(self) -> None:
        super().__init__()
        self.fields: tuple[Field, ...] = ()
        self._used: list[bool] = []
        self._time: int | None = None

    def show(
        self, fields: Sequence[Field], used: Sequence[bool] | None = None, time: int | None = None
    ) -> None:
        self.beginResetModel()
        self.fields = tuple(fields)
        self._used = [f.kind in _IMPORTABLE for f in fields] if used is None else list(used)
        self._time = time
        self.endResetModel()

    @property
    def used(self) -> tuple[bool, ...]:
        """使用者的勾選，不考慮時間欄。"""
        return tuple(self._used)

    @property
    def selected(self) -> tuple[Field, ...]:
        pairs = enumerate(zip(self.fields, self._used, strict=True))
        return tuple(f for i, (f, used) in pairs if used and i != self._time)

    def set_time(self, row: int | None) -> None:
        self._time = row
        self._changed(0, self.rowCount() - 1)

    def _changed(self, first: int, last: int) -> None:
        if first <= last:
            self.dataChanged.emit(self.index(first, 0), self.index(last, len(self.TITLES) - 1))

    def rowCount(self, parent: QModelIndex = _ROOT) -> int:
        return 0 if parent.isValid() else len(self.fields)

    def columnCount(self, parent: QModelIndex = _ROOT) -> int:
        return 0 if parent.isValid() else len(self.TITLES)

    def headerData(
        self, section: int, orientation: Qt.Orientation, role: int = _Role.DisplayRole
    ) -> Any:
        if role != _Role.DisplayRole:
            return None
        return self.TITLES[section] if orientation is Qt.Orientation.Horizontal else section + 1

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        flags = Qt.ItemFlag.ItemIsSelectable
        if index.row() == self._time:
            return flags
        flags |= Qt.ItemFlag.ItemIsEnabled
        field, column = self.fields[index.row()], index.column()
        if column == self.USE:
            return flags | Qt.ItemFlag.ItemIsUserCheckable
        if (
            column in (self.NAME, self.KIND)
            or (column == self.UNIT and field.kind is FieldKind.NUMBER)
            or (column == self.TEMPERATURE and thermal(field))
        ):
            return flags | Qt.ItemFlag.ItemIsEditable
        return flags

    def data(self, index: QModelIndex, role: int = _Role.DisplayRole) -> Any:
        if not index.isValid():
            return None
        row, column = index.row(), index.column()
        field, timed = self.fields[row], index.row() == self._time
        if role == _Role.CheckStateRole and column == self.USE and not timed:
            return Qt.CheckState.Checked if self._used[row] else Qt.CheckState.Unchecked
        if role == _Role.ForegroundRole and column == self.TEMPERATURE and not timed:
            return _problem_color() if self._used[row] and field.temperature is None else None
        if role not in (_Role.DisplayRole, _Role.EditRole):
            return None
        if timed and column not in (self.TITLE, self.UNIT):
            return "時間" if column == self.KIND else None
        match column:
            case self.TITLE:
                return visible(field.title[:_SHOWN])
            case self.NAME:
                return visible(field.name)
            case self.KIND:
                return field.kind if role == _Role.EditRole else field.kind.value
            case self.UNIT:
                return visible(field.unit or "")
            case self.TEMPERATURE if thermal(field) and not timed:
                return (
                    field.temperature
                    if role == _Role.EditRole
                    else _TEMPERATURES[field.temperature]
                )
        return None

    def choices(self, index: QModelIndex) -> dict[Any, str] | None:
        """以選單修改的格子有哪些選項；其他格子是 None。"""
        if index.column() == self.KIND:
            kinds = dict.fromkeys((*_IMPORTABLE, self.fields[index.row()].kind))
            return {kind: kind.value for kind in kinds}
        return _TEMPERATURES if index.column() == self.TEMPERATURE else None

    def setData(self, index: QModelIndex, value: Any, role: int = _Role.EditRole) -> bool:
        row, column = index.row(), index.column()
        old = field = self.fields[row]
        if role == _Role.CheckStateRole and column == self.USE:
            used = Qt.CheckState(value) == Qt.CheckState.Checked
            if used == self._used[row]:
                return False
            self._used[row] = used
        elif role == _Role.EditRole:
            match column:
                case self.NAME:
                    field = replace(old, name=value.strip())
                case self.KIND:
                    field = replace(old, kind=value)
                    if value is not FieldKind.NUMBER:
                        field = replace(field, unit=None, temperature=None)
                    self._used[row] = value in _IMPORTABLE
                case self.UNIT:
                    # 無法辨識的單位保留原文，由檢查指出問題。
                    text = value.strip()
                    field = replace(old, unit=(known_unit(text) or text) if text else None)
                    if not thermal(field):
                        field = replace(field, temperature=None)
                case self.TEMPERATURE:
                    field = replace(old, temperature=value)
            if field == old:
                return False
            self.fields = (*self.fields[:row], field, *self.fields[row + 1 :])
        else:
            return False
        self._changed(row, row)
        self.edited.emit()
        return True


def thermal(field: Field) -> bool:
    """須指明是溫度或溫差。"""
    try:
        return field.unit is not None and is_temperature(field.unit)
    except UnitError:
        return False


class _Choices(QStyledItemDelegate):
    """有固定選項的格子以選單修改，選擇後立即生效。"""

    def createEditor(
        self, parent: QWidget, option: QStyleOptionViewItem, index: QModelIndex
    ) -> QWidget:
        choices = index.model().choices(index)
        if choices is None:
            return super().createEditor(parent, option, index)
        box = QComboBox(parent)
        for value, text in choices.items():
            box.addItem(text, value)
        box.activated.connect(lambda: self.commitData.emit(box))
        box.activated.connect(lambda: self.closeEditor.emit(box))
        return box

    def setEditorData(self, editor: QWidget, index: QModelIndex) -> None:
        if isinstance(editor, QComboBox):
            editor.setCurrentIndex(editor.findData(index.data(_Role.EditRole)))
        else:
            super().setEditorData(editor, index)

    def setModelData(self, editor: QWidget, model: QAbstractItemModel, index: QModelIndex) -> None:
        if isinstance(editor, QComboBox):
            model.setData(index, editor.currentData())
        else:
            super().setModelData(editor, model, index)


def preview_view(model: PreviewModel) -> QTableView:
    view = QTableView()
    view.setModel(model)
    view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    view.verticalHeader().setDefaultSectionSize(24)
    view.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
    view.horizontalHeader().setDefaultSectionSize(130)
    return view


def field_view(model: FieldModel) -> QTableView:
    view = QTableView()
    view.setModel(model)
    view.setItemDelegate(_Choices(view))
    view.setEditTriggers(QAbstractItemView.EditTrigger.AllEditTriggers)  # 按一下就能修改
    view.verticalHeader().hide()
    view.verticalHeader().setDefaultSectionSize(28)
    for column, width in enumerate((44, 140, 120, 100, 70)):
        view.setColumnWidth(column, width)
    view.horizontalHeader().setStretchLastSection(True)
    return view
