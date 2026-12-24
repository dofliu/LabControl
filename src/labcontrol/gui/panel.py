"""操作面板：把輸入與顯示元件連到執行中的模型。

每個元件連同它的綁定是一個 ``BoundItem``。綁定失效時元件停用並說明原因，不影響其他元件。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from PySide6.QtCore import QSize, Signal
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import QGridLayout, QVBoxLayout, QWidget

from labcontrol.apps.binding import (
    BindingError,
    ParamBinding,
    ParamLink,
    SignalBinding,
    SignalLink,
    ValueKind,
    link_param,
    link_signal,
    unit_problem,
)
from labcontrol.core.errors import LabControlError
from labcontrol.engine.execution import Execution
from labcontrol.gui.controls import CONTROLS, Control
from labcontrol.gui.displays import DISPLAYS, Display
from labcontrol.gui.panel_item import PanelItem, Text, format_number

_ITEM_WIDTH = 160  # 每欄至少的寬度（點）；欄數由面板的寬度決定
_ITEM_HEIGHT = 150


class BoundItem(QWidget):
    """一個元件與它的綁定，下方有一行說明。"""

    written = Signal()  # 使用者的操作已改變參數

    def __init__(
        self,
        type_id: str,
        properties: Mapping[str, Any] | None,
        binding: ParamBinding | SignalBinding,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._class = CONTROLS.get(type_id) or DISPLAYS.get(type_id)
        if self._class is None:
            raise BindingError(
                f"沒有「{type_id}」這種元件", fix=f"改用 {'、'.join((*CONTROLS, *DISPLAYS))}"
            )
        control = issubclass(self._class, Control)
        if control != isinstance(binding, ParamBinding):
            wanted = "參數" if control else "訊號"
            raise BindingError(f"{self._class.label}只能綁定{wanted}", fix=f"改為選擇{wanted}")
        self.binding = binding
        self._given = dict(properties or {})  # 使用者設定的屬性，不含自動填入的單位
        self._link: ParamLink | SignalLink | None = None
        self._warning = ""  # 連結時發現、但仍可使用的問題
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)
        self.note = Text()  # 沒有說明時也保留位置，畫面才不會跳動
        self._layout.addWidget(self.note)
        self._unit = binding.unit or ""
        self.item = self._create()

    @property
    def name(self) -> str:
        """供清單辨識的名稱：元件種類與標題。"""
        title = self.item.properties["title"]
        return f"{self.item.label}：{title}" if title else self.item.label

    @property
    def linked(self) -> bool:
        return self._link is not None

    def _create(self) -> PanelItem:
        """建立元件；沒有填單位文字時，使用綁定的單位。"""
        properties = dict(self._given)
        if any(spec.name == "unit" for spec in self._class.specs) and not properties.get("unit"):
            properties["unit"] = self._unit
        item = self._class(properties)
        item.setEnabled(False)
        if isinstance(item, Control):
            item.changed.connect(self._write)
        self._layout.insertWidget(0, item, 1)
        return item

    def attach(self, execution: Execution) -> None:
        """連到模型；綁定失效時停用元件並顯示原因。"""
        self.detach()
        try:
            if isinstance(self.binding, ParamBinding):
                link = link_param(execution, self.binding, self.item.kind)
                self._warning = self._refused(link)
            else:
                link = link_signal(execution.simulation.plan, self.binding)
                if link.kind is ValueKind.TEXT and not self.item.accepts_text:
                    raise BindingError(
                        f"{self.item.label}不能顯示列舉",
                        fix="改用數值顯示",
                        block=link.block_name,
                    )
        except LabControlError as error:
            self._tell(f"綁定失效：{error}")
            return
        if link.unit != self._unit:  # 模型的單位要連結後才知道
            self._unit = link.unit
            old, self.item = self.item, self._create()
            self._layout.removeWidget(old)
            old.hide()
            old.deleteLater()
        self._warning = self._warning or unit_problem(
            self.item.properties.get("unit", ""), self._unit, link.temperature
        )
        self._link = link
        self.item.setEnabled(True)
        self._tell(self._warning)
        self.sync()

    def detach(self) -> None:
        """解除連結；按住中的按鈕先放開，參數才不會停在按下的值。"""
        self.item.setEnabled(False)
        self._link, self._warning = None, ""
        if isinstance(self.item, Display):
            self.item.set_value(None)
        self._tell("")

    def show_signals(self, values: tuple[Any, ...]) -> None:
        """更新顯示元件；``values`` 來自 ``Execution.latest``。"""
        if isinstance(self._link, SignalLink):
            self.item.set_value(self._link.read(values))

    def sync(self) -> None:
        """讓輸入元件顯示參數目前的值。"""
        if not isinstance(self._link, ParamLink):
            return
        try:
            value = self._link.read()
        except LabControlError as error:
            self._tell(f"無法讀取參數：{error}")
            return
        if self.item.kind is ValueKind.BOOLEAN and value is not self.item.value:
            if value is None or self.item.momentary:
                state = "放開" if self.item.momentary else "開或關"
                self._tell(f"參數目前不是{state}的值，操作後才會改變")
                return
        self.item.set_value(value)
        self._tell(self._warning)

    def _write(self, value: Any) -> None:
        if not isinstance(self._link, ParamLink):
            return
        try:
            self._link.write(value, keep=self.item.momentary)
        except LabControlError as error:
            self.sync()  # 參數沒有改變，元件不可停在沒有生效的值
            self._tell(f"沒有套用：{error}")
            return
        self._tell(self._warning)
        self.written.emit()

    def _refused(self, link: ParamLink) -> str:
        """元件可能提供、但參數不接受的值。"""
        for value in self.item.offered():
            if reason := link.problem(value):
                shown = value if isinstance(value, str) else format_number(value)
                return f"參數不接受 {shown}：{reason}"
        return ""

    def _tell(self, text: str) -> None:
        text = text.replace("\n", "；")
        if text != self.note.full:
            self.note.show_message(text, problem=True)


class Panel(QWidget):
    """一組元件，依加入的順序排成格子。由擁有者定時呼叫 ``refresh``。"""

    written = Signal()  # 使用者的操作已改變參數

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._grid = QGridLayout(self)
        self._execution: Execution | None = None
        self._columns = 1
        self.items: list[BoundItem] = []

    def add(
        self,
        type_id: str,
        properties: Mapping[str, Any] | None,
        binding: ParamBinding | SignalBinding,
    ) -> BoundItem:
        item = BoundItem(type_id, properties, binding)
        item.setMinimumHeight(_ITEM_HEIGHT)
        item.written.connect(lambda: self._sync_others(item))
        item.written.connect(self.written)
        self.items.append(item)
        self._arrange()
        if self._execution is not None:
            item.attach(self._execution)
        return item

    def remove(self, item: BoundItem) -> None:
        item.detach()
        self.items.remove(item)
        self._grid.removeWidget(item)
        item.hide()
        item.deleteLater()
        self._arrange()

    def set_execution(self, execution: Execution | None) -> None:
        """換成另一個模型的執行；None 表示沒有模型。"""
        self._execution = execution
        for item in self.items:
            if execution is None:
                item.detach()
            else:
                item.attach(execution)
        self.refresh()

    def refresh(self) -> None:
        if self._execution is not None:
            values = self._execution.latest[1]
            for item in self.items:
                item.show_signals(values)

    def _sync_others(self, source: BoundItem) -> None:
        """同一個模組的其他元件可能綁定相同的參數，跟著更新。"""
        for item in self.items:
            if item is not source and item.binding.block_id == source.binding.block_id:
                item.sync()

    def sync(self) -> None:
        """參數由面板以外的地方改變後，更新所有輸入元件。"""
        for item in self.items:
            item.sync()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._fitting_columns() != self._columns:
            self._arrange()

    def minimumSizeHint(self) -> QSize:
        # 寬度只需容納一欄，和目前的欄數無關，變窄時才能減少欄數。
        margins = self._grid.contentsMargins()
        width = self._column_width() + margins.left() + margins.right()
        return QSize(width, super().minimumSizeHint().height())

    def _column_width(self) -> int:
        widths = (item.minimumSizeHint().width() for item in self.items)
        return max(_ITEM_WIDTH, *widths, 0)

    def _fitting_columns(self) -> int:
        margins, spacing = self._grid.contentsMargins(), self._grid.horizontalSpacing()
        room = self.width() - margins.left() - margins.right() + spacing
        return max(room // (self._column_width() + spacing), 1)

    def _arrange(self) -> None:
        self._columns = self._fitting_columns()
        for row in range(self._grid.rowCount()):
            self._grid.setRowStretch(row, 0)
        for column in range(self._grid.columnCount()):
            self._grid.setColumnStretch(column, 0)
        for position, item in enumerate(self.items):
            self._grid.addWidget(item, *divmod(position, self._columns))
        for column in range(self._columns):
            self._grid.setColumnStretch(column, 1)  # 元件少時也維持相同的寬度
        rows = -(-len(self.items) // self._columns)
        self._grid.setRowStretch(rows, 1)  # 多餘的高度留在下方
