"""列出所有訊號目前值的表格。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import QHeaderView, QTableWidget, QTableWidgetItem

from labcontrol.core.errors import visible
from labcontrol.core.signals import SignalKind
from labcontrol.core.spec import PortSpec
from labcontrol.engine.compiler import Plan
from labcontrol.engine.recording import Series

MAX_ELEMENTS = 9
_VALUE = 2  # 目前值的欄位
_VALUE_WIDTH = 100


def format_value(
    value: Any, port: PortSpec | Series, digits: int = 6, limit: int = MAX_ELEMENTS
) -> str:
    """訊號值的顯示文字。向量寫成 ``[1, 2]``，矩陣以分號分隔列；元素超過 ``limit`` 個時只顯示前面幾個。

    ``digits`` 是有效位數。
    """

    def one(x: Any) -> str:
        if port.kind is SignalKind.BOOLEAN:
            return "真" if x else "假"
        if port.enum is not None:
            return visible(port.enum.members.get(int(x), str(x)))
        return f"{x:.{digits}g}"

    array = np.asarray(value)
    if array.ndim == 0:
        return one(array.item())
    texts = [one(x) for x in array.flat[:limit].tolist()]
    width = array.shape[-1]
    rows = [", ".join(texts[i : i + width]) for i in range(0, len(texts), width)]
    return f"[{'; '.join(rows)}{', …' if array.size > limit else ''}]"


class SignalTable(QTableWidget):
    def __init__(self) -> None:
        super().__init__(0, 4)
        self.setHorizontalHeaderLabels(["模組", "輸出", "目前值", "單位"])
        self.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.verticalHeader().hide()
        self.horizontalHeader().setSectionResizeMode(_VALUE, QHeaderView.ResizeMode.Stretch)
        self._ports: list[PortSpec] = []
        self._shown: list[str] = []
        self._values: Sequence[Any] = ()
        self.verticalScrollBar().valueChanged.connect(self._show_again)

    def set_plan(self, plan: Plan | None) -> None:
        """列出計畫中的訊號，數值先空白。"""
        signals = () if plan is None else plan.signals
        names = {} if plan is None else {step.block_id: step.block.name for step in plan.steps}
        self._ports = [signal.port for signal in signals]
        self._values = ()
        self.setRowCount(len(signals))
        for row, signal in enumerate(signals):
            port = signal.port
            texts = (names[signal.ref.block_id], port.label, "", port.unit or "")
            for column, text in enumerate(texts):
                self.setItem(row, column, QTableWidgetItem(visible(text)))
            self.item(row, _VALUE).setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
        self._shown = [""] * len(signals)
        for column in (0, 1, 3):
            self.resizeColumnToContents(column)
        # 視窗縮小時，數值仍可完整顯示；名稱很長時不超過 360 點，改用捲動。
        others = sum(self.columnWidth(column) for column in (0, 1, 3))
        self.setMinimumWidth(min(others + _VALUE_WIDTH + 24, 360))

    def show_values(self, values: Sequence[Any]) -> None:
        """更新數值。``values`` 的順序與計畫相同；還沒有值時是空的。

        只更新看得到且已改變的列，訊號很多時才不會拖慢介面；捲動或放大後再補上其他列。
        """
        self._values = values
        if not values:
            for row in range(len(self._shown)):
                self._set(row, "")
            return
        first, last = self.rowAt(0), self.rowAt(self.viewport().height() - 1)
        for row in range(max(first, 0), (last if last >= 0 else len(values) - 1) + 1):
            self._set(row, format_value(values[row], self._ports[row]))

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._show_again()

    def _show_again(self) -> None:
        # 模擬結束後不再定時更新，新看到的列須在這裡補上。
        if self._values:
            self.show_values(self._values)

    def _set(self, row: int, text: str) -> None:
        if self._shown[row] != text:
            self._shown[row] = text
            self.item(row, _VALUE).setText(text)
