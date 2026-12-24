"""主視窗中的操作面板：加入與移除元件，並列出和模型檔不同的參數。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)

from labcontrol.apps.adjustments import Adjustment, adjustments, restore
from labcontrol.core.errors import LabControlError, visible
from labcontrol.core.model import Model
from labcontrol.engine.execution import Execution
from labcontrol.gui.item_dialog import ItemDialog
from labcontrol.gui.panel import Panel
from labcontrol.gui.panel_item import Text, format_number

_MAX_TEXT = 40


class PanelView(QWidget):
    failed = Signal(str, object)  # 標題與錯誤，由主視窗顯示
    changed = Signal()  # 加入或移除了元件

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._execution: Execution | None = None
        self._model: Model | None = None
        self.adjusted: tuple[Adjustment, ...] = ()

        self.add_button = QPushButton("加入元件…")
        self.add_button.clicked.connect(self.choose_item)
        self.remove_button = QPushButton("移除元件")
        self.remove_menu = QMenu(self)
        self.remove_button.setMenu(self.remove_menu)
        self.adjusted_button = QPushButton()
        self.adjusted_menu = QMenu(self)
        self.adjusted_button.setMenu(self.adjusted_menu)
        self.adjusted_button.setToolTip("調整只在這次開啟期間有效，不會寫回模型檔")
        bar = QHBoxLayout()
        for button in (self.add_button, self.remove_button, self.adjusted_button):
            bar.addWidget(button)
        bar.addStretch(1)
        self.hint = Text()
        self.hint.setAlignment(Qt.AlignmentFlag.AlignLeft)

        self.panel = Panel()
        self.panel.written.connect(self._show_adjusted)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.panel)
        empty = QLabel(
            "還沒有元件\n\n按「加入元件」，用滑桿或旋鈕調整參數，用儀表或指示燈顯示訊號。\n"
            "面板還不能存檔，關閉程式或開啟其他模型後須重新加入。"
        )
        empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty.setWordWrap(True)
        body = QWidget()
        self._body = QStackedLayout(body)
        self._body.addWidget(empty)
        self._body.addWidget(scroll)

        layout = QVBoxLayout(self)
        layout.addLayout(bar)
        layout.addWidget(self.hint)
        layout.addWidget(body, 1)
        self._show_items()
        self._show_adjusted()

    # --- 由主視窗呼叫 ---

    def set_execution(self, execution: Execution | None, model: Model | None) -> None:
        self._execution, self._model = execution, model
        self.add_button.setEnabled(execution is not None)
        self.panel.set_execution(execution)
        self._show_adjusted()

    def clear(self) -> None:
        while self.panel.items:
            self.panel.remove(self.panel.items[-1])
        self._show_items()

    def refresh(self) -> None:
        """更新顯示元件。"""
        self.panel.refresh()

    def show_hint(self, text: str) -> None:
        if text != self.hint.full:
            self.hint.show_text(text)

    # --- 元件 ---

    def choose_item(self) -> None:
        dialog = ItemDialog(self._execution, self._model, self)
        accepted = dialog.exec() == ItemDialog.DialogCode.Accepted
        dialog.deleteLater()
        if accepted:
            self.panel.add(*dialog.chosen)
            self._show_items()
            self.changed.emit()

    def _show_items(self) -> None:
        items = self.panel.items
        self._body.setCurrentIndex(1 if items else 0)
        self.remove_button.setEnabled(bool(items))
        self.remove_menu.clear()
        for number, item in enumerate(items, 1):  # 名稱可能相同，因此加上順序
            action = self.remove_menu.addAction(_menu_text(f"{number}. {item.name}"))
            action.triggered.connect(lambda _=False, item=item: self._remove(item))

    def _remove(self, item: Any) -> None:
        self.panel.remove(item)
        self._show_items()
        self._show_adjusted()  # 按住中的按鈕會放開
        self.changed.emit()

    # --- 和模型檔不同的參數 ---

    def _show_adjusted(self) -> None:
        found: tuple[Adjustment, ...] = ()
        if self._execution is not None:
            found = adjustments(self._execution, self._model)
        self.adjusted = found
        self.adjusted_button.setText(f"已調整 {len(found)} 個參數" if found else "參數未調整")
        self.adjusted_button.setEnabled(bool(found))
        self.adjusted_menu.clear()
        if not found:
            return
        self.adjusted_menu.addAction("全部還原為模型檔的值").triggered.connect(
            lambda: self._restore(self.adjusted)
        )
        self.adjusted_menu.addSeparator()
        for item in found:
            action = self.adjusted_menu.addAction(_menu_text(f"還原 {describe(item)}"))
            action.triggered.connect(lambda _=False, item=item: self._restore((item,)))

    def _restore(self, items: Sequence[Adjustment]) -> None:
        try:
            restore(self._execution, items)
        except LabControlError as error:
            self.failed.emit("無法還原參數", error)
        self.panel.sync()
        self._show_adjusted()


def describe(item: Adjustment) -> str:
    """例如「輸入 常數值：5 → 2 rad/s」，左邊是目前的值，右邊是模型檔的值。"""
    unit = f" {item.spec.unit}" if item.spec.unit not in (None, "1") else ""
    current, original = (_format(item, v) for v in (item.current, item.original))
    return f"{item.block_name} {item.spec.label}：{current} → {original}{unit}"


def _format(item: Adjustment, value: Any) -> str:
    if isinstance(value, bool):
        return "真" if value else "假"
    if item.spec.choices:
        return item.spec.choices[value]
    if isinstance(value, (int, float)):
        return format_number(value)
    if isinstance(value, np.ndarray):
        shown = {"float_kind": lambda x: f"{x:.6g}"}
        value = np.array2string(value, separator=", ", threshold=9, formatter=shown)
    text = " ".join(value.split())
    return text if len(text) <= _MAX_TEXT else f"{text[:_MAX_TEXT]}…"


def _menu_text(text: str) -> str:
    # 「&」在選單中表示快速鍵，寫兩次才會顯示。
    return visible(text).replace("\n", " ").replace("&", "&&")
