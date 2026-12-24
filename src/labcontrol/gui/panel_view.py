"""主視窗中的操作面板：加入與編輯元件，並列出和模型檔不同的參數。"""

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
    QStyle,
    QVBoxLayout,
    QWidget,
)

from labcontrol.apps.adjustments import Adjustment, adjustments, restore
from labcontrol.apps.layout import ARRANGEMENTS, needed
from labcontrol.core.errors import LabControlError, visible
from labcontrol.core.model import Model
from labcontrol.engine.execution import Execution
from labcontrol.gui.item_dialog import ItemDialog
from labcontrol.gui.panel import Panel
from labcontrol.gui.panel_item import Text, format_number

_MAX_TEXT = 40
_EDIT_HINT = "拖曳移動，拉控制點縮放，按住 Ctrl 點選可複選，Delete 刪除"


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
        self.edit_button = QPushButton("編輯面板")
        self.edit_button.setCheckable(True)
        self.edit_button.toggled.connect(self._set_editing)
        self.arrange_button = QPushButton("排列")
        self.arrange_menu = QMenu(self)
        self.arrange_button.setMenu(self.arrange_menu)
        self.delete_button = QPushButton("刪除")
        self.adjusted_button = QPushButton()
        self.adjusted_menu = QMenu(self)
        self.adjusted_button.setMenu(self.adjusted_menu)
        self.adjusted_button.setToolTip("調整只在這次開啟期間有效，不會寫回模型檔")
        bar = QHBoxLayout()
        for button in (
            self.add_button,
            self.edit_button,
            self.arrange_button,
            self.delete_button,
            self.adjusted_button,
        ):
            bar.addWidget(button)
        bar.addStretch(1)
        self.hint = Text()
        self.hint.setAlignment(Qt.AlignmentFlag.AlignLeft)

        self.panel = Panel()
        self.panel.written.connect(self._show_adjusted)
        self.panel.items_changed.connect(self._items_changed)
        editor = self.panel.editor
        editor.selection_changed.connect(self._show_selection)
        editor.settled.connect(self._show_position)
        self.delete_button.clicked.connect(editor.delete)
        for command, label in ARRANGEMENTS.items():
            if command in ("same_width", "spread_x"):
                self.arrange_menu.addSeparator()
            action = self.arrange_menu.addAction(label)
            action.setData(command)
            action.triggered.connect(lambda _=False, command=command: editor.arrange(command))
        self._scroll = scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.panel)
        empty = QLabel(
            "還沒有元件\n\n按「加入元件」，用滑桿或旋鈕調整參數，用儀表或指示燈顯示訊號。\n"
            "加入後按「編輯面板」調整位置與大小。面板還不能存檔，關閉程式或開啟其他模型後須重新加入。"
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
        self._run_hint = ""
        self._set_editing(False)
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

    def refresh(self) -> None:
        """更新顯示元件。"""
        self.panel.refresh()

    def show_hint(self, text: str) -> None:
        """顯示執行狀態的說明；編輯時改為顯示操作方式。"""
        self._run_hint = text
        shown = _EDIT_HINT if self.panel.editing else text
        if shown != self.hint.full:
            self.hint.show_text(shown)

    # --- 元件 ---

    def choose_item(self) -> None:
        dialog = ItemDialog(self._execution, self._model, self)
        accepted = dialog.exec() == ItemDialog.DialogCode.Accepted
        dialog.deleteLater()
        if accepted:
            item = self.panel.add(*dialog.chosen, room=self._room())
            if self.panel.editing:
                self.panel.editor.select([item])
            self._scroll.ensureWidgetVisible(item)

    def _room(self) -> int:
        """不必左右捲動的寬度；預留垂直捲軸的位置。"""
        bar = self.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent)
        return self._body.parentWidget().width() - 2 * self._scroll.frameWidth() - bar

    def _items_changed(self) -> None:
        self._show_items()
        self._show_adjusted()  # 移除元件時，按住中的按鈕會放開
        self.changed.emit()

    def _show_items(self) -> None:
        items = self.panel.items
        self._body.setCurrentIndex(1 if items else 0)
        self.edit_button.setEnabled(bool(items))
        if not items:
            self.edit_button.setChecked(False)

    # --- 編輯 ---

    def _set_editing(self, editing: bool) -> None:
        self.panel.set_editing(editing)
        for button in (self.arrange_button, self.delete_button):
            button.setVisible(editing)
        self.edit_button.setText("完成編輯" if editing else "編輯面板")
        self._show_selection()
        self.show_hint(self._run_hint)

    def _show_selection(self) -> None:
        count = len(self.panel.editor.selection)
        self.delete_button.setEnabled(count > 0)
        self.arrange_button.setEnabled(count > 1)
        for action in self.arrange_menu.actions():
            if not action.isSeparator():
                action.setEnabled(count >= needed(action.data()))

    def _show_position(self) -> None:
        """捲動到剛才操作的元件。"""
        if self.panel.editor.selection:
            self._scroll.ensureWidgetVisible(self.panel.editor.selection[-1], 0, 0)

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
