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

from labcontrol.apps.adjustments import Adjustment, adjustments, relocated, restore
from labcontrol.apps.layout import ARRANGEMENTS, needed
from labcontrol.apps.levels import Moves
from labcontrol.apps.paramtext import format_number
from labcontrol.core.errors import LabControlError, visible
from labcontrol.core.model import Model
from labcontrol.engine.execution import Execution
from labcontrol.gui.item_dialog import ItemDialog, Target
from labcontrol.gui.panel import Panel
from labcontrol.gui.panel_item import Text

_MAX_TEXT = 40
_EDIT_HINT = "拖曳移動，拉控制點縮放，雙擊修改，按住 Ctrl 點選可複選，Delete 刪除"


class PanelView(QWidget):
    failed = Signal(str, object)  # 標題與錯誤，由主視窗顯示
    changed = Signal()  # 加入、移除或更換了元件
    located = Signal(tuple)  # 要在方塊圖顯示的模組的路徑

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
        self.modify_button = QPushButton("修改…")
        self.modify_button.clicked.connect(self.modify_item)
        self.duplicate_button = QPushButton("複製")
        self.duplicate_button.clicked.connect(self._duplicate)
        self.locate_button = QPushButton("找到模組")
        self.locate_button.setToolTip("在方塊圖顯示並選取這些元件綁定的模組")
        self.locate_button.clicked.connect(self._locate)
        self.arrange_button = QPushButton("排列")
        self.arrange_menu = QMenu(self)
        self.arrange_button.setMenu(self.arrange_menu)
        self.delete_button = QPushButton("刪除")
        self.undo_button = QPushButton("復原")
        self.undo_button.setToolTip("復原元件的加入、修改、擺放或刪除；不影響參數的值")
        self.redo_button = QPushButton("重做")
        self.adjusted_button = QPushButton()
        self.adjusted_menu = QMenu(self)
        self.adjusted_button.setMenu(self.adjusted_menu)
        self.adjusted_button.setToolTip("調整只在這次開啟期間有效，不會寫回模型檔")
        bar = _row(
            self.add_button,
            self.edit_button,
            self.undo_button,
            self.redo_button,
            self.adjusted_button,
        )
        # 另成一列，進入編輯時面板才不會變寬而擠壓波形圖。
        self.edit_bar = _row(
            self.modify_button,
            self.duplicate_button,
            self.delete_button,
            self.arrange_button,
            self.locate_button,
        )
        self.hint = Text()
        self.hint.setAlignment(Qt.AlignmentFlag.AlignLeft)

        self.panel = Panel()
        self.panel.written.connect(self._show_adjusted)
        self.panel.items_changed.connect(self._items_changed)
        self.panel.history_changed.connect(self._show_history)
        self.undo_button.clicked.connect(self.panel.undo)
        self.redo_button.clicked.connect(self.panel.redo)
        editor = self.panel.editor
        editor.selection_changed.connect(self._show_selection)
        editor.settled.connect(self._show_position)
        editor.edit_requested.connect(self.modify_item)
        editor.duplicate_requested.connect(self._duplicate)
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
            "加入後按「編輯面板」修改元件、位置與大小。按「儲存」會和模型一起存檔，下次開啟模型時自動載入。"
        )
        empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty.setWordWrap(True)
        body = QWidget()
        self._body = QStackedLayout(body)
        self._body.addWidget(empty)
        self._body.addWidget(scroll)

        layout = QVBoxLayout(self)
        layout.addWidget(bar)
        layout.addWidget(self.edit_bar)
        layout.addWidget(self.hint)
        layout.addWidget(body, 1)
        self._run_hint = ""
        self._set_editing(False)
        self._show_items()
        self._show_history()
        self._show_adjusted()

    # --- 由主視窗呼叫 ---

    def set_execution(self, execution: Execution | None, model: Model | None) -> None:
        self._execution, self._model = execution, model
        self.add_button.setEnabled(execution is not None)
        self.panel.set_execution(execution)
        self._show_selection()
        self._show_adjusted()

    def relocate(self, model: Model, moves: Moves) -> None:
        """``model`` 中模組的路徑已改變；之後須以 ``set_execution`` 換成新的模擬。"""
        self.adjusted = tuple(relocated(item, model, moves) for item in self.adjusted)
        self.panel.relocate(moves)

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
        self.add_for(None)

    def add_for(self, target: Target | None) -> None:
        """開啟加入元件的對話框；``target`` 是預先選擇的模組與輸出。"""
        dialog = ItemDialog(self._execution, self._model, self, target=target)
        accepted = dialog.exec() == ItemDialog.DialogCode.Accepted
        dialog.deleteLater()
        if accepted:
            item = self.panel.add(*dialog.chosen, room=self._room())
            if self.panel.editing:
                self.panel.editor.select([item])
            self._scroll.ensureWidgetVisible(item)

    def modify_item(self) -> None:
        """修改選取的元件；需要模型才能選擇對象，因此沒有模型時不處理。"""
        if self._execution is None or len(self.panel.editor.selection) != 1:
            return
        item = self.panel.editor.selection[0]
        dialog = ItemDialog(self._execution, self._model, self, item)
        accepted = dialog.exec() == ItemDialog.DialogCode.Accepted
        dialog.deleteLater()
        if accepted and dialog.chosen != (item.type_id, item.given, item.binding):
            self.panel.replace(item, *dialog.chosen)
            self._show_position()

    def _locate(self) -> None:
        paths = [path for item in self.panel.editor.selection for path in item.binding.block_ids]
        self.located.emit(tuple(dict.fromkeys(paths)))

    def _duplicate(self) -> None:
        copies = self.panel.duplicate(self.panel.editor.selection, self._room())
        self.panel.editor.select(copies)
        self._show_position()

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
        self.edit_bar.setVisible(editing)
        self.edit_button.setText("完成編輯" if editing else "編輯面板")
        self._show_selection()
        self.show_hint(self._run_hint)

    def _show_selection(self) -> None:
        count = len(self.panel.editor.selection)
        self.modify_button.setEnabled(count == 1 and self._execution is not None)
        self.duplicate_button.setEnabled(count > 0)
        self.delete_button.setEnabled(count > 0)
        self.locate_button.setEnabled(count > 0)
        self.arrange_button.setEnabled(count > 1)
        for action in self.arrange_menu.actions():
            if not action.isSeparator():
                action.setEnabled(count >= needed(action.data()))

    def _show_history(self) -> None:
        self.undo_button.setEnabled(self.panel.can_undo)
        self.redo_button.setEnabled(self.panel.can_redo)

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


def _row(*buttons: QPushButton) -> QWidget:
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    for button in buttons:
        layout.addWidget(button)
    layout.addStretch(1)
    return row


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
