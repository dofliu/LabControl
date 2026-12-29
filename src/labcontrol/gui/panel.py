"""操作面板：把輸入與顯示元件連到執行中的模型。

每個元件連同它的綁定是一個 ``BoundItem``。綁定失效時元件停用並說明原因，不影響其他元件。
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from PySide6.QtCore import QPoint, Signal
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QResizeEvent
from PySide6.QtWidgets import QVBoxLayout, QWidget

from labcontrol.apps.binding import (
    Binding,
    BindingError,
    ParamBinding,
    ParamLink,
    SignalBinding,
    SignalLink,
    SignalsBinding,
    SignalsLink,
    ValueKind,
    link_param,
    link_signal,
    link_signals,
    relocated,
    unit_problem,
)
from labcontrol.apps.layout import CELL, Rect, find_space, round_up
from labcontrol.apps.levels import Moves
from labcontrol.apps.panelfile import SavedItem
from labcontrol.apps.paramtext import format_number
from labcontrol.core.errors import LabControlError
from labcontrol.engine.execution import Execution
from labcontrol.gui.controls import CONTROLS, Control
from labcontrol.gui.displays import DISPLAYS, Display
from labcontrol.gui.panel_editor import PanelEditor
from labcontrol.gui.panel_item import PanelItem, Text

_BINDING_NAMES = {ParamBinding: "參數", SignalBinding: "訊號", SignalsBinding: "一組訊號"}
_HISTORY = 100  # 可以復原的步數


@dataclass(frozen=True)
class ItemState:
    """復原用的快照。``key`` 相同表示位置以外的設定都相同。"""

    key: int
    saved: SavedItem


class BoundItem(QWidget):
    """一個元件與它的綁定，下方有一行說明。"""

    written = Signal()  # 使用者的操作已改變參數

    def __init__(
        self,
        type_id: str,
        properties: Mapping[str, Any] | None,
        binding: Binding,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._class = CONTROLS.get(type_id) or DISPLAYS.get(type_id)
        if self._class is None:
            raise BindingError(
                f"沒有「{type_id}」這種元件", fix=f"改用 {'、'.join((*CONTROLS, *DISPLAYS))}"
            )
        wanted_type = ParamBinding if issubclass(self._class, Control) else self._class.binding_type
        if not isinstance(binding, wanted_type):
            wanted = _BINDING_NAMES[wanted_type]
            raise BindingError(f"{self._class.label}只能綁定{wanted}", fix=f"改為選擇{wanted}")
        self.type_id = type_id
        self.binding = binding
        self.given = dict(properties or {})  # 使用者設定的屬性，不含自動填入的單位
        self._link: ParamLink | SignalLink | SignalsLink | None = None
        self._warning = ""  # 連結時發現、但仍可使用的問題
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)
        self.note = Text()  # 沒有說明時也保留位置，畫面才不會跳動
        self._layout.addWidget(self.note)
        # 一組訊號各有單位，元件本身沒有單位。
        self._unit = "" if isinstance(binding, SignalsBinding) else binding.unit or ""
        self.item = self._create()
        self.key = -1  # 由 ``Panel`` 指定
        self.place = Rect(0, 0, *self.minimum)  # 在面板中的位置，由 ``Panel.place`` 改變

    @property
    def minimum(self) -> tuple[int, int]:
        """內容需要的寬與高，取到格線。"""
        hint = self.minimumSizeHint()
        return round_up(hint.width()), round_up(hint.height())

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
        properties = dict(self.given)
        if any(spec.name == "unit" for spec in self._class.specs) and not properties.get("unit"):
            properties["unit"] = self._unit
        item = self._class(properties)
        item.setEnabled(False)
        if isinstance(item, Control):
            item.changed.connect(self._write)
        self._layout.insertWidget(0, item, 1)
        item.show()  # 否則要等下一次事件處理才顯示，在那之前需要的大小是 0
        return item

    def attach(self, execution: Execution) -> None:
        """連到模型；綁定失效時停用元件並顯示原因。"""
        self.detach()
        try:
            if isinstance(self.binding, ParamBinding):
                link = link_param(execution, self.binding, self.item.kind)
                self._warning = self._refused(link)
            elif isinstance(self.binding, SignalsBinding):
                plan = execution.simulation.plan
                group = link_signals(plan, self.binding, self.item.names)
                self._warning = group.warning
                self._finish(group)
                return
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
        self._warning = (
            self._warning
            or link.warning
            or unit_problem(self.item.properties.get("unit", ""), self._unit, link.temperature)
        )
        self._finish(link)

    def _finish(self, link: ParamLink | SignalLink | SignalsLink) -> None:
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
        if isinstance(self._link, (SignalLink, SignalsLink)):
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
    """一組可自由擺放的元件。由擁有者定時呼叫 ``refresh``。

    編輯時元件停用，操作由上方的 ``editor`` 處理，因此不會改變參數。

    復原以整個面板的快照進行：每次操作完成後呼叫 ``commit``，``undo`` 與 ``redo`` 只重建
    設定不同的元件。參數的值不屬於面板，不會跟著復原。

    ``contents`` 是要存檔的內容；存檔後呼叫 ``mark_saved``，``modified`` 據此判斷是否還有未
    儲存的改變。
    """

    written = Signal()  # 使用者的操作已改變參數
    items_changed = Signal()  # 加入、移除或更換了元件
    history_changed = Signal()  # 能否復原或重做，或是否需要存檔，可能已改變

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._execution: Execution | None = None
        self.items: list[BoundItem] = []
        self.editor = PanelEditor(self)
        self._keys = itertools.count()
        self._history: list[tuple[ItemState, ...]] = [()]
        self._now = 0  # 目前的樣子在 ``_history`` 中的位置
        self._saved: tuple[SavedItem, ...] | None = ()  # 上次存檔或載入時的內容；None 是沒有檔案

    def add(
        self,
        type_id: str,
        properties: Mapping[str, Any] | None,
        binding: Binding,
        room: int | None = None,
    ) -> BoundItem:
        """加入元件，放在寬度 ``room`` 以內的第一個空位；沒有指定時使用面板的寬度。"""
        item = self._create(type_id, properties, binding)
        size = map(max, item.item.first_size, item.minimum)
        others = [other.place for other in self.items]
        self.items.append(item)
        self.place(item, find_space(*size, others, self.width() if room is None else room))
        self._changed()
        return item

    def remove(self, *items: BoundItem) -> None:
        for item in items:
            self._discard(item)
        self._changed()

    def clear(self) -> None:
        """移除所有元件，並清除復原紀錄。"""
        self.load(())

    def load(self, saved: Sequence[SavedItem]) -> None:
        """換成存檔的元件，並清除復原紀錄；有任何一個元件不合規定時，原有的元件不變。"""
        created: list[BoundItem] = []
        try:
            for number, one in enumerate(saved, 1):
                try:
                    item = self._create(one.type_id, one.properties, one.binding)
                except LabControlError as error:
                    raise BindingError(
                        f"第 {number} 個元件：{error.reason}", fix=error.fix
                    ) from error
                created.append(item)
                self.place(item, one.place)
                self._grow(item)
        except LabControlError:
            for item in created:
                item.hide()
                item.deleteLater()
            raise
        for item in list(self.items):
            self._discard(item)
        self.items = created
        self._history, self._now = [self._states()], 0
        self._restack()
        self.items_changed.emit()
        self.mark_saved()

    def replace(
        self,
        item: BoundItem,
        type_id: str,
        properties: Mapping[str, Any] | None,
        binding: Binding,
    ) -> BoundItem:
        """更換元件的種類、屬性或綁定；位置、前後順序與選取不變，放不下時加大。"""
        new = self._create(type_id, properties, binding)
        selection = [new if other is item else other for other in self.editor.selection]
        index = self.items.index(item)
        self._discard(item)
        self.items.insert(index, new)
        self.place(new, item.place)
        self._grow(new)
        self.editor.select(selection)
        self._changed()
        return new

    def duplicate(self, items: Sequence[BoundItem], room: int | None = None) -> list[BoundItem]:
        """複製元件，整組放在第一個空位；綁定相同，相對位置與前後順序不變。"""
        sources = [item for item in self.items if item in items]
        if not sources:
            return []
        places = [item.place for item in sources]
        left, top = min(p.x for p in places), min(p.y for p in places)
        size = max(p.right for p in places) - left, max(p.bottom for p in places) - top
        others = [item.place for item in self.items]
        space = find_space(*size, others, self.width() if room is None else room)
        copies = []
        for item, place in zip(sources, places, strict=True):
            copy = self._create(item.type_id, item.given, item.binding)
            self.items.append(copy)
            self.place(copy, replace(place, x=place.x - left + space.x, y=place.y - top + space.y))
            copies.append(copy)
        self._changed()
        return copies

    def _create(
        self,
        type_id: str,
        properties: Mapping[str, Any] | None,
        binding: Binding,
        key: int | None = None,
    ) -> BoundItem:
        item = BoundItem(type_id, properties, binding, self)
        item.key = next(self._keys) if key is None else key
        item.setEnabled(not self.editing)
        item.setAutoFillBackground(True)  # 重疊時下方的文字不透出來
        item.written.connect(lambda: self._sync_others(item))
        item.written.connect(self.written)
        if self._execution is not None:
            item.attach(self._execution)  # 單位在連結後才知道，會影響需要的大小
        return item

    def _discard(self, item: BoundItem) -> None:
        self.editor.forget(item)
        item.detach()
        self.items.remove(item)
        item.hide()
        item.deleteLater()

    def _changed(self) -> None:
        """元件的增減或更換已完成。"""
        self._restack()
        self.commit()
        self.items_changed.emit()

    def _restack(self) -> None:
        """前後順序和 ``items`` 相同，後面的在上方。"""
        for item in self.items:
            item.show()
            item.raise_()
        self.editor.raise_()
        self.fit()

    # --- 復原 ---

    def _states(self) -> tuple[ItemState, ...]:
        return tuple(
            ItemState(i.key, SavedItem(i.type_id, i.given, i.binding, i.place)) for i in self.items
        )

    def _amend(self) -> None:
        """元件自動加大不是使用者的操作：不算一步，也不算需要存檔的改變。"""
        clean = not self.modified
        self._history[self._now] = self._states()
        if clean:
            self._saved = self.contents

    def commit(self) -> None:
        """把目前的樣子記為一步；沒有改變時不記。"""
        states = self._states()
        if states == self._history[self._now]:
            return
        self._history = [*self._history[: self._now + 1], states][-_HISTORY - 1 :]
        self._now = len(self._history) - 1
        self.history_changed.emit()

    def relocate(self, moves: Moves) -> None:
        """模型中模組的路徑改變，綁定跟著改用新的路徑；由模型復原，因此不算面板的一步。

        復原紀錄也一起改，面板復原到任何一步時都對應目前的模型。面板檔的內容則不同了，須再存檔。
        元件要到下次 ``set_execution`` 才重新連結。
        """

        def move(state: ItemState) -> ItemState:
            binding = relocated(state.saved.binding, moves)
            return replace(state, saved=replace(state.saved, binding=binding))

        self.editor.cancel()
        self._history = [tuple(map(move, states)) for states in self._history]
        for item in self.items:
            item.binding = relocated(item.binding, moves)
        self.history_changed.emit()

    @property
    def contents(self) -> tuple[SavedItem, ...]:
        """目前的內容；拖曳中的位置還不算。"""
        return tuple(state.saved for state in self._history[self._now])

    @property
    def modified(self) -> bool:
        return self.contents != self._saved

    def mark_saved(self) -> None:
        self._saved = self.contents
        self.history_changed.emit()

    def mark_unsaved(self) -> None:
        """目前的內容還沒有對應的檔案，例如模型已改存成其他名稱。"""
        self._saved = None
        self.history_changed.emit()

    @property
    def can_undo(self) -> bool:
        return self._now > 0

    @property
    def can_redo(self) -> bool:
        return self._now < len(self._history) - 1

    def undo(self) -> None:
        if self.can_undo:
            self._go(-1)

    def redo(self) -> None:
        if self.can_redo:
            self._go(1)

    def _go(self, step: int) -> None:
        self.editor.cancel()
        before = {state.key: state for state in self._states()}
        self._now += step
        wanted = self._history[self._now]
        keys = {state.key for state in wanted}
        for item in [item for item in self.items if item.key not in keys]:
            self._discard(item)
        kept = {item.key: item for item in self.items}
        self.items, changed = [], []
        for state in wanted:
            saved = state.saved
            item = kept.get(state.key) or self._create(
                saved.type_id, saved.properties, saved.binding, state.key
            )
            self.items.append(item)
            self.place(item, saved.place)
            self._grow(item)
            if before.get(state.key) != state:
                changed.append(item)
        self._amend()  # 換過模型時，元件可能需要更大的空間
        self._restack()
        self.items_changed.emit()
        self.history_changed.emit()
        if self.editing and changed:
            self.editor.select(changed)
            self.editor.settled.emit()  # 讓擁有者捲動到看得見的位置

    # --- 擺放 ---

    @property
    def editing(self) -> bool:
        return not self.editor.isHidden()

    def set_editing(self, editing: bool) -> None:
        if editing == self.editing:
            return
        self.editor.cancel()
        self.editor.select([])
        for item in self.items:
            item.setEnabled(not editing)  # 按住中的按鈕會放開
        self.editor.setVisible(editing)
        if editing:
            self.editor.raise_()
            self.editor.setFocus()
        self.update()

    def place(self, item: BoundItem, rect: Rect) -> None:
        item.place = rect
        item.setGeometry(rect.x, rect.y, rect.width, rect.height)

    def fit(self, *, shrink: bool = True) -> None:
        """讓面板容納所有元件，超出畫面時才能捲動。"""
        width = max((item.place.right for item in self.items), default=0) + CELL
        height = max((item.place.bottom for item in self.items), default=0) + CELL
        if not shrink:
            width = max(width, self.minimumWidth())
            height = max(height, self.minimumHeight())
        self.setMinimumSize(width, height)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.editor.setGeometry(self.rect())

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        if not self.editing:
            return
        painter = QPainter(self)
        color = QColor(self.palette().windowText().color())
        color.setAlpha(70)
        painter.setPen(color)
        step, area = 2 * CELL, event.rect()  # 每格都畫會太密
        painter.drawPoints(
            [
                QPoint(x, y)
                for x in range(area.left() // step * step, area.right() + 1, step)
                for y in range(area.top() // step * step, area.bottom() + 1, step)
            ]
        )

    # --- 模型 ---

    def set_execution(self, execution: Execution | None) -> None:
        """換成另一個模型的執行；None 表示沒有模型。"""
        self.editor.cancel()
        self._execution = execution
        for item in self.items:
            if execution is None:
                item.detach()
            else:
                item.attach(execution)
                self._grow(item)
        self._amend()
        self.fit()
        self.refresh()

    def _grow(self, item: BoundItem) -> None:
        """單位改變後可能需要更大的空間。"""
        place, (width, height) = item.place, item.minimum
        if width > place.width or height > place.height:
            size = max(width, place.width), max(height, place.height)
            self.place(item, Rect(place.x, place.y, *size))

    def refresh(self) -> None:
        if self._execution is not None:
            values = self._execution.latest[1]
            for item in self.items:
                item.show_signals(values)

    def _sync_others(self, source: BoundItem) -> None:
        """同一個模組的其他元件可能綁定相同的參數，跟著更新。"""
        for item in self.items:
            if item is not source and source.binding.block_id in item.binding.block_ids:
                item.sync()

    def sync(self) -> None:
        """參數由面板以外的地方改變後，更新所有輸入元件。"""
        for item in self.items:
            item.sync()
