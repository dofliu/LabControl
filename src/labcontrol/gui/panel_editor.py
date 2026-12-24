"""面板的編輯層：蓋在元件上方，以滑鼠與鍵盤選取、移動、縮放與刪除元件。

修改與複製需要對話框或畫面寬度，因此只發出訊號，由擁有者處理。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QApplication, QWidget

from labcontrol.apps.layout import CELL, Rect, arrange, moved, needed, resized, snap

if TYPE_CHECKING:
    from labcontrol.gui.panel import BoundItem, Panel

_HANDLE = 9  # 控制點的邊長（點）；畫在元件內側，靠近面板邊緣時也看得到
_ARROWS = {
    Qt.Key.Key_Left: (-CELL, 0),
    Qt.Key.Key_Right: (CELL, 0),
    Qt.Key.Key_Up: (0, -CELL),
    Qt.Key.Key_Down: (0, CELL),
}
_CURSORS = {
    (-1, -1): Qt.CursorShape.SizeFDiagCursor,
    (1, 1): Qt.CursorShape.SizeFDiagCursor,
    (-1, 1): Qt.CursorShape.SizeBDiagCursor,
    (1, -1): Qt.CursorShape.SizeBDiagCursor,
    (-1, 0): Qt.CursorShape.SizeHorCursor,
    (1, 0): Qt.CursorShape.SizeHorCursor,
    (0, -1): Qt.CursorShape.SizeVerCursor,
    (0, 1): Qt.CursorShape.SizeVerCursor,
}
_COMMANDS = {  # 和 Ctrl 一起按；第二項為是否同時按住 Shift
    (Qt.Key.Key_A, False): "all",
    (Qt.Key.Key_D, False): "duplicate",
    (Qt.Key.Key_Z, False): "undo",
    (Qt.Key.Key_Z, True): "redo",
    (Qt.Key.Key_Y, False): "redo",
}
_ADD = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier


@dataclass
class _Drag:
    start: QPoint
    item: BoundItem | None  # 按下的元件；None 表示由空白處框選
    edges: tuple[int, int] | None  # 拖動的控制點
    origins: list[tuple[BoundItem, Rect]]
    kept: list[BoundItem]  # 框選前已選取的元件
    point: QPoint
    active: bool = False  # 移動超過一小段距離才算拖曳，點選時手抖不會移動元件


class PanelEditor(QWidget):
    selection_changed = Signal()
    settled = Signal()  # 位置或大小的一次改變已完成
    edit_requested = Signal()  # 修改選取的元件
    duplicate_requested = Signal()  # 複製選取的元件

    def __init__(self, panel: Panel) -> None:
        super().__init__(panel)
        self._panel = panel
        self._drag: _Drag | None = None
        self.selection: list[BoundItem] = []  # 依選取的順序
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAccessibleName("面板編輯區")
        self.hide()

    # --- 選取 ---

    def select(self, items: Iterable[BoundItem]) -> None:
        chosen = list(dict.fromkeys(items))
        if chosen != self.selection:
            self.selection = chosen
            self.selection_changed.emit()
        self.update()

    def forget(self, item: BoundItem) -> None:
        """元件即將移除。"""
        self.cancel()
        self.select(other for other in self.selection if other is not item)

    def cancel(self) -> bool:
        """放棄進行中的拖曳，回到開始時的樣子。"""
        drag, self._drag = self._drag, None
        if drag is None:
            return False
        for item, rect in drag.origins:
            self._panel.place(item, rect)
        if drag.item is None:
            self.select(drag.kept)
        self._finish()
        return True

    # --- 動作 ---

    def arrange(self, command: str) -> None:
        self.cancel()
        items = self.selection
        if len(items) < needed(command):
            return
        minimums = [item.minimum for item in items]
        self._place(arrange(command, [item.place for item in items], minimums))

    def delete(self) -> None:
        self.cancel()
        if self.selection:
            self._panel.remove(*self.selection)

    def _place(self, rects: Iterable[Rect]) -> None:
        for item, rect in zip(self.selection, rects, strict=True):
            self._panel.place(item, rect)
        self._finish()

    def _finish(self) -> None:
        self._panel.fit()
        self._panel.commit()
        self.update()
        self.settled.emit()

    # --- 滑鼠 ---

    def _item_at(self, point: QPoint) -> BoundItem | None:
        # 後加入的在上方。
        return next((i for i in reversed(self._panel.items) if i.geometry().contains(point)), None)

    def handles(self) -> dict[tuple[int, int], QRect]:
        """只選取一個元件時的八個控制點。"""
        if len(self.selection) != 1:
            return {}
        rect = self.selection[0].geometry()
        found = {}
        for horizontal, vertical in _CURSORS:
            x = rect.x() + (rect.width() - _HANDLE) * (horizontal + 1) // 2
            y = rect.y() + (rect.height() - _HANDLE) * (vertical + 1) // 2
            found[horizontal, vertical] = QRect(x, y, _HANDLE, _HANDLE)
        return found

    def _edges_at(self, point: QPoint) -> tuple[int, int] | None:
        reach = 2  # 控制點很小，稍微偏離也算
        for edges, rect in self.handles().items():
            if rect.adjusted(-reach, -reach, reach, reach).contains(point):
                return edges
        return None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._drag is not None:
            return
        point = event.position().toPoint()
        adding = bool(event.modifiers() & _ADD)
        edges = None if adding else self._edges_at(point)
        item = self.selection[0] if edges else self._item_at(point)
        kept = self.selection if adding else []
        if item is None:
            self.select(kept)
        elif adding:
            if item in kept:
                self.select(other for other in kept if other is not item)
                return
            self.select([*kept, item])
        elif item not in self.selection:
            self.select([item])
        origins = [] if item is None else [(i, i.place) for i in self.selection]
        self._drag = _Drag(point, item, edges, origins, list(kept), point)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        point = event.position().toPoint()
        drag = self._drag
        if drag is None:
            self.setCursor(_CURSORS.get(self._edges_at(point), Qt.CursorShape.ArrowCursor))
            return
        drag.point = point
        offset = point - drag.start
        if not drag.active and offset.manhattanLength() < QApplication.startDragDistance():
            return
        drag.active = True
        if drag.item is None:
            area = QRect(drag.start, point).normalized()
            inside = [i for i in self._panel.items if area.intersects(i.geometry())]
            self.select([*drag.kept, *inside])
        elif drag.edges is not None:
            item, origin = drag.origins[0]
            self._panel.place(
                item, resized(origin, drag.edges, offset.x(), offset.y(), item.minimum)
            )
        else:
            # 按住的元件對齊格線，其他元件跟著移動相同的距離。
            origin = next(rect for item, rect in drag.origins if item is drag.item)
            dx = snap(origin.x + offset.x()) - origin.x
            dy = snap(origin.y + offset.y()) - origin.y
            rects = moved([rect for _, rect in drag.origins], dx, dy)
            for (item, _), rect in zip(drag.origins, rects, strict=True):
                self._panel.place(item, rect)
        # 拖曳中面板只變大；縮小會使捲動位置改變，元件就不在游標下方。
        self._panel.fit(shrink=False)
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        drag = self._drag
        if event.button() != Qt.MouseButton.LeftButton or drag is None:
            return
        self._drag = None
        if drag.active:
            if drag.item is None:
                self.update()
            else:
                self._finish()
        elif drag.item is not None and drag.edges is None and not event.modifiers() & _ADD:
            self.select([drag.item])  # 在複選的元件上點一下，改為只選這一個

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        # 第一次按下已選取元件；複選時的連點仍是兩次點選。
        point = event.position().toPoint()
        left = event.button() == Qt.MouseButton.LeftButton
        if left and not event.modifiers() & _ADD and self._item_at(point) is not None:
            self.cancel()
            self.edit_requested.emit()
        else:
            self.mousePressEvent(event)

    # --- 鍵盤 ---

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key, shift = event.key(), bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if key == Qt.Key.Key_Escape:
            if not self.cancel():
                self.select([])
        elif key in _ARROWS or key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if self._drag is not None or not self.selection:
                return
            if key not in _ARROWS:
                self.delete()
                return
            dx, dy = _ARROWS[key]
            places = [item.place for item in self.selection]
            if shift:
                edges = (int(dx != 0), int(dy != 0))
                self._place(
                    resized(place, edges, dx, dy, item.minimum)
                    for item, place in zip(self.selection, places, strict=True)
                )
            else:
                self._place(moved(places, dx, dy))
        elif key == Qt.Key.Key_Space and self._drag is None:
            self._select_next(-1 if shift else 1)
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if self._drag is None and self.selection:
                self.edit_requested.emit()
        elif event.modifiers() & Qt.KeyboardModifier.ControlModifier and (key, shift) in _COMMANDS:
            if self._drag is None:
                self._command(_COMMANDS[key, shift])
        else:
            super().keyPressEvent(event)

    def _command(self, command: str) -> None:
        if command == "all":
            self.select(self._panel.items)
        elif command == "duplicate":
            if self.selection:
                self.duplicate_requested.emit()
        elif command == "undo":
            self._panel.undo()
        else:
            self._panel.redo()

    def _select_next(self, step: int) -> None:
        items = self._panel.items
        if not items:
            return
        if self.selection:
            position = items.index(self.selection[-1]) + step
        else:
            position = 0 if step > 0 else -1
        self.select([items[position % len(items)]])
        self.settled.emit()  # 讓擁有者捲動到看得見的位置

    # --- 畫面 ---

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange:
            self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        color = self.palette().highlight().color()
        outline = QColor(self.palette().windowText().color())
        outline.setAlpha(90)
        for item in self._panel.items:
            chosen = item in self.selection
            painter.setPen(QPen(color, 2) if chosen else QPen(outline, 1, Qt.PenStyle.DashLine))
            margin = 1 if chosen else 0
            painter.drawRect(item.geometry().adjusted(margin, margin, -1, -1))
        painter.setPen(QPen(self.palette().base().color(), 1))
        for rect in self.handles().values():
            painter.fillRect(rect, color)
            painter.drawRect(rect.adjusted(0, 0, -1, -1))
        if self._drag is not None and self._drag.active and self._drag.item is None:
            painter.setPen(QPen(color, 1))
            color.setAlpha(40)
            painter.setBrush(color)
            painter.drawRect(QRect(self._drag.start, self._drag.point).normalized())
