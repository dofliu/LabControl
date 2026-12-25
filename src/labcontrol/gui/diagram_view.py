"""方塊圖的畫面：模組圖形、連線與格線，以及平移、縮放、選取與移動。

外觀完全由模組的規格產生，不為個別模組寫專用的圖形。大小與位置的計算在 ``apps/diagram.py``。
"""

from __future__ import annotations

import html
import math
from collections.abc import Sequence

from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDragMoveEvent,
    QDropEvent,
    QFontMetricsF,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPolygonF,
    QResizeEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from labcontrol.apps.diagram import (
    GRID,
    WIDTH,
    block_height,
    dropped,
    free_spot,
    link_path,
    moved,
    place_missing,
    port_captions,
    port_offset,
)
from labcontrol.core.block import Block
from labcontrol.core.errors import LabControlError, visible
from labcontrol.core.model import POSITION_LIMIT, Connection, Model, Node, Point
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.spec import PortSpec
from labcontrol.gui.display_base import sized_font, themed_color
from labcontrol.gui.palette import BLOCK_MIME, BlockPalette

MIN_ZOOM, MAX_ZOOM = 0.05, 4.0
_ZOOM_STEP = 1.25
_MARGIN = 20  # 「全部顯示」時四周的空白
_LABEL_SIZE, _PORT_SIZE = 12, 10  # 字的大小，和模組使用相同的單位
_NAME_WIDTH, _NAME_HEIGHT = 170, 36  # 自動排列的欄距是 180、上下間隔是 40，名稱不會碰到隔壁
_NAME_PIXELS, _MAX_NAME_SIZE = 10, 30  # 縮小時放大名稱，在畫面上維持這個大小，直到放不下
# 小於這些比例時，方塊內的字與名稱已無法辨識，不畫。
_DETAIL_ZOOM, _NAME_ZOOM = 0.55, 0.25
_ARROW = 8
_MIN_DOTS = 8  # 格點在畫面上的最小間隔；太密時改畫較疏的格點
_PALETTE_WIDTH = 150
_HINT = (
    "拖曳移動模組，在空白處拖曳可框選，按住 Ctrl 點選可複選；滾輪縮放，按住中鍵或空白鍵拖曳可平移"
)

_ARROWS = {
    Qt.Key.Key_Left: (-GRID, 0),
    Qt.Key.Key_Right: (GRID, 0),
    Qt.Key.Key_Up: (0, -GRID),
    Qt.Key.Key_Down: (0, GRID),
}


def _blend(palette: QPalette, weight: float) -> QColor:
    """文字色與底色的混合，淺色與深色背景都適用。"""
    text = palette.color(QPalette.ColorRole.Text)
    base = palette.color(QPalette.ColorRole.Base)
    pairs = zip(text.getRgb()[:3], base.getRgb()[:3], strict=True)
    return QColor(*(round(a * weight + b * (1 - weight)) for a, b in pairs))


class BlockItem(QGraphicsItem):
    """一個模組。大小、埠與文字都來自模組的規格。"""

    def __init__(self, node: Node, connected: set[str]) -> None:
        super().__init__()
        self.block_id = node.id
        self._block, self._problem = node.block, node.problem
        self._connected = connected  # 已經連接的埠
        self._captions = {side: port_captions(node.block, output=side) for side in (False, True)}
        self._title = visible(node.block.spec.label if node.problem is None else node.type_id)
        self._name = visible(node.name)
        self._height = block_height(node.block)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.setToolTip(_describe(node))

    @property
    def body(self) -> QRectF:
        return QRectF(0, 0, WIDTH, self._height)

    def boundingRect(self) -> QRectF:
        side = (_NAME_WIDTH - WIDTH) / 2
        return self.body.adjusted(-side, -2, side, 2 + _NAME_HEIGHT)

    def shape(self) -> QPainterPath:
        path = QPainterPath()  # 名稱不接受點選，才不會擋住旁邊的模組
        path.addRect(self.body)
        return path

    def paint(self, painter: QPainter, option, widget: QWidget | None = None) -> None:
        palette = widget.palette() if widget is not None else QApplication.palette()
        text = palette.color(QPalette.ColorRole.Text)
        border, width, style = _blend(palette, 0.7), 1.2, Qt.PenStyle.SolidLine
        if self._problem is not None:
            border, width, style = themed_color("red", palette), 1.6, Qt.PenStyle.DashLine
        if self.isSelected():
            border, width = palette.color(QPalette.ColorRole.Highlight), 2.6
        painter.setPen(QPen(border, width, style))
        painter.setBrush(_blend(palette, 0.05))
        painter.drawRoundedRect(self.body, 4, 4)

        zoom = painter.worldTransform().m11()  # 不含螢幕的縮放比例
        detailed = zoom >= _DETAIL_ZOOM
        left = self._draw_ports(painter, palette, self._block.input_ports, False, detailed)
        right = self._draw_ports(painter, palette, self._block.output_ports, True, detailed)
        painter.setPen(text)
        if detailed:
            painter.setFont(sized_font(QApplication.font(), _LABEL_SIZE))
            flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWrapAnywhere
            painter.drawText(self.body.adjusted(left + 4, 2, -right - 4, -2), flags, self._title)
        if zoom >= _NAME_ZOOM:
            size = min(max(_LABEL_SIZE, _NAME_PIXELS / zoom), _MAX_NAME_SIZE)
            painter.setFont(sized_font(QApplication.font(), size))
            name = painter.fontMetrics().elidedText(
                self._name, Qt.TextElideMode.ElideRight, _NAME_WIDTH
            )
            area = QRectF((WIDTH - _NAME_WIDTH) / 2, self._height + 2, _NAME_WIDTH, _NAME_HEIGHT)
            flags = Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop
            painter.drawText(area, flags, name)

    def _draw_ports(
        self,
        painter: QPainter,
        palette: QPalette,
        ports: Sequence[PortSpec],
        output: bool,
        detailed: bool,
    ) -> float:
        """畫出一側的埠，回傳埠名稱占用的寬度。"""
        color = _blend(palette, 0.7)
        painter.setPen(QPen(color, 1.2))
        for port in ports:
            if port.name not in self._connected:  # 已連接的由連線表示
                x, y = port_offset(self._block, port.name, output=output)
                tip = x + (6 if output else 0)
                points = [QPointF(tip - 6, y - 4), QPointF(tip, y), QPointF(tip - 6, y + 4)]
                painter.drawPolyline(QPolygonF(points))
        captions = self._captions[output]
        if not detailed or not any(captions):
            return 0
        font = sized_font(QApplication.font(), _PORT_SIZE)
        painter.setFont(font)
        painter.setPen(_blend(palette, 0.8))
        metrics = QFontMetricsF(font)
        captions = [
            metrics.elidedText(visible(caption), Qt.TextElideMode.ElideRight, WIDTH * 0.42)
            for caption in captions
        ]
        used = max(metrics.horizontalAdvance(caption) for caption in captions)
        side = Qt.AlignmentFlag.AlignRight if output else Qt.AlignmentFlag.AlignLeft
        for port, caption in zip(ports, captions, strict=True):
            y = port_offset(self._block, port.name, output=output).y
            area = QRectF(WIDTH - used - 5 if output else 5, y - 10, used + 1, 20)
            painter.drawText(area, side | Qt.AlignmentFlag.AlignVCenter, caption)
        return used + 3

    # 選取由 Qt 處理；移動由場景處理，才能讓所有選取的模組一起對齊格線。

    def mousePressEvent(self, event) -> None:
        super().mousePressEvent(event)
        if event.button() is Qt.MouseButton.LeftButton:
            self.scene().press(self, event.scenePos())

    def mouseMoveEvent(self, event) -> None:
        distance = event.screenPos() - event.buttonDownScreenPos(Qt.MouseButton.LeftButton)
        far = distance.manhattanLength() >= QApplication.startDragDistance()
        self.scene().drag_to(event.scenePos(), far)

    def mouseReleaseEvent(self, event) -> None:
        if not self.scene().release():  # 移動之後不可再改變選取
            super().mouseReleaseEvent(event)


class LinkItem(QGraphicsItem):
    """一條連線。``broken`` 表示有一端的埠已經不存在。"""

    def __init__(self, link: Connection, broken: bool) -> None:
        super().__init__()
        self.link, self.broken = link, broken
        self.points: list[Point] = []
        self.setZValue(-1)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

    def set_points(self, points: list[Point]) -> None:
        self.prepareGeometryChange()
        self.points = points
        self.update()

    def boundingRect(self) -> QRectF:
        polygon = QPolygonF([QPointF(*point) for point in self.points])
        return polygon.boundingRect().adjusted(-_ARROW, -_ARROW, _ARROW, _ARROW)

    def paint(self, painter: QPainter, option, widget: QWidget | None = None) -> None:
        palette = widget.palette() if widget is not None else QApplication.palette()
        color = themed_color("red", palette) if self.broken else _blend(palette, 0.7)
        style = Qt.PenStyle.DashLine if self.broken else Qt.PenStyle.SolidLine
        painter.setPen(QPen(color, 1.4, style))
        painter.drawPolyline(QPolygonF([QPointF(*point) for point in self.points]))
        x, y = self.points[-1]
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        corners = [QPointF(x, y), QPointF(x - _ARROW, y - 4), QPointF(x - _ARROW, y + 4)]
        painter.drawPolygon(QPolygonF(corners))


class DiagramScene(QGraphicsScene):
    """方塊圖的內容。移動完成時才寫入模型，拖曳途中可以取消。"""

    added = Signal()  # 模型增加了模組

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        # 固定且夠大的範圍：由內容決定時，拖曳模組會讓畫面跟著跳動。
        limit = POSITION_LIMIT + 100_000
        self.setSceneRect(-limit, -limit, 2 * limit, 2 * limit)
        self.model: Model | None = None
        self.blocks: dict[str, BlockItem] = {}
        self.links: list[LinkItem] = []
        self._pressed: tuple[str, QPointF] | None = None
        self._starts: dict[str, Point] = {}  # 移動前的位置；空的表示沒有在移動

    def set_model(self, model: Model | None) -> None:
        self._pressed, self._starts = None, {}
        self.blocks, self.links = {}, []
        self.clear()
        self.model = model
        if model is None:
            return
        place_missing(model)
        connected: dict[str, set[str]] = {node.id: set() for node in model.nodes}
        for link in model.connections:
            for ref in link:
                connected[ref.block_id].add(ref.port)
        for node in model.nodes:
            self._show_block(node, connected[node.id])
        for link in model.connections:
            source, target = (model.node(ref.block_id).block for ref in link)
            broken = link.source.port not in [p.name for p in source.output_ports] or (
                link.target.port not in [p.name for p in target.input_ports]
            )
            item = LinkItem(link, broken)
            item.set_points(link_path(model, self._shown(link), link))
            self.links.append(item)
            self.addItem(item)

    def _show_block(self, node: Node, connected: set[str]) -> BlockItem:
        item = self.blocks[node.id] = BlockItem(node, connected)
        item.setPos(*self.model.position(node.id))
        self.addItem(item)
        return item

    def add_block(self, type_id: str, center: QPointF, *, avoid: bool = False) -> BlockItem:
        """在 ``center`` 加入一個模組並只選取它；``avoid`` 表示避開已有的模組。

        無法建立時丟出錯誤，模型與畫面都不變。
        """
        self.cancel()
        block_id = self.model.add(type_id)
        node = self.model.node(block_id)
        point = dropped(node.block, center.x(), center.y())
        if avoid:
            point = free_spot(self.model, node.block, point)
        self.model.place({block_id: point})
        item = self._show_block(node, set())
        self.clearSelection()
        item.setSelected(True)
        self.added.emit()
        return item

    @property
    def selection(self) -> list[str]:
        """選取的模組，依加入模型的順序。"""
        return [block_id for block_id, item in self.blocks.items() if item.isSelected()]

    def select_all(self) -> None:
        for item in self.blocks.values():
            item.setSelected(True)

    def _shown(self, link: Connection) -> dict[str, Point]:
        """連線兩端的模組在畫面上的位置；移動途中和模型不同。"""
        positions = {}
        for ref in link:
            pos = self.blocks[ref.block_id].pos()
            positions[ref.block_id] = Point(int(pos.x()), int(pos.y()))
        return positions

    def _show_at(self, positions: dict[str, Point]) -> None:
        for block_id, point in positions.items():
            self.blocks[block_id].setPos(*point)
        for item in self.links:
            if any(ref.block_id in positions for ref in item.link):
                item.set_points(link_path(self.model, self._shown(item.link), item.link))

    # --- 移動 ---

    def press(self, item: BlockItem, at: QPointF) -> None:
        self._pressed = item.block_id, at

    def drag_to(self, at: QPointF, far: bool) -> None:
        """``far`` 表示已超過開始拖曳的距離，點選時的輕微晃動才不會移動模組。"""
        if self._pressed is None:
            return
        anchor, begin = self._pressed
        if not self._starts:
            if not far:
                return
            self.blocks[anchor].setSelected(True)  # 按住 Ctrl 拖曳還沒選取的模組
            self._starts = {i: self.model.position(i) for i in self.selection}
        offset = at - begin
        self._show_at(moved(self._starts, anchor, offset.x(), offset.y()))

    def release(self) -> bool:
        """放開滑鼠：把新的位置寫入模型。回傳這次按下是否用來移動，包含已經取消的。"""
        used = self._pressed is None or bool(self._starts)
        if self._starts:
            shown = {i: self.blocks[i].pos() for i in self._starts}
            self.model.place({i: (int(p.x()), int(p.y())) for i, p in shown.items()})
        self._pressed, self._starts = None, {}
        return used

    def cancel(self) -> bool:
        """放棄這次移動，回到原本的位置；沒有在移動時回傳 False。"""
        if not self._starts:
            return False
        self._show_at(self._starts)
        self._pressed, self._starts = None, {}
        return True

    def nudge(self, dx: int, dy: int) -> None:
        """以鍵盤移動選取的模組。拖曳途中不處理。"""
        chosen = self.selection
        if not chosen or self._starts:
            return
        starts = {i: self.model.position(i) for i in chosen}
        positions = moved(starts, chosen[0], dx, dy)
        self.model.place(positions)
        self._show_at(positions)


class DiagramCanvas(QGraphicsView):
    """可以平移與縮放的畫布。"""

    zoom_changed = Signal()
    failed = Signal(str, object)  # 標題與錯誤

    def __init__(self) -> None:
        super().__init__()
        self.editable = True  # 執行中不可增加模組
        self._ghost: tuple[QPointF, Block] | None = None  # 拖曳中的模組與它的中心
        self.diagram = DiagramScene(self)
        self.setScene(self.diagram)
        self.setAccessibleName("方塊圖")
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        # 範圍遠大於內容，捲軸沒有參考價值；以平移與「全部顯示」代替。
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._fitted = True  # 使用者還沒有改變畫面，視窗大小改變時重新配合
        self._space = False
        self._pan: QPoint | None = None

    @property
    def zoom(self) -> float:
        return self.transform().m11()

    def set_model(self, model: Model | None) -> None:
        self._stop_pan()
        self.diagram.set_model(model)
        self.fit()

    def fit(self) -> None:
        """顯示全部的模組；模組少時不放大。"""
        self._fitted = True
        area = self.diagram.itemsBoundingRect()
        margin = 2 * _MARGIN
        width, height = self.viewport().width() - margin, self.viewport().height() - margin
        scale = 1.0
        if not area.isEmpty():
            scale = min(width / area.width(), height / area.height(), 1.0)
        self.resetTransform()
        scale = max(scale, MIN_ZOOM)
        self.scale(scale, scale)
        self.centerOn(area.center())
        self.zoom_changed.emit()

    def zoom_by(self, factor: float, at: QPointF | None = None) -> None:
        """縮放，``at`` 在畫面上的位置不變；省略時是畫面中央。"""
        at = QPointF(self.viewport().rect().center()) if at is None else at
        target = min(max(self.zoom * factor, MIN_ZOOM), MAX_ZOOM)
        inverse, _ = self.viewportTransform().inverted()
        fixed = inverse.map(at)
        self.setTransform(self.transform().fromScale(target, target))
        shift = self.viewportTransform().map(fixed) - at
        self._scroll(round(shift.x()), round(shift.y()))
        self._fitted = False
        self.zoom_changed.emit()

    # --- 加入模組 ---

    def add_block(self, type_id: str, at: QPointF | None = None) -> None:
        """在畫面上的 ``at`` 加入模組；省略時放在畫面中央附近的空位。"""
        if not self.editable or self.diagram.model is None:
            return
        where = QPointF(self.viewport().rect().center()) if at is None else at
        inverse, _ = self.viewportTransform().inverted()
        try:
            item = self.diagram.add_block(type_id, inverse.map(where), avoid=at is None)
        except LabControlError as found:
            # 拖放結束後才顯示對話框，否則拖放的處理會停在中途。
            error = found
            QTimer.singleShot(0, self, lambda: self.failed.emit("無法加入模組", error))
            return
        self._fitted = False
        if at is None:
            self.ensureVisible(item, _MARGIN, _MARGIN)

    def _dragged(self, event: QDropEvent) -> str | None:
        """拖曳的內容是可以加入的模組時，回傳類型代號。"""
        model = self.diagram.model
        if not self.editable or model is None or not event.mimeData().hasFormat(BLOCK_MIME):
            return None
        type_id = bytes(event.mimeData().data(BLOCK_MIME).data()).decode(errors="replace")
        return type_id if type_id in model.registry else None

    def _set_ghost(self, ghost: tuple[QPointF, Block] | None) -> None:
        self._ghost = ghost
        self.viewport().update()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        type_id = self._dragged(event)
        if type_id is None:
            event.ignore()
            return
        cls = self.diagram.model.registry.get(type_id)
        try:
            self._set_ghost((self.mapToScene(event.position().toPoint()), cls(cls.spec.label)))
        except Exception:  # 外掛的模組無法建立；放下時才說明原因
            self._set_ghost(None)
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if self._dragged(event) is None:
            self._set_ghost(None)
            event.ignore()
            return
        if self._ghost is not None:
            self._set_ghost((self.mapToScene(event.position().toPoint()), self._ghost[1]))
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self._set_ghost(None)

    def dropEvent(self, event: QDropEvent) -> None:
        self._set_ghost(None)
        type_id = self._dragged(event)
        if type_id is None:
            event.ignore()
            return
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()
        self.setFocus()  # 接著可以用方向鍵調整位置
        self.add_block(type_id, event.position())

    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:
        """拖曳中的模組會放在哪裡。"""
        if self._ghost is None:
            return
        center, block = self._ghost
        corner = dropped(block, center.x(), center.y())
        painter.setPen(
            QPen(self.palette().color(QPalette.ColorRole.Highlight), 1.6, Qt.PenStyle.DashLine)
        )
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(QRectF(*corner, WIDTH, block_height(block)), 4, 4)

    def _scroll(self, dx: int, dy: int) -> None:
        for bar, distance in ((self.horizontalScrollBar(), dx), (self.verticalScrollBar(), dy)):
            bar.setValue(bar.value() + distance)

    def _stop_pan(self) -> None:
        self._pan = None
        self._show_cursor()

    def _show_cursor(self) -> None:
        if self._pan is not None:
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
        elif self._space:
            self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.viewport().unsetCursor()

    # --- 事件 ---

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        palette = self.palette()
        painter.fillRect(rect, palette.color(QPalette.ColorRole.Base))
        step = GRID
        while step * self.zoom < _MIN_DOTS:
            step *= 5
        xs = range(math.floor(rect.left() / step) * step, math.ceil(rect.right()) + 1, step)
        ys = range(math.floor(rect.top() / step) * step, math.ceil(rect.bottom()) + 1, step)
        pen = QPen(_blend(palette, 0.3), 1)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.drawPoints(QPolygonF([QPointF(x, y) for x in xs for y in ys]))

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._fitted:
            self.fit()

    def wheelEvent(self, event: QWheelEvent) -> None:
        turned = event.angleDelta().y()
        if turned:
            self.zoom_by(_ZOOM_STEP ** (turned / 120), event.position())
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        middle = event.button() is Qt.MouseButton.MiddleButton
        left = event.button() is Qt.MouseButton.LeftButton
        if event.buttons() == event.button() and (middle or (left and self._space)):
            self._pan = event.position().toPoint()
            self._show_cursor()
        elif self._pan is None and left:  # 其他按鍵還沒有功能，也不可清除選取
            self._fitted = False
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._pan is None:
            super().mouseMoveEvent(event)
            return
        at = event.position().toPoint()
        self._scroll(self._pan.x() - at.x(), self._pan.y() - at.y())
        self._pan = at
        self._fitted = False

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._pan is None:
            super().mouseReleaseEvent(event)
        elif event.buttons() == Qt.MouseButton.NoButton:
            self._stop_pan()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        plain = not event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        if event.matches(QKeySequence.StandardKey.SelectAll):
            self.diagram.select_all()
        elif event.matches(QKeySequence.StandardKey.ZoomIn):
            self.zoom_by(_ZOOM_STEP)
        elif event.matches(QKeySequence.StandardKey.ZoomOut):
            self.zoom_by(1 / _ZOOM_STEP)
        elif plain and event.key() in _ARROWS:
            self._nudge(*_ARROWS[event.key()])
        elif plain and event.key() == Qt.Key.Key_Home:
            self.fit()
        elif plain and event.key() == Qt.Key.Key_Escape:
            if not self.diagram.cancel():
                self.diagram.clearSelection()
        elif plain and event.key() == Qt.Key.Key_Space:
            self._space = True
            self._show_cursor()
        else:
            event.ignore()  # 沒有使用的按鍵交給上層

    def _nudge(self, dx: int, dy: int) -> None:
        self.diagram.nudge(dx, dy)
        chosen = self.diagram.selection
        if chosen:
            self._fitted = False
            self.ensureVisible(self.diagram.blocks[chosen[0]], _MARGIN, _MARGIN)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space = False
            self._show_cursor()
        else:
            event.ignore()

    def focusOutEvent(self, event) -> None:
        super().focusOutEvent(event)
        self._space = False  # 在別處放開空白鍵時不會收到通知
        self._show_cursor()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() is QEvent.Type.PaletteChange:
            self.viewport().update()


class DiagramView(QWidget):
    """主視窗中的方塊圖：模組面板、畫布與縮放按鈕。"""

    edited = Signal()  # 模型的內容改變；只移動位置時不發出
    failed = Signal(str, object)  # 標題與錯誤，由主視窗顯示

    def __init__(self, registry: BlockRegistry, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.canvas = DiagramCanvas()
        self.canvas.failed.connect(self.failed)
        self.canvas.diagram.added.connect(self.edited)
        self.palette_view = BlockPalette(registry)
        self.palette_view.chosen.connect(self.canvas.add_block)
        self.palette_button = QPushButton("模組面板")
        self.palette_button.setCheckable(True)
        self.palette_button.setChecked(True)
        self.palette_button.setToolTip("顯示或隱藏模組面板")
        self.palette_button.toggled.connect(self.palette_view.setVisible)
        self.fit_button = QPushButton("全部顯示")
        self.fit_button.setToolTip("縮放到看得見所有模組（Home）")
        self.fit_button.clicked.connect(self.canvas.fit)
        self.out_button = QPushButton("縮小")
        self.out_button.setToolTip("縮小（Ctrl+-）")
        self.out_button.clicked.connect(lambda: self.canvas.zoom_by(1 / _ZOOM_STEP))
        self.in_button = QPushButton("放大")
        self.in_button.setToolTip("放大（Ctrl++）")
        self.in_button.clicked.connect(lambda: self.canvas.zoom_by(_ZOOM_STEP))
        self.zoom_label = QLabel()
        bar = QHBoxLayout()
        for widget in (
            self.palette_button,
            self.fit_button,
            self.out_button,
            self.in_button,
            self.zoom_label,
        ):
            bar.addWidget(widget)
        bar.addStretch(1)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.addWidget(self.palette_view)
        self.splitter.addWidget(self.canvas)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([_PALETTE_WIDTH, 4 * _PALETTE_WIDTH])
        self.splitter.setChildrenCollapsible(False)  # 以按鈕隱藏，才找得回來
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addLayout(bar)
        layout.addWidget(self.splitter, 1)
        layout.addWidget(self.hint)
        self._show_hint()
        self.canvas.zoom_changed.connect(self._show_zoom)
        self._show_zoom()

    def set_model(self, model: Model | None) -> None:
        """顯示模型；還沒有位置的模組會自動排列。"""
        self.canvas.set_model(model)

    def set_editable(self, editable: bool) -> None:
        """執行中不可加入模組；移動位置不受影響。"""
        if editable != self.canvas.editable:
            self.canvas.editable = editable
            self._show_hint()

    def _show_hint(self) -> None:
        warning = "" if self.canvas.editable else "執行中不能加入模組，須先停止。"
        self.hint.setText(f"{warning}{_HINT}。加入的模組與移動後的位置目前不能存檔。")

    def _show_zoom(self) -> None:
        self.zoom_label.setText(f"{self.canvas.zoom:.0%}")
        self.out_button.setEnabled(self.canvas.zoom > MIN_ZOOM)
        self.in_button.setEnabled(self.canvas.zoom < MAX_ZOOM)


def _describe(node: Node) -> str:
    """滑鼠停留時的說明。內容可能來自別人的檔案，不可被當成 HTML。"""
    if node.problem is not None:
        lines = [node.name, str(node.problem)]
    else:
        spec = node.block.spec
        lines = [f"{node.name}（{spec.label}）", spec.description]
        for title, ports in (("輸入", node.block.input_ports), ("輸出", node.block.output_ports)):
            for port in ports:
                unit = f"，單位 {port.unit}" if port.unit not in (None, "1") else ""
                lines.append(f"{title}：{port.label}（{port.name}）{unit}")
    return "<br>".join(html.escape(visible(line)).replace("\n", "<br>") for line in lines)
