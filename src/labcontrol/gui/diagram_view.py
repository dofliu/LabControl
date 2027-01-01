"""方塊圖的畫面：模組圖形、連線與格線，以及平移、縮放、選取、移動、連接、刪除、複製、修改與復原。

外觀完全由模組的規格產生，不為個別模組寫專用的圖形。大小與位置的計算在 ``apps/diagram.py``，
連線的走法在 ``apps/routing.py``。
"""

from __future__ import annotations

import html
import math
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QEvent, QMimeData, QPoint, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QContextMenuEvent,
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
    QPainterPathStroker,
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
    QMenu,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from labcontrol.apps.catalog import user_module
from labcontrol.apps.checking import plan_to_check
from labcontrol.apps.clipboard import (
    MIME,
    avoid,
    bounds,
    center_at,
    copy_blocks,
    read_blocks,
)
from labcontrol.apps.diagram import (
    GRID,
    PORT_GAP,
    STUB,
    WIDTH,
    block_height,
    dropped,
    free_spot,
    moved,
    place_missing,
    port_captions,
    port_offset,
)
from labcontrol.apps.history import ModelHistory
from labcontrol.apps.levels import (
    Levels,
    Moves,
    can_enter,
    common_level,
    group,
    moves_into,
    relocate,
)
from labcontrol.apps.routing import junctions, on_path, route_links
from labcontrol.apps.userlibrary import (
    Use,
    UserLibrary,
    UserModule,
    insert,
    save_new,
    save_revision,
    update,
    use_of,
    uses,
)
from labcontrol.core.block import Block
from labcontrol.core.errors import LabControlError, visible
from labcontrol.core.hierarchy import (
    NAME_SEPARATOR,
    SEPARATOR,
    Expanded,
    Inport,
    Outport,
    Subsystem,
    expand,
    is_structure,
    origin,
)
from labcontrol.core.model import (
    POSITION_LIMIT,
    Connection,
    Model,
    ModelError,
    Node,
    Point,
    PortRef,
    block_type,
    has_block_type,
    misplaced_port,
    unused_name,
)
from labcontrol.core.modelfile import SimulationSettings
from labcontrol.core.registry import BlockRegistry
from labcontrol.core.spec import PortSpec
from labcontrol.engine.breakpoints import Breakpoint, Condition
from labcontrol.engine.compiler import Plan
from labcontrol.gui.block_dialog import BlockDialog
from labcontrol.gui.breakpoint_dialog import BreakpointDialog, Target
from labcontrol.gui.breakpoint_item import BreakpointItem
from labcontrol.gui.display_base import sized_font, themed_color
from labcontrol.gui.labels import plain_label
from labcontrol.gui.library_dialog import StoreDialog, UpdateDialog
from labcontrol.gui.palette import BLOCK_MIME, BlockPalette
from labcontrol.gui.probe_item import ProbeItem
from labcontrol.gui.signal_table import format_value
from labcontrol.gui.simulation_dialog import SimulationDialog

MIN_ZOOM, MAX_ZOOM = 0.05, 4.0
_ZOOM_STEP = 1.25
_MARGIN = 20  # 「全部顯示」時四周的空白
_LABEL_SIZE, _PORT_SIZE = 12, 10  # 字的大小，和模組使用相同的單位
_NAME_WIDTH, _NAME_HEIGHT = 170, 36  # 自動排列的欄距是 180、上下間隔是 40，名稱不會碰到隔壁
_NAME_PIXELS, _MAX_NAME_SIZE = 10, 30  # 縮小時放大名稱，在畫面上維持這個大小，直到放不下
# 小於這些比例時，方塊內的字與名稱已無法辨識，不畫。
_DETAIL_ZOOM, _NAME_ZOOM = 0.55, 0.25
_ARROW, _DOT = 8, 3  # 箭頭的長度與分支點的半徑
_MIN_DOTS = 8  # 格點在畫面上的最小間隔；太密時改畫較疏的格點
_PALETTE_WIDTH = 150
_LINK_REACH = 10  # 點選連線時可接受的寬度
# 埠可以拉出連線的範圍：往方塊內只有一小段，其餘用來移動模組；往外縮小時加大。
_PORT_INSIDE, _PORT_OUTSIDE = 8, 12
_PORT_PIXELS, _PORT_SIDE_PIXELS = 8, 6  # 在畫面上的最小範圍：往外與上下
_NOTICE_MARGIN = 8
EXTERNAL = "由控制板計算，電腦沒有這個數值；改回由電腦計算後才能使用"
_BUTTON_PAD = 26  # 短的按鈕在文字以外的寬度
_NOTICE_MS = 6000  # 不能連接或貼上的說明保留的時間
_HINT = (
    "由埠或連線拖曳到另一個埠可連接，拖曳方塊可移動，雙擊可修改參數或進入子系統，選取後按 Delete 刪除；在空白處拖曳可框選，"
    "按住 Ctrl 點選可複選，按右鍵可複製、貼上與建立子系統；選取連線後按 P 可顯示目前數值，按 B 可設定斷點，按 M 可加到操作面板；滾輪縮放，按住中鍵或空白鍵拖曳可平移"
)

_UNDO_KEYS = {  # 和操作面板使用相同的按鍵
    (Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier): -1,
    (Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier): 1,
    (
        Qt.Key.Key_Z,
        Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
    ): 1,
}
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


def _screen_pen(color: QColor, width: float, style: Qt.PenStyle = Qt.PenStyle.SolidLine) -> QPen:
    """粗細不隨縮放改變的筆，縮小時仍看得清楚。"""
    pen = QPen(color, width, style)
    pen.setCosmetic(True)
    return pen


class BlockItem(QGraphicsItem):
    """一個模組。大小、埠與文字都來自模組的規格。"""

    def __init__(self, node: Node, connected: set[str]) -> None:
        super().__init__()
        self.block_id = node.id
        self._block, self._problem = node.block, node.problem
        self.connected = connected  # 已經連接的埠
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
        if isinstance(self._block, Subsystem):  # 雙框表示可以進入
            painter.setPen(QPen(_blend(palette, 0.4), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(self.body.adjusted(3, 3, -3, -3), 2, 2)
        painter.setPen(text)
        if detailed:
            painter.setFont(sized_font(QApplication.font(), _LABEL_SIZE))
            area = self.body.adjusted(left + 4, 2, -right - 4, -2)
            metrics = painter.fontMetrics()
            needed = metrics.horizontalAdvance(self._title)
            letter = max(map(metrics.horizontalAdvance, self._title), default=0)
            # 子系統的埠名稱比「子系統」三個字重要；放不下時省略，由雙框與下方的名稱辨識。
            # 其他模組可以換行；連一個字都放不下時也省略，不畫出被截斷的字。
            if area.width() >= (needed if isinstance(self._block, Subsystem) else letter):
                flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWrapAnywhere
                painter.drawText(area, flags, self._title)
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
            if port.name not in self.connected:  # 已連接的由連線表示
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
    """一條連線。``broken`` 表示有一端的埠已經不存在。

    同一個輸出的連線有一段共用路徑；點選共用的部分時，經過那裡的連線一起選取。
    """

    def __init__(self, link: Connection, broken: bool) -> None:
        super().__init__()
        self.link, self.broken = link, broken
        self.points: list[Point] = []
        self.dots: list[Point] = []  # 這條連線上的分支點
        self.setZValue(-1)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)

    def set_points(self, points: list[Point], dots: list[Point]) -> None:
        if (points, dots) != (self.points, self.dots):
            self.prepareGeometryChange()
            self.points, self.dots = points, dots
            self.update()

    def itemChange(self, change: QGraphicsItem.GraphicsItemChange, value):
        if change is QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self.setZValue(-0.5 if value else -1)  # 共用的部分不被沒有選取的連線蓋住
        return super().itemChange(change, value)

    def mousePressEvent(self, event) -> None:
        super().mousePressEvent(event)
        self._select_together(event.scenePos())

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        self._select_together(event.scenePos())

    def _select_together(self, at: QPointF) -> None:
        for item in self.scene().links_at(at):
            if item.link.source == self.link.source:
                item.setSelected(self.isSelected())

    def boundingRect(self) -> QRectF:
        polygon = QPolygonF([QPointF(*point) for point in self.points])
        return polygon.boundingRect().adjusted(-_ARROW, -_ARROW, _ARROW, _ARROW)

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        path.addPolygon(QPolygonF([QPointF(*point) for point in self.points]))
        stroker = QPainterPathStroker()
        stroker.setWidth(_LINK_REACH)
        return stroker.createStroke(path)

    def paint(self, painter: QPainter, option, widget: QWidget | None = None) -> None:
        palette = widget.palette() if widget is not None else QApplication.palette()
        color = themed_color("red", palette) if self.broken else _blend(palette, 0.7)
        style = Qt.PenStyle.DashLine if self.broken else Qt.PenStyle.SolidLine
        width = 1.4
        if self.isSelected():
            color, width = palette.color(QPalette.ColorRole.Highlight), 2.6
        painter.setPen(QPen(color, width, style))
        painter.drawPolyline(QPolygonF([QPointF(*point) for point in self.points]))
        x, y = self.points[-1]
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        for dot in self.dots:
            painter.drawEllipse(QPointF(*dot), _DOT, _DOT)
        corners = [QPointF(x, y), QPointF(x - _ARROW, y - 4), QPointF(x - _ARROW, y + 4)]
        painter.drawPolygon(QPolygonF(corners))


class DiagramScene(QGraphicsScene):
    """方塊圖的內容。移動完成時才寫入模型，拖曳途中可以取消。

    ``root`` 是整個模型，``model`` 是目前顯示的一層；在子系統內時是複本，編輯後放回 ``root``。
    """

    settings_changed = Signal(object)  # 新的模擬設定；在下面三個訊號之前發出
    relocated = Signal(object)  # 模組的路徑改變（``Moves``）；模型已經改變，在下面兩個訊號之前發出
    changed = Signal()  # 模組、參數、連線或模擬設定改變；只移動位置時不發出
    history_changed = Signal()  # 能否復原或重做可能已改變
    level_changed = Signal()  # 換到另一層，或目前這一層的名稱可能已改變
    breakpoints_changed = Signal()  # 使用者設定或移除了斷點

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        # 固定且夠大的範圍：由內容決定時，拖曳模組會讓畫面跟著跳動。
        limit = POSITION_LIMIT + 100_000
        self.setSceneRect(-limit, -limit, 2 * limit, 2 * limit)
        self.levels: Levels | None = None
        self.history: ModelHistory | None = None
        self.blocks: dict[str, BlockItem] = {}
        self.links: list[LinkItem] = []
        self._pressed: tuple[str, QPointF] | None = None
        self._starts: dict[str, Point] = {}  # 移動前的位置；空的表示沒有在移動
        # 探針所在的輸出，以完整的路徑表示。模組刪除後仍保留，復原時才會一起回來。
        self.probes: set[PortRef] = set()
        self._probe_items: dict[PortRef, ProbeItem] = {}  # 目前這一層的探針
        # 斷點的條件，和探針一樣以完整的路徑表示，模組刪除後仍保留。
        self.breakpoints: dict[PortRef, Condition] = {}
        self._breakpoint_items: dict[PortRef, BreakpointItem] = {}  # 目前這一層的斷點
        self._hits: frozenset[PortRef] = frozenset()  # 目前觸發的斷點
        self._plan: Plan | None = None
        self._tree: Expanded | None = None  # 展開後的模型，需要時才計算
        self._indices: dict[PortRef, int] = {}  # 各訊號在計畫中的位置
        self._values: Sequence[Any] = ()

    def set_model(self, model: Model | None, settings: SimulationSettings | None = None) -> None:
        self.levels = self.history = None
        self.probes.clear()
        self.breakpoints.clear()
        self.set_plan(None)
        if model is not None:
            place_missing(model)  # 自動排列不是使用者的操作，不能復原
            self.levels, self.history = Levels(model), ModelHistory(model, settings)
        self._rebuild()
        self.level_changed.emit()
        self.history_changed.emit()

    @property
    def model(self) -> Model | None:
        """目前顯示的一層；最上層時是整個模型。"""
        return None if self.levels is None else self.levels.model

    @property
    def root(self) -> Model | None:
        return None if self.levels is None else self.levels.root

    @property
    def path(self) -> tuple[str, ...]:
        """目前這一層的路徑，最上層是空的。"""
        return () if self.levels is None else self.levels.path

    # --- 各層子系統 ---

    def open_level(self, path: tuple[str, ...]) -> None:
        """換到 ``path`` 這一層；返回外層時，選取剛才離開的子系統。"""
        self.cancel()
        old = self.path
        if path == old:
            return
        self.levels.open(path)
        self._rebuild()
        if old[: len(path)] == path and old[len(path)] in self.blocks:
            self.blocks[old[len(path)]].setSelected(True)
        self.level_changed.emit()

    def group_selection(self) -> None:
        """把選取的模組收成子系統並選取它；不能收成子系統時丟出錯誤，模型不變。"""
        self.cancel()
        chosen = self.selection
        system = group(self.model, chosen)
        moves = moves_into(self.path, chosen, system)
        self._commit(f"把 {len(chosen)} 個模組收成子系統", moves=moves)
        self._relocate(moves)
        self._rebuild()
        self.blocks[system].setSelected(True)
        self.changed.emit()

    def _relocate(self, moves: Moves) -> None:
        """模組的路徑改變後，探針與斷點跟著改用新的路徑。"""
        if not moves:
            return

        def new(ref: PortRef) -> PortRef:
            return PortRef(relocate(ref.block_id, moves), ref.port)

        self.probes = {new(ref) for ref in self.probes}
        self.breakpoints = {new(ref): one for ref, one in self.breakpoints.items()}
        self.relocated.emit(moves)

    # --- 使用者模組庫 ---

    def store(self, block_id: str, save: Callable[[Model, str], UserModule]) -> UserModule:
        """以 ``save`` 把子系統存入模組庫，並記下它取自哪一版。

        復原只取消這項紀錄，模組庫的檔案不變。
        """
        self.cancel()
        node = self.model.node(block_id)
        module = save(self.model, block_id)
        if self.model.node(block_id).library != node.library:
            self._commit(f"把「{node.name}」存入模組庫")
            self.changed.emit()
        return module

    def update_modules(self, chosen: Sequence[Use], library: UserLibrary) -> list[tuple[str, str]]:
        """把 ``chosen`` 換成模組庫的版本，合成一步；失去的內容須先由使用者同意。

        回傳因為無法判斷要接到哪裡而刪除連線的模組與埠。失敗時模型不變。
        """
        self.cancel()
        root, state, lost = self.root, self.root.state(), []
        try:
            for use in chosen:
                ports = update(root, use.path, library, discard_changes=True)
                lost += [(use.name, port) for port in ports]
        except LabControlError:
            root.reset(state)
            raise
        paths = [tuple(use.path.split(SEPARATOR)) for use in chosen]
        shared = paths[0][:-1]
        level = self.path
        for path in paths:
            while path[: len(shared)] != shared:
                shared = shared[:-1]
            if level[: len(path)] == path:  # 目前在被換掉的內容中，那一層可能已經不存在
                level = path[:-1]
        self.levels.open(level)
        self._rebuild()
        for path in paths:
            if path[:-1] == level:
                self.blocks[path[-1]].setSelected(True)
        what = f"「{chosen[0].name}」" if len(chosen) == 1 else f" {len(chosen)} 個使用者模組"
        # 記在共同的外層：更新前後都存在，復原時才能回到那裡。
        self._record(f"更新{what}", level=shared)
        self.level_changed.emit()
        self.changed.emit()
        return lost

    def _rebuild(self) -> None:
        """依模型重新建立所有的圖形；依加入順序，重疊時的上下才和模型一致。"""
        self._pressed, self._starts = None, {}
        self.blocks, self.links, self._probe_items = {}, [], {}
        self._breakpoint_items = {}
        self.clear()
        if self.model is None:
            return
        for node in self.model.nodes:
            self._show_block(node)
        self._update_links()

    # --- 復原 ---

    def _commit(self, label: str, *, merge: bool = False, moves: Moves | None = None) -> None:
        """把目前這一層放回整個模型並記為一步；超過層數的上限時放棄這次編輯並丟出錯誤。"""
        try:
            self.levels.commit()
        except LabControlError:
            self.levels.open(self.path)
            self._rebuild()
            raise
        self._record(label, merge=merge, level=self.path, moves=moves)

    def _record(
        self,
        label: str,
        *,
        merge: bool = False,
        level: tuple[str, ...] | None = None,
        moves: Moves | None = None,
    ) -> None:
        if self.history.record(label, merge=merge, level=level, moves=moves or {}):
            self.history_changed.emit()

    def go(self, offset: int) -> list[str] | None:
        """復原（-1）或重做（1）一步，並選取因此出現、改變、移動或重新連接的部分。

        先換到進行這項操作的那一層，才看得到改變。
        回傳這些部分所在的模組；拖曳途中或沒有可以進行的步驟時回傳 None。
        """
        if self.history is None or self._starts:
            return None
        level = self.history.level(offset)
        if level is not None:
            self.open_level(level)
        old = self.model  # 保留到比較完，物件的識別碼才不會被重複使用
        before = {node.id: self._look(node) for node in old.nodes}
        links = {item.link for item in self.links}
        rewired, settings = self.history.rewires(offset), self.history.settings
        moves = self.history.moves(offset)
        if not self.history.go(offset):
            return None
        self.levels.open(self.path)
        self._relocate(moves)
        chosen = [n.id for n in self.model.nodes if before.get(n.id) != self._look(n)]
        if rewired:
            self._rebuild()
        else:
            self._pressed = None
            self._show_at({i: self.model.position(i) for i in chosen}, final=True)
        self.clearSelection()
        for block_id in chosen:
            self.blocks[block_id].setSelected(True)
        for item in self.links:
            if item.link not in links:
                item.setSelected(True)
                chosen += [ref.block_id for ref in item.link if ref.block_id not in chosen]
        if self.history.settings != settings:
            self.settings_changed.emit(self.history.settings)
        self.level_changed.emit()
        if rewired:
            self.changed.emit()
        self.history_changed.emit()
        return chosen

    def configure_simulation(self, settings: SimulationSettings) -> None:
        """修改模擬設定，和模型的編輯依序復原；沒有改變時不記。"""
        self.cancel()
        if settings == self.history.settings:
            return
        self.history.settings = settings
        self.settings_changed.emit(settings)
        self._record("修改模擬設定")
        self.changed.emit()

    def _look(self, node: Node) -> tuple[object, ...]:
        """用來判斷模組是否改變。各層的 ``Node`` 是複本，每次不同；參數沒有改變時共用同一份。"""
        return id(node.params), node.name, self.model.position(node.id), node.library

    def configure(self, block_id: str, name: str, params: Mapping[str, Any]) -> None:
        """修改名稱與參數；不合規格時丟出錯誤，模型與畫面都不變。"""
        self.cancel()
        node = self.model.node(block_id)
        old = node.name
        if not self.model.configure(block_id, name, params):
            return
        now = self.model.node(block_id)
        self._rebuild()  # 埠的數量、方塊的高度與連線是否有效都可能改變
        self.blocks[block_id].setSelected(True)
        self._commit(f"改名「{old}」為「{now.name}」" if now is node else f"修改「{now.name}」")
        self.changed.emit()

    def _update_links(self) -> None:
        """讓畫面上的連線與模型相同；沒有改變的連線保留原本的圖形與選取。"""
        kept = {item.link: item for item in self.links}
        self.links = []
        connected: dict[str, set[str]] = {block_id: set() for block_id in self.blocks}
        for link in self.model.connections:
            self.links.append(kept.pop(link, None) or self._show_link(link))
            for ref in link:
                connected[ref.block_id].add(ref.port)
        for item in kept.values():
            self.removeItem(item)
        self._route()
        for block_id, item in self.blocks.items():
            if item.connected != connected[block_id]:
                item.connected = connected[block_id]
                item.update()

    def _show_link(self, link: Connection) -> LinkItem:
        source, target = (self.model.node(ref.block_id).block for ref in link)
        broken = link.source.port not in [p.name for p in source.output_ports] or (
            link.target.port not in [p.name for p in target.input_ports]
        )
        item = LinkItem(link, broken)
        self.addItem(item)
        return item

    def _route(self, moving: Iterable[str] | None = None) -> None:
        """重新計算連線的走法，依模組在畫面上的位置；移動途中和模型不同。

        ``moving`` 是移動途中的模組：為了跟上滑鼠，只計算和它們相連的輸出，放開後再全部重算。
        """
        links = [item.link for item in self.links]
        if moving is not None:
            moving = set(moving)
            touched = {k.source for k in links if any(ref.block_id in moving for ref in k)}
            links = [link for link in links if link.source in touched]
        positions = {}
        for block_id, item in self.blocks.items():
            positions[block_id] = Point(int(item.pos().x()), int(item.pos().y()))
        paths = route_links(self.model, positions, links)
        nets: dict[PortRef, list[list[Point]]] = defaultdict(list)
        for link, path in paths.items():
            nets[link.source].append(path)
        dots = {source: junctions(found) for source, found in nets.items()}
        for item in self.links:
            if (path := paths.get(item.link)) is not None:
                item.set_points(
                    path, [p for p in sorted(dots[item.link.source]) if on_path(p, path)]
                )
        self._show_probes()
        self._show_breakpoints(moved=True)

    def _show_block(self, node: Node) -> BlockItem:
        item = self.blocks[node.id] = BlockItem(node, set())
        item.setPos(*self.model.position(node.id))
        self.addItem(item)
        return item

    def add_block(
        self,
        type_id: str,
        center: QPointF,
        params: Mapping[str, Any] | None = None,
        *,
        avoid: bool = False,
        name: str | None = None,
    ) -> BlockItem:
        """在 ``center`` 加入一個模組並只選取它；``avoid`` 表示避開已有的模組。

        省略 ``name`` 時依類型命名；名稱已經使用時加上編號。
        無法建立時丟出錯誤，模型與畫面都不變。
        """
        self.cancel()
        cls = block_type(self.model.registry, type_id)
        if not self.path and cls in (Inport, Outport):
            raise misplaced_port(cls.spec.label)
        if name is not None:
            name = unused_name(name, {node.name for node in self.model.nodes})
        return self._show_added(self.model.add(type_id, name, params), center, avoid=avoid)

    def add_module(self, module: UserModule, center: QPointF, *, avoid: bool = False) -> BlockItem:
        """和 ``add_block`` 相同，加入的是使用者模組庫的模組。"""
        self.cancel()
        return self._show_added(insert(self.model, module), center, avoid=avoid)

    def _show_added(self, block_id: str, center: QPointF, *, avoid: bool) -> BlockItem:
        node = self.model.node(block_id)
        point = dropped(node.block, center.x(), center.y())
        if avoid:
            point = free_spot(self.model, node.block, point)
        self.model.place({block_id: point})
        item = self._show_block(node)
        self.clearSelection()
        item.setSelected(True)
        self._commit(f"加入「{node.name}」")
        self.changed.emit()
        return item

    def connect_ports(self, source: PortRef, target: PortRef) -> None:
        """接上一條連線；不能連接時丟出錯誤，模型不變。"""
        self.model.connect(source, target)
        self._update_links()
        names = [self.model.node(ref.block_id).name for ref in (source, target)]
        self._commit(f"連接「{names[0]}」到「{names[1]}」")
        self.changed.emit()

    def insert(self, part: Model) -> list[str]:
        """加入 ``part`` 的全部內容並只選取加入的模組，回傳它們的識別碼。"""
        self.cancel()
        added = [*self.model.insert(part).values()]
        self.clearSelection()
        for block_id in added:
            self._show_block(self.model.node(block_id)).setSelected(True)
        self._update_links()
        self._commit(f"貼上 {len(added)} 個模組")
        self.changed.emit()
        return added

    def cut_blocks(self) -> bool:
        """刪除選取的模組。只選取而沒有被複製的連線不刪除。"""
        for item in self.links:
            item.setSelected(False)
        return self.delete_selection("剪下")

    def delete_selection(self, verb: str = "刪除") -> bool:
        """刪除選取的連線與模組，以及接在這些模組上的連線；沒有刪除時回傳 False。"""
        links = [item.link for item in self.links if item.isSelected()]
        blocks = self.selection
        if self._starts or not (links or blocks):  # 拖曳途中不處理
            return False
        count = len(self.links)
        for link in links:
            self.model.disconnect(link.target)
        for block_id in blocks:
            self.model.remove(block_id)
            self.removeItem(self.blocks.pop(block_id))
        self._update_links()
        count -= len(self.links)  # 包含隨著模組一起刪除的連線
        parts = [f"{len(blocks)} 個模組"] * bool(blocks) + [f"{count} 條連線"] * bool(count)
        self._commit(f"{verb} {'與 '.join(parts)}")
        self.changed.emit()
        return True

    # --- 加到操作面板 ---

    def panel_target(self) -> tuple[str, str | None]:
        """選取的部分可以加到操作面板的模組，以及連線所指的輸出；不能使用時丟出錯誤。

        子系統的埠與它們之間的連線，改用真正產生訊號的輸出。
        """
        chosen = self.selection
        if len(chosen) == 1:
            node, source = self.model.node(chosen[0]), None
            if node.problem is not None:
                raise ModelError("模組無法使用", fix="先依訊息修正", block=node.name)
            if isinstance(node.block, Inport):
                source = PortRef(node.id, "y")
            elif is_structure(node.block):
                raise ModelError(
                    f"{node.block.spec.label}沒有可以調整的參數",
                    fix="進入子系統選取內層的模組，或選取它輸出的連線",
                    block=node.name,
                )
            elif not node.block.output_ports and not any(
                spec.tunable for spec in node.block.spec.params
            ):
                raise ModelError("沒有可調整的參數或輸出", fix="改選其他模組", block=node.name)
        else:
            sources = {item.link.source for item in self.links if item.isSelected()}
            if chosen or len(sources) != 1:
                raise ModelError("還沒有決定對象", fix="只選取一個模組，或一條連線")
            (source,) = sources
        if source is None:
            return self.levels.full_id(chosen[0]), None
        real = origin(expand(self.root), self._full(source))
        if real is None:
            raise ModelError("還沒有接到訊號來源", fix="先接上訊號來源")
        return real.block_id, real.port

    # --- 探針 ---

    def probe_targets(self) -> list[PortRef]:
        """選取的部分可以加上探針的輸出（這一層的識別碼）：連線的來源，與模組的全部輸出。"""
        found = [i.link.source for i in self.links if i.isSelected()]
        for block_id in self.selection:
            ports = self.model.node(block_id).block.output_ports
            found += [PortRef(block_id, port.name) for port in ports]
        present = set(self.ports(output=True))  # 不含參數修改後已經不存在的埠
        return [ref for ref in dict.fromkeys(found) if ref in present]

    def probed(self, refs: Iterable[PortRef]) -> bool:
        """``refs`` 是否都有探針。"""
        return all(self._full(ref) in self.probes for ref in refs)

    def toggle_probes(self) -> bool:
        """選取的輸出都有探針時全部移除，否則補上；沒有可以處理的輸出時回傳 False。"""
        refs = self.probe_targets()
        chosen = {self._full(ref) for ref in refs}
        if self.probed(refs):
            self.probes -= chosen
        else:
            self.probes |= chosen
        self._show_probes()
        return bool(refs)

    def set_plan(self, plan: Plan | None) -> None:
        """換成另一次模擬，數值先空白；None 表示模型改變後還沒有準備好。"""
        self._plan, self._tree, self._values, self._hits = plan, None, (), frozenset()
        signals = () if plan is None else plan.signals
        self._indices = {signal.ref: i for i, signal in enumerate(signals)}
        for item in self._probe_items.values():
            self._show_value(item)
        self._show_breakpoints()

    def show_values(self, values: Sequence[Any]) -> None:
        """更新數值。``values`` 的順序與計畫相同；還沒有值時是空的。"""
        self._values = values
        for item in self._probe_items.values():
            self._show_value(item)

    def _full(self, ref: PortRef) -> PortRef:
        return PortRef(self.levels.full_id(ref.block_id), ref.port)

    def _show_value(self, item: ProbeItem) -> None:
        full = self._full(item.source)
        index = self._index(full) if self._values else None
        if index is None:
            item.show_value(None, None, EXTERNAL if self._is_external(full) else "")
        else:
            item.show_value(self._values[index], self._plan.signals[index].port)

    def _show_probes(self) -> None:
        """讓畫面上的探針與 ``probes`` 相同，並放在輸出埠現在的位置。"""
        wanted = [r for r in self.ports(output=True) if self._full(r) in self.probes]
        for ref in self._probe_items.keys() - set(wanted):
            self.removeItem(self._probe_items.pop(ref))
        for ref in wanted:
            item = self._probe_items.get(ref)
            if item is None:
                node = self.model.node(ref.block_id)
                ports = node.block.output_ports
                label = next(port.label for port in ports if port.name == ref.port)
                name = visible(f"{node.name} {label}")
                item = ProbeItem(ref, name, len(ports) > 1, _DETAIL_ZOOM)
                self._probe_items[ref] = item
                self.addItem(item)
                self._show_value(item)
            item.setPos(self.port_position(ref, output=True))

    # --- 斷點 ---

    def breakpoint_targets(self) -> list[Target]:
        """選取的部分可以設定斷點的輸出；還沒有接到訊號來源的不列入。"""
        tree, found = expand(self.root), []
        for ref in self.probe_targets():
            full = self._full(ref)
            port = _source_port(tree, full)
            if port is not None:
                found.append(
                    Target(full, self._output_name(full), port, self.breakpoints.get(full))
                )
        return found

    def set_breakpoint(self, ref: PortRef, condition: Condition | None) -> None:
        """``ref`` 是完整的路徑；``condition`` 為 None 時移除。"""
        if condition is None:
            self.breakpoints.pop(ref, None)
        else:
            self.breakpoints[ref] = condition
        self._show_breakpoints()
        self.breakpoints_changed.emit()

    def clear_breakpoints(self) -> None:
        self.breakpoints.clear()
        self._show_breakpoints()
        self.breakpoints_changed.emit()

    def present_breakpoints(self) -> list[PortRef]:
        """目前的模型中看得到的斷點；不含模組或埠已經刪除、等待復原的。"""
        return [ref for ref in self.breakpoints if self._output_name(ref) is not None]

    def active_breakpoints(self) -> dict[PortRef, Breakpoint]:
        """在目前這次模擬中有作用的斷點。"""
        return {
            ref: Breakpoint(self._index(ref), self.breakpoints[ref])
            for ref in self.present_breakpoints()
            if self._plan is not None and not self._breakpoint_problem(ref)
        }

    def breakpoint_problems(self) -> list[tuple[PortRef, str]]:
        """沒有作用的斷點與說明；模型還不能執行時不判斷。"""
        found = []
        for ref in self.present_breakpoints():
            if problem := self._breakpoint_problem(ref):
                found.append((ref, f"「{self._output_name(ref)}」的斷點沒有作用：{problem}"))
        return found

    def show_hits(self, hits: Iterable[PortRef]) -> None:
        hits = frozenset(hits)
        if hits != self._hits:
            self._hits = hits
            self._show_breakpoints()

    def describe_hit(self, ref: PortRef) -> str:
        """觸發的斷點、條件與數值。"""
        port = self._plan.signals[self._index(ref)].port
        text = f"「{self._output_name(ref)}」{self.breakpoints[ref].describe(port)}"
        return f"{text}，當時是 {format_value(self._values[self._index(ref)], port)}"

    def _index(self, ref: PortRef) -> int | None:
        """輸出的訊號在計畫中的位置；``ref`` 是完整的路徑。"""
        if self._tree is None:
            self._tree = expand(self.root)
        return self._indices.get(origin(self._tree, ref))

    def _is_external(self, ref: PortRef) -> bool:
        """訊號由控制板計算，而且沒有傳回電腦。"""
        if self._plan is None or self._index(ref) is not None:
            return False
        source = origin(self._tree, ref)
        return source is not None and self._plan.is_external(source.block_id)

    def _output_name(self, ref: PortRef) -> str | None:
        """輸出的名稱，包含所在的子系統；已經不存在時是 None。"""
        for path, name, node in self.root.walk():
            if path == ref.block_id:
                labels = (p.label for p in node.block.output_ports if p.name == ref.port)
                label = next(labels, None)
                return None if label is None else f"{name}：{label}"
        return None

    def _breakpoint_problem(self, ref: PortRef) -> str:
        if self._plan is None:
            return ""
        index = self._index(ref)
        if index is None:
            if self._is_external(ref):
                return EXTERNAL
            return "這個輸出沒有接到訊號來源"
        try:
            self.breakpoints[ref].check(self._plan.signals[index].port)
        except LabControlError as error:
            return str(error)
        return ""

    def _show_breakpoints(self, *, moved: bool = False) -> None:
        """讓畫面上的標記與 ``breakpoints`` 相同，並放在輸出埠現在的位置。

        ``moved`` 表示只有位置改變：拖曳途中會反覆呼叫，原有的標記不重新整理說明。
        """
        shown = () if self.model is None or not self.breakpoints else self.ports(output=True)
        wanted = [ref for ref in shown if self._full(ref) in self.breakpoints]
        for ref in self._breakpoint_items.keys() - set(wanted):
            self.removeItem(self._breakpoint_items.pop(ref))
        tree = None
        for ref in wanted:
            item = self._breakpoint_items.get(ref)
            known = item is not None
            if not known:
                item = self._breakpoint_items[ref] = BreakpointItem(ref)
                self.addItem(item)
            item.setPos(self.port_position(ref, output=True))
            if known and moved:
                continue
            tree = expand(self.root) if tree is None else tree
            full = self._full(ref)
            condition = self.breakpoints[full]
            port = _source_port(tree, full)
            text = condition.trigger.value if port is None else condition.describe(port)
            text = f"「{self._output_name(full)}」{text}"
            item.show_state(text, self._breakpoint_problem(full), full in self._hits)

    # --- 埠 ---

    def port_position(self, ref: PortRef, *, output: bool) -> QPointF:
        offset = port_offset(self.model.node(ref.block_id).block, ref.port, output=output)
        return self.blocks[ref.block_id].pos() + QPointF(*offset)

    def ports(self, *, output: bool) -> list[PortRef]:
        """畫面上所有的輸出埠或輸入埠。"""
        found = []
        for node in self.model.nodes:
            ports = node.block.output_ports if output else node.block.input_ports
            found += [PortRef(node.id, port.name) for port in ports]
        return found

    def port_at(
        self, at: QPointF, zoom: float = 1.0, sides: Sequence[bool] = (False, True)
    ) -> tuple[PortRef, bool] | None:
        """``at`` 指到的埠，以及它是不是輸出；被上方的模組蓋住時不算。

        ``zoom`` 是畫面的縮放比例，縮小時加大可接受的範圍；``sides`` 是要找的種類。
        """
        reach = max(_PORT_OUTSIDE, _PORT_PIXELS / zoom)
        tolerance = max(PORT_GAP / 2, _PORT_SIDE_PIXELS / zoom)
        for block_id, item in reversed(self.blocks.items()):  # 後加入的在上方
            block, local = self.model.node(block_id).block, at - item.pos()
            near = []
            for output in sides:
                for port in block.output_ports if output else block.input_ports:
                    x, y = port_offset(block, port.name, output=output)
                    outward = local.x() - x if output else x - local.x()
                    apart = abs(local.y() - y)
                    if -_PORT_INSIDE <= outward <= reach and apart <= tolerance:
                        near.append((apart, PortRef(block_id, port.name), output))
            if near:
                return min(near)[1:]
            if item.body.contains(local):
                return None
        return None

    def block_at(self, at: QPointF) -> str | None:
        for block_id, item in reversed(self.blocks.items()):
            if item.body.contains(at - item.pos()):
                return block_id
        return None

    @property
    def selection(self) -> list[str]:
        """選取的模組，依加入模型的順序。"""
        return [block_id for block_id, item in self.blocks.items() if item.isSelected()]

    @property
    def moving(self) -> bool:
        return bool(self._starts)

    def select_all(self) -> None:
        for item in self.blocks.values():
            item.setSelected(True)

    def links_at(self, at: QPointF) -> list[LinkItem]:
        """經過 ``at`` 的連線；被模組蓋住時沒有。"""
        if self.block_at(at) is not None:
            return []
        return [item for item in self.links if item.shape().contains(at)]

    def _show_at(self, positions: dict[str, Point], *, final: bool) -> None:
        for block_id, point in positions.items():
            self.blocks[block_id].setPos(*point)
        self._route(None if final else positions)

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
        positions = moved(self._starts, anchor, offset.x(), offset.y())
        if any(self.blocks[i].pos() != QPointF(*point) for i, point in positions.items()):
            self._show_at(positions, final=False)

    def release(self) -> bool:
        """放開滑鼠：把新的位置寫入模型。回傳這次按下是否用來移動，包含已經取消的。"""
        used = self._pressed is None or bool(self._starts)
        if self._starts:
            shown = {i: self.blocks[i].pos() for i in self._starts}
            self.model.place({i: (int(p.x()), int(p.y())) for i, p in shown.items()})
            self._route()
            self._commit(_moved_label(self._starts))
        self._pressed, self._starts = None, {}
        return used

    def cancel(self) -> bool:
        """放棄這次移動，回到原本的位置；沒有在移動時回傳 False。"""
        if not self._starts:
            return False
        self._show_at(self._starts, final=True)
        self._pressed, self._starts = None, {}
        return True

    def nudge(self, dx: int, dy: int, *, repeated: bool = False) -> None:
        """以鍵盤移動選取的模組。拖曳途中不處理。``repeated`` 是按住不放，和上一次合併成一步。"""
        chosen = self.selection
        if not chosen or self._starts:
            return
        starts = {i: self.model.position(i) for i in chosen}
        positions = moved(starts, chosen[0], dx, dy)
        self.model.place(positions)
        self._show_at(positions, final=True)
        self._commit(_moved_label(chosen), merge=repeated)


def _area(part: Model) -> QRectF:
    left, top, right, bottom = bounds(part)
    return QRectF(left, top, right - left, bottom - top)


def _moved_label(blocks: Collection[str]) -> str:
    return f"移動 {len(blocks)} 個模組"


@dataclass
class _Wire:
    """拖曳中的連線。``start`` 是按下的埠，另一端必須是相反的種類。"""

    start: PortRef
    output: bool  # 按下的是輸出埠
    press: QMouseEvent  # 沒有拖曳時當成一般的點選，因此保留原本的事件
    errors: dict[PortRef, LabControlError | None]  # 另一端每個埠不能連接的原因
    at: QPointF  # 滑鼠的位置（方塊圖的座標）
    end: PortRef | None = None  # 指到的埠
    dragged: bool = False
    branch: QPointF | None = None  # 由既有的連線拉出時，開始的位置

    @property
    def ok(self) -> bool:
        return self.end is not None and self.errors[self.end] is None


class DiagramCanvas(QGraphicsView):
    """可以平移與縮放的畫布。"""

    zoom_changed = Signal()
    edit_requested = Signal(str)  # 要修改的模組的路徑
    parts_requested = Signal()  # 開啟元件規格庫
    store_requested = Signal()  # 把選取的子系統存入模組庫
    panel_requested = Signal(str, object)  # 加到操作面板的模組的路徑，與輸出或 None
    failed = Signal(str, object)  # 標題與錯誤

    def __init__(self) -> None:
        super().__init__()
        self._editable = True
        self.library: UserLibrary | None = None
        self._ghost: tuple[QPointF, Block] | None = None  # 拖曳中的模組與它的中心
        self.diagram = DiagramScene(self)
        self.setScene(self.diagram)
        self.diagram.level_changed.connect(self._show_level)
        self._level: tuple[str, ...] = ()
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
        self._wire: _Wire | None = None
        self._over_port = False
        self.viewport().setMouseTracking(True)  # 滑鼠移到埠上時改變游標
        # 蓋在畫布下緣，不占用版面，出現時畫布的大小不變。
        self.notice = QLabel(self.viewport())
        self.notice.setTextFormat(Qt.TextFormat.PlainText)  # 模組名稱不可被當成 HTML
        self.notice.setWordWrap(True)
        self.notice.setMargin(6)
        self.notice.setAutoFillBackground(True)
        self.notice.setFrameShape(QLabel.Shape.Box)
        self.notice.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.notice.hide()
        self._notice_timer = QTimer(self)
        self._notice_timer.setSingleShot(True)
        self._notice_timer.timeout.connect(self.notice.hide)

    @property
    def editable(self) -> bool:
        """執行中不可增減模組與連線。"""
        return self._editable

    @editable.setter
    def editable(self, editable: bool) -> None:
        self._editable = editable
        if not editable:
            self._cancel_wire()

    @property
    def zoom(self) -> float:
        return self.transform().m11()

    def set_model(self, model: Model | None, settings: SimulationSettings | None = None) -> None:
        self._stop_pan()
        self._cancel_wire()
        self.diagram.set_model(model, settings)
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

    def add_block(self, key: str, at: QPointF | None = None) -> None:
        """在畫面上的 ``at`` 加入模組；省略時放在畫面中央附近的空位。

        ``key`` 是類型代號，或 ``user_key`` 產生的文字。
        """
        if not self.editable or self.diagram.model is None:
            return
        self._cancel_wire()
        where = QPointF(self.viewport().rect().center()) if at is None else at
        inverse, _ = self.viewportTransform().inverted()
        try:
            module = user_module(key, self.library)
            if module is not None:
                item = self.diagram.add_module(module, inverse.map(where), avoid=at is None)
            else:
                item = self.diagram.add_block(key, inverse.map(where), avoid=at is None)
        except LabControlError as found:
            # 拖放結束後才顯示對話框，否則拖放的處理會停在中途。
            error = found
            QTimer.singleShot(0, self, lambda: self.failed.emit("無法加入模組", error))
            return
        self._fitted = False
        if at is None:
            self.ensureVisible(item, _MARGIN, _MARGIN)

    def place_block(self, type_id: str, params: Mapping[str, Any], name: str | None = None) -> str:
        """在畫面中央附近的空位加入指定參數的模組，回傳它的名稱；不能加入時丟出錯誤。"""
        if self.diagram.model is None:
            raise ModelError("還沒有開啟模型", fix="在主視窗新增或開啟模型後再加入")
        if not self.editable:
            raise ModelError("執行中不能加入模組", fix="在主視窗停止執行後再加入")
        self._cancel_wire()
        center = self.mapToScene(self.viewport().rect().center())
        item = self.diagram.add_block(type_id, center, params, avoid=True, name=name)
        self._fitted = False
        self.ensureVisible(item, _MARGIN, _MARGIN)
        return self.diagram.model.node(item.block_id).name

    def update_block(self, path: str, params: Mapping[str, Any]) -> None:
        """修改任何一層中一個模組的參數並顯示它；不能修改時丟出錯誤，仍停在原本的一層。"""
        if not self.editable:
            raise ModelError("執行中不能修改模組", fix="在主視窗停止執行後再更新")
        diagram, old = self.diagram, self.diagram.path
        *level, block_id = path.split(SEPARATOR)
        self._cancel_wire()
        diagram.open_level(tuple(level))
        try:
            diagram.configure(block_id, diagram.model.node(block_id).name, params)
        except LabControlError:
            diagram.open_level(old)
            raise
        self._fitted = False
        self.ensureVisible(diagram.blocks[block_id], _MARGIN, _MARGIN)

    def _dragged(self, event: QDropEvent) -> str | None:
        """拖曳的內容是可以加入的模組時，回傳它的代號，和 ``add_block`` 的 ``key`` 相同。"""
        model = self.diagram.model
        if not self.editable or model is None or not event.mimeData().hasFormat(BLOCK_MIME):
            return None
        key = bytes(event.mimeData().data(BLOCK_MIME).data()).decode(errors="replace")
        known = has_block_type(model.registry, key) or user_module(key, self.library) is not None
        return key if known else None

    def _sample(self, key: str) -> Block:
        """和加入後大小相同的模組，用來畫出會放在哪裡。"""
        registry = self.diagram.model.registry
        module = user_module(key, self.library)
        if module is not None:
            model = Model(registry)
            return model.node(insert(model, module)).block
        cls = block_type(registry, key)
        return cls(cls.spec.label)

    def _set_ghost(self, ghost: tuple[QPointF, Block] | None) -> None:
        self._ghost = ghost
        self.viewport().update()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        type_id = self._dragged(event)
        if type_id is None:
            event.ignore()
            return
        try:
            self._set_ghost((self.mapToScene(event.position().toPoint()), self._sample(type_id)))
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
        """拖曳中的連線，或拖曳中的模組會放在哪裡。"""
        if self._wire is not None and self._wire.dragged:
            self._draw_wire(painter, self._wire)
        if self._ghost is None:
            return
        center, block = self._ghost
        corner = dropped(block, center.x(), center.y())
        painter.setPen(
            QPen(self.palette().color(QPalette.ColorRole.Highlight), 1.6, Qt.PenStyle.DashLine)
        )
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(QRectF(*corner, WIDTH, block_height(block)), 4, 4)

    # --- 連接 ---

    def _port_at(
        self, at: QPointF, sides: Sequence[bool] = (False, True)
    ) -> tuple[PortRef, bool] | None:
        """縮小到看不清楚埠時不處理，才能拖曳模組。"""
        if self.diagram.model is None or self.zoom < _NAME_ZOOM:
            return None
        return self.diagram.port_at(at, self.zoom, sides)

    def _press_port(self, event: QMouseEvent) -> bool:
        """按在埠或連線上時準備拉出連線；要拖曳一段距離才開始。"""
        at = self.mapToScene(event.position().toPoint())
        found = self._port_at(at) if self.editable else None
        branch = None
        if found is None:
            if (link := self._link_at(at, event)) is None:
                return False
            found, branch = (link.source, True), at
        start, output = found
        model, errors = self.diagram.model, {}
        for end in self.diagram.ports(output=not output):
            errors[end] = model.connect_error(*((start, end) if output else (end, start)))
        self._wire = _Wire(start, output, event.clone(), errors, at, branch=branch)
        return True

    def _link_at(self, at: QPointF, event: QMouseEvent) -> Connection | None:
        """可以拉出分支的連線。按住 Ctrl 或 Shift 時用來選取，不拉出分支。"""
        if not self.editable or event.modifiers() & (
            Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
        ):
            return None
        return next((i.link for i in self.diagram.links_at(at) if not i.broken), None)

    def _move_wire(self, event: QMouseEvent) -> None:
        wire = self._wire
        distance = event.position() - wire.press.position()
        if not wire.dragged and distance.manhattanLength() < QApplication.startDragDistance():
            return
        wire.dragged = True
        wire.at = self.mapToScene(event.position().toPoint())
        wire.end = self._wire_end(wire)
        if wire.end is None:
            side = "輸入" if wire.output else "輸出"
            self._tell(f"拖到另一個模組的{side}埠上放開，按 Esc 取消；圓圈是可以連接的埠")
        elif (error := wire.errors[wire.end]) is not None:
            self._tell(f"不能連接\n{error}", problem=True)
        else:
            ends = (wire.start, wire.end) if wire.output else (wire.end, wire.start)
            model = self.diagram.model
            names = [f"「{model.node(r.block_id).name}」的 {model.port_text(r)}" for r in ends]
            self._tell(f"放開後連接：{' → '.join(names)}")
        self.viewport().update()

    def _wire_end(self, wire: _Wire) -> PortRef | None:
        """滑鼠指到的埠。指到方塊的其他部分時，選最近且可以連接的埠；都不行時選最近的。"""
        exact = self._port_at(wire.at, (not wire.output,))
        if exact is not None:
            return exact[0]
        block_id = self.diagram.block_at(wire.at)
        if block_id is None or block_id == wire.start.block_id:  # 接回自己必須明確指到埠
            return None

        def rank(ref: PortRef) -> tuple[bool, float]:
            y = self.diagram.port_position(ref, output=not wire.output).y()
            return wire.errors[ref] is not None, abs(y - wire.at.y())

        return min((ref for ref in wire.errors if ref.block_id == block_id), key=rank, default=None)

    def _release_wire(self, event: QMouseEvent) -> None:
        wire = self._wire
        if not wire.dragged:
            self._cancel_wire()
            super().mousePressEvent(wire.press)
            super().mouseReleaseEvent(event)
            return
        self._move_wire(event)
        if wire.end is not None and not wire.ok:
            self._wire = None
            self.viewport().update()
            self._notice_timer.start(_NOTICE_MS)  # 放得太快時仍看得到原因
            return
        self._cancel_wire()
        if wire.end is not None:
            ends = (wire.start, wire.end) if wire.output else (wire.end, wire.start)
            self.diagram.connect_ports(*ends)

    def _cancel_wire(self) -> bool:
        """放棄拖曳中的連線並收起說明；沒有在拖曳時回傳 False。"""
        used, self._wire = self._wire is not None, None
        self._notice_timer.stop()
        self.notice.hide()
        self.viewport().update()
        return used

    def _tell(self, text: str, *, problem: bool = False) -> None:
        palette = self.palette()
        base = palette.color(QPalette.ColorRole.Base)
        color = themed_color("red", palette) if problem else palette.color(QPalette.ColorRole.Text)
        palette.setColor(QPalette.ColorRole.Window, base)
        palette.setColor(QPalette.ColorRole.WindowText, color)
        self.notice.setPalette(palette)
        self.notice.setText(visible(text))
        self._place_notice()
        self.notice.show()

    def _tell_briefly(self, text: str) -> None:
        self._tell(text)
        self._notice_timer.start(_NOTICE_MS)

    def _place_notice(self) -> None:
        area = self.viewport().rect().adjusted(*(_NOTICE_MARGIN * i for i in (1, 1, -1, -1)))
        width = min(self.notice.sizeHint().width(), area.width())
        width = area.width() if self.notice.heightForWidth(width) > area.height() / 3 else width
        height = self.notice.heightForWidth(width)
        self.notice.setGeometry(area.left(), area.bottom() + 1 - height, width, height)

    def _draw_wire(self, painter: QPainter, wire: _Wire) -> None:
        palette = self.palette()
        highlight = palette.color(QPalette.ColorRole.Highlight)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(_screen_pen(highlight, 1.6))
        radius = max(6, 4 / self.zoom)
        for ref, error in wire.errors.items():
            if error is None:
                center = self.diagram.port_position(ref, output=not wire.output)
                painter.drawEllipse(center, radius, radius)
        color = highlight if wire.ok else _blend(palette, 0.7)
        if wire.end is not None and not wire.ok:
            color = themed_color("red", palette)
        begin = self.diagram.port_position(wire.start, output=wire.output)
        away = QPointF(STUB if wire.output else -STUB, 0)
        points = [begin, begin + away, wire.at]
        if wire.branch is not None:
            points[:2] = [wire.branch]
        if wire.end is not None:
            tip = self.diagram.port_position(wire.end, output=not wire.output)
            points[-1:] = [tip - away, tip]
        style = Qt.PenStyle.SolidLine if wire.ok else Qt.PenStyle.DashLine
        painter.setPen(_screen_pen(color, 2, style))
        painter.drawPolyline(QPolygonF(points))

    def _delete(self) -> None:
        if self.editable:
            self._cancel_wire()  # 收起先前的說明
            self.diagram.delete_selection()

    # --- 複製與貼上 ---

    @property
    def _dragging(self) -> bool:
        """拖曳途中不處理複製與貼上。"""
        busy = self._wire is not None or self._pan is not None or self.diagram.moving
        return busy or not self.rubberBandRect().isNull()

    def copy(self) -> bool:
        """複製選取的模組與它們之間的連線；執行中也可以。沒有複製時，剪貼簿不變。"""
        if self.diagram.model is None or self._dragging:
            return False
        self._cancel_wire()  # 收起先前的說明
        chosen = self.diagram.selection
        if not chosen:
            self._tell_briefly("先選取要複製的模組；只選取連線時不能複製")
            return False
        try:
            text = copy_blocks(self.diagram.model, chosen)
        except LabControlError as error:
            self.failed.emit("無法複製", error)
            return False
        data = QMimeData()
        data.setData(MIME, text.encode())
        QApplication.clipboard().setMimeData(data)
        return True

    def cut(self) -> None:
        if self._changeable("剪下") and self.copy():
            self.diagram.cut_blocks()

    def paste(self, at: QPointF | None = None) -> None:
        """貼上模組，以畫面上的 ``at`` 為中心。

        省略 ``at`` 時放在原本的位置附近的空位；原本的位置不在畫面內時，放在畫面中央附近。
        """
        if self.diagram.model is None or self._dragging or not self._changeable("貼上"):
            return
        self._cancel_wire()
        data = QApplication.clipboard().mimeData()
        if data is None or not data.hasFormat(MIME):
            self._tell_briefly("剪貼簿沒有模組；先在方塊圖選取模組並複製")
            return
        try:
            text = bytes(data.data(MIME).data()).decode(errors="replace")
            part = read_blocks(text, self.diagram.model)
        except LabControlError as error:
            self.failed.emit("無法貼上", error)
            return
        shown = self.mapToScene(self.viewport().rect()).boundingRect()
        if at is not None:
            inverse, _ = self.viewportTransform().inverted()
            center = inverse.map(at)
            center_at(part, center.x(), center.y())
        else:
            if not shown.intersects(_area(part)):
                center_at(part, shown.center().x(), shown.center().y())
            avoid(part, self.diagram.model)
        area = _area(part)
        try:
            self.diagram.insert(part)
        except LabControlError as error:  # 子系統超過層數的上限
            self.failed.emit("無法貼上", error)
            return
        self._fitted = False
        if not shown.contains(area):
            self.ensureVisible(area, _MARGIN, _MARGIN)

    # --- 子系統 ---

    def _show_level(self) -> None:
        """換到另一層時顯示全部的模組；同一層的畫面不變。"""
        if self.diagram.path != self._level:
            self._level = self.diagram.path
            self.fit()

    def _open_level(self, path: tuple[str, ...]) -> None:
        if not self._dragging:
            self._cancel_wire()
            self.diagram.open_level(path)

    def can_enter(self) -> bool:
        """只選取了一個可以進入的子系統。"""
        chosen = self.diagram.selection
        return len(chosen) == 1 and can_enter(self.diagram.model, chosen[0])

    def enter(self) -> None:
        """進入選取的子系統；執行中也可以。"""
        if self.can_enter():
            self._open_level((*self.diagram.path, *self.diagram.selection))

    def leave(self) -> None:
        """返回外面一層。"""
        if self.diagram.path:
            self._open_level(self.diagram.path[:-1])

    def reveal(self, paths: Collection[str]) -> None:
        """顯示並選取 ``paths`` 的模組，需要時換到它們所在的那一層；執行中也可以。"""
        if self.diagram.root is None or self._dragging:
            return
        self._cancel_wire()
        present = {path for path, _, _ in self.diagram.root.walk()}
        found = [path for path in paths if path in present]
        if not found:
            self._tell_briefly("這個模組已經不在模型中")
            return
        level, chosen = common_level(found)
        self.diagram.open_level(level)
        self.diagram.clearSelection()
        area = QRectF()
        for block_id in chosen:
            item = self.diagram.blocks[block_id]
            item.setSelected(True)
            area |= item.sceneBoundingRect()
        shown = self.mapToScene(self.viewport().rect()).boundingRect()
        if shown.contains(area):  # 已經看得見時不捲動，畫面才不會跳動
            return
        if area.width() > shown.width() or area.height() > shown.height():
            self.fit()
            return
        self._fitted = False
        self.centerOn(area.center())

    def group(self) -> None:
        """把選取的模組收成子系統。"""
        if self.diagram.model is None or self._dragging or not self._changeable("建立子系統"):
            return
        self._cancel_wire()
        if not self.diagram.selection:
            self._tell_briefly("先選取要收成子系統的模組")
            return
        try:
            self.diagram.group_selection()
        except LabControlError as error:
            self.failed.emit("無法建立子系統", error)

    def toggle_probes(self) -> None:
        """在選取的連線或模組加上或移除探針；執行中也可以。"""
        if self.diagram.model is None or self._dragging:
            return
        self._cancel_wire()
        if not self.diagram.toggle_probes():
            self._tell_briefly("先選取要顯示目前數值的連線，或有輸出的模組")

    def request_panel(self) -> None:
        """把選取的模組或連線加到操作面板；執行中也可以。"""
        if self.diagram.model is None or self._dragging:
            return
        self._cancel_wire()
        try:
            target = self.diagram.panel_target()
        except LabControlError as error:
            self._tell_briefly(f"不能加到面板：{error.reason}；{error.fix}")
            return
        self.panel_requested.emit(*target)

    def edit_breakpoint(self) -> None:
        """設定或移除選取的連線或模組的斷點；執行中也可以。"""
        if self.diagram.model is None or self._dragging:
            return
        self._cancel_wire()
        targets = self.diagram.breakpoint_targets()
        if not targets:
            chosen = self.diagram.probe_targets()
            self._tell_briefly(
                "這個輸出還沒有接到訊號來源，不能設定斷點"
                if chosen
                else "先選取要設定斷點的連線，或有輸出的模組"
            )
            return
        dialog = BreakpointDialog(targets, self.diagram.set_breakpoint, self)
        dialog.exec()
        dialog.deleteLater()

    def can_store(self) -> bool:
        """只選取了一個可以存入模組庫的子系統。"""
        return self.library is not None and self.editable and self.can_enter()

    def request_store(self) -> None:
        if self.can_store() and not self._dragging:
            self._cancel_wire()
            self.store_requested.emit()

    def tell(self, text: str) -> None:
        """在畫布下緣顯示幾秒的說明。"""
        self._tell_briefly(text)

    def _changeable(self, what: str) -> bool:
        if not self.editable:
            self._tell_briefly(f"執行中不能{what}，須先停止")
        return self.editable

    def context_menu(self, at: QPointF | None = None) -> QMenu:
        """按右鍵的選單。``at`` 是畫面上的位置，用來決定貼到哪裡；以鍵盤開啟時省略。"""
        diagram, chosen = self.diagram, self.diagram.selection
        links = any(item.isSelected() for item in diagram.links)
        outputs = diagram.probe_targets()
        remove = bool(outputs) and diagram.probed(outputs)
        clip = QApplication.clipboard().mimeData()
        pasteable = clip is not None and clip.hasFormat(MIME)
        menu = QMenu(self)
        # 按鍵只寫在文字中：由 keyPressEvent 處理，另外設定快速鍵會重複。
        for text, enabled, slot in (
            ("修改…\tEnter", len(chosen) == 1, self.request_edit),
            ("剪下\tCtrl+X", self.editable and bool(chosen), self.cut),
            ("複製\tCtrl+C", bool(chosen), self.copy),
            ("貼上\tCtrl+V", self.editable and pasteable, lambda: self.paste(at)),
            ("刪除\tDelete", self.editable and (bool(chosen) or links), self._delete),
            ("進入子系統\tCtrl+Enter", self.can_enter(), self.enter),
            ("返回上一層\tAlt+↑", bool(diagram.path), self.leave),
            ("建立子系統\tCtrl+G", self.editable and bool(chosen), self.group),
            ("存入模組庫…", self.can_store(), self.request_store),
            ("元件規格…", len(chosen) == 1, self.request_parts),
            (f"{'移除' if remove else '加上'}探針\tP", bool(outputs), self.toggle_probes),
            ("斷點…\tB", bool(outputs), self.edit_breakpoint),
            ("加到面板…\tM", len(chosen) == 1 or links and not chosen, self.request_panel),
        ):
            action = menu.addAction(text)
            action.setEnabled(enabled)
            action.triggered.connect(lambda _=False, run=slot: run())
        return menu

    def _select_at(self, at: QPointF) -> None:
        """按右鍵時選取指到的部分；已經選取時保留全部的選取。"""
        where = self.mapToScene(at.toPoint())
        block_id = self.diagram.block_at(where)
        if block_id is not None:
            hit = [self.diagram.blocks[block_id]]
        else:
            hit = self.diagram.links_at(where)
        if not any(item.isSelected() for item in hit):
            self.diagram.clearSelection()
            for item in hit:
                item.setSelected(True)

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        event.accept()
        if self.diagram.model is None or self._dragging:
            return
        at = None
        if event.reason() is not QContextMenuEvent.Reason.Keyboard:
            at = QPointF(event.pos())
            self._select_at(at)
        menu = self.context_menu(at)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.popup(event.globalPos())

    def request_edit(self) -> None:
        """修改選取的模組；沒有選取或選取兩個以上時不處理。"""
        chosen = self.diagram.selection
        if len(chosen) == 1 and self._wire is None and not self.diagram.moving:
            self._cancel_wire()  # 收起先前的說明
            self.edit_requested.emit(self.diagram.levels.full_id(chosen[0]))

    def request_parts(self) -> None:
        """開啟元件規格庫；沒有選取模組時只能檢視。"""
        if not self._dragging:
            self._cancel_wire()
            self.parts_requested.emit()

    def can_go(self, offset: int) -> bool:
        """能否復原（-1）或重做（1）。執行中只能復原與重做移動。"""
        history = self.diagram.history
        if history is None or (history.undo_label if offset < 0 else history.redo_label) is None:
            return False
        return self.editable or not history.rewires(offset)

    def undo(self) -> None:
        self._go(-1)

    def redo(self) -> None:
        self._go(1)

    def _go(self, offset: int) -> None:
        if self._wire is not None and self._wire.dragged or not self.can_go(offset):
            return
        self._cancel_wire()  # 收起先前的說明
        affected = self.diagram.go(offset)
        if affected is None:
            return
        self._fitted = False
        if affected:
            area = QRectF()
            for block_id in affected:
                area |= self.diagram.blocks[block_id].sceneBoundingRect()
            visible_area = self.mapToScene(self.viewport().rect()).boundingRect()
            if not visible_area.intersects(area):  # 看得見一部分時不捲動，畫面才不會跳動
                self.centerOn(area.center())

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
        elif self._over_port:
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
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
        self._place_notice()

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
        elif self._pan is None and left:  # 右鍵由 contextMenuEvent 處理，不可先清除選取
            self._fitted = False
            self._cancel_wire()
            if not self._press_port(event):
                super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        at = self.mapToScene(event.position().toPoint())
        block_id = self.diagram.block_at(at) if self.diagram.model is not None else None
        left = event.button() is Qt.MouseButton.LeftButton
        if block_id is None or not left or self._space or self._pan is not None:
            super().mouseDoubleClickEvent(event)
            return
        self.diagram.clearSelection()
        self.diagram.blocks[block_id].setSelected(True)
        if self.can_enter():
            self.enter()
        else:
            self.request_edit()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._pan is None:
            if self._wire is not None:
                self._move_wire(event)
                return
            super().mouseMoveEvent(event)
            if event.buttons() == Qt.MouseButton.NoButton:
                at = self.mapToScene(event.position().toPoint())
                over = self.editable and self._port_at(at) is not None
                if over != self._over_port:
                    self._over_port = over
                    self._show_cursor()
            return
        at = event.position().toPoint()
        self._scroll(self._pan.x() - at.x(), self._pan.y() - at.y())
        self._pan = at
        self._fitted = False

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._wire is not None:
            if event.button() is Qt.MouseButton.LeftButton:
                self._release_wire(event)
        elif self._pan is None:
            super().mouseReleaseEvent(event)
        elif event.buttons() == Qt.MouseButton.NoButton:
            self._stop_pan()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        plain = not modifiers
        ctrl = modifiers == Qt.KeyboardModifier.ControlModifier
        enter = event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        undo = _UNDO_KEYS.get((event.key(), event.modifiers()))
        if undo is not None:
            self._go(undo)
        elif event.matches(QKeySequence.StandardKey.SelectAll):
            self.diagram.select_all()
        elif event.matches(QKeySequence.StandardKey.Copy):
            self.copy()
        elif event.matches(QKeySequence.StandardKey.Cut):
            if not event.isAutoRepeat():
                self.cut()
        elif event.matches(QKeySequence.StandardKey.Paste):
            if not event.isAutoRepeat():  # 按住不放時只貼上一次
                self.paste()
        elif event.matches(QKeySequence.StandardKey.ZoomIn):
            self.zoom_by(_ZOOM_STEP)
        elif event.matches(QKeySequence.StandardKey.ZoomOut):
            self.zoom_by(1 / _ZOOM_STEP)
        elif plain and event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if self._wire is None:  # 拖曳途中不處理，和方向鍵相同
                self._delete()
        elif plain and enter:
            self.request_edit()
        elif ctrl and enter:
            if not event.isAutoRepeat():
                self.enter()
        elif modifiers == Qt.KeyboardModifier.AltModifier and event.key() == Qt.Key.Key_Up:
            if not event.isAutoRepeat():  # 按住不放時只返回一層
                self.leave()
        elif ctrl and event.key() == Qt.Key.Key_G:
            if not event.isAutoRepeat():
                self.group()
        elif plain and event.key() == Qt.Key.Key_P:
            if not event.isAutoRepeat():  # 按住不放時不可反覆切換
                self.toggle_probes()
        elif plain and event.key() == Qt.Key.Key_B:
            if not event.isAutoRepeat():
                self.edit_breakpoint()
        elif plain and event.key() == Qt.Key.Key_M:
            if not event.isAutoRepeat():
                self.request_panel()
        elif plain and event.key() in _ARROWS:
            if self._wire is None:
                self._nudge(*_ARROWS[event.key()], repeated=event.isAutoRepeat())
        elif plain and event.key() == Qt.Key.Key_Home:
            self.fit()
        elif plain and event.key() == Qt.Key.Key_Escape:
            if not self._cancel_wire() and not self.diagram.cancel():
                self.diagram.clearSelection()
        elif plain and event.key() == Qt.Key.Key_Space:
            self._space = True
            self._show_cursor()
        else:
            event.ignore()  # 沒有使用的按鍵交給上層

    def _nudge(self, dx: int, dy: int, *, repeated: bool) -> None:
        self.diagram.nudge(dx, dy, repeated=repeated)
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

    settings_changed = Signal(object)  # 新的模擬設定；在 ``edited`` 與 ``touched`` 之前發出
    edited = Signal()  # 模型的內容或模擬設定改變；只移動位置時不發出
    touched = Signal()  # 內容或位置改變，是否需要存檔可能不同
    edit_requested = Signal(str)  # 要修改的模組的路徑；由主視窗呼叫 ``edit_block``
    failed = Signal(str, object)  # 標題與錯誤，由主視窗顯示
    library_changed = Signal()  # 重新讀取了使用者模組庫
    breakpoints_changed = Signal()  # 使用者設定或移除了斷點
    relocated = Signal(object)  # 模組的路徑改變（``Moves``）；在 ``edited`` 與 ``touched`` 之前發出
    panel_requested = Signal(str, object)  # 加到操作面板的模組的路徑，與輸出或 None

    def __init__(
        self,
        registry: BlockRegistry,
        library: UserLibrary | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.library = library
        self.canvas = DiagramCanvas()
        self.canvas.library = library
        self.canvas.store_requested.connect(self.store_module)
        self.canvas.failed.connect(self.failed)
        self.canvas.diagram.settings_changed.connect(self.settings_changed)
        self.canvas.diagram.changed.connect(self.edited)
        self.canvas.diagram.history_changed.connect(self.touched)
        self.canvas.diagram.relocated.connect(self.relocated)
        self.canvas.edit_requested.connect(self.edit_requested)
        self.canvas.panel_requested.connect(self.panel_requested)
        self.palette_view = BlockPalette(registry, library)
        self.palette_view.chosen.connect(self.canvas.add_block)
        self.palette_button = QPushButton("模組面板")
        self.palette_button.setCheckable(True)
        self.palette_button.setChecked(True)
        self.palette_button.setToolTip("顯示或隱藏模組面板")
        self.palette_button.toggled.connect(self.palette_view.setVisible)
        self.modify_button = QPushButton("修改…")
        self.modify_button.setToolTip("修改選取的模組的名稱與參數（雙擊模組或按 Enter）")
        self.modify_button.clicked.connect(self.canvas.request_edit)
        self.canvas.diagram.selectionChanged.connect(self._show_selection)
        self.probe_button = QPushButton("探針")
        self.probe_button.setToolTip("在選取的連線或模組的輸出旁顯示目前數值，再按一次移除（P）")
        self.probe_button.clicked.connect(self.canvas.toggle_probes)
        self.breakpoint_button = QPushButton("斷點…")
        self.breakpoint_button.setToolTip("選取的連線或模組的輸出符合條件時暫停（B）")
        self.breakpoint_button.clicked.connect(self.canvas.edit_breakpoint)
        self.canvas.diagram.breakpoints_changed.connect(self.breakpoints_changed)
        self.panel_button = QPushButton("加到面板…")
        self.panel_button.setToolTip(
            "以選取的模組或連線加入操作面板的元件，用來調整參數或顯示輸出（M）"
        )
        self.panel_button.clicked.connect(self.canvas.request_panel)
        self.undo_button = QPushButton("復原")
        self.undo_button.clicked.connect(self.canvas.undo)
        self.redo_button = QPushButton("重做")
        self.redo_button.clicked.connect(self.canvas.redo)
        self.leave_button = QPushButton("返回上一層")
        self.leave_button.setToolTip("回到外面一層（Alt+↑）")
        self.leave_button.clicked.connect(self.canvas.leave)
        self.enter_button = QPushButton("進入子系統")
        self.enter_button.setToolTip("顯示選取的子系統的內容（雙擊或按 Ctrl+Enter）")
        self.enter_button.clicked.connect(self.canvas.enter)
        self.group_button = QPushButton("建立子系統")
        self.group_button.setToolTip("把選取的模組收成一個子系統（Ctrl+G）")
        self.group_button.clicked.connect(self.canvas.group)
        self.store_button = QPushButton("存入模組庫…")
        self.store_button.setToolTip("把選取的子系統存成檔案，在其他模型重複使用")
        self.store_button.clicked.connect(self.canvas.request_store)
        self.level_label = plain_label()
        # 名稱再長也不撐大視窗；完整的內容在提示中。
        self.level_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.canvas.diagram.level_changed.connect(self._show_level)
        for button in (
            self.modify_button,
            self.probe_button,
            self.breakpoint_button,
            self.panel_button,
            self.undo_button,
            self.redo_button,
            self.leave_button,
            self.enter_button,
            self.group_button,
            self.store_button,
        ):
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)  # 按下後仍可在畫布上用鍵盤操作
        self.canvas.diagram.history_changed.connect(self._show_history)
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
        for button in (self.undo_button, self.redo_button, self.out_button, self.in_button):
            # 預設的最小寬度比文字大得多；整列太寬時，操作面板就排不下兩欄。
            button.setFixedWidth(
                button.fontMetrics().horizontalAdvance(button.text()) + _BUTTON_PAD
            )
        bar = QHBoxLayout()
        for widget in (
            self.palette_button,
            self.modify_button,
            self.panel_button,
            self.undo_button,
            self.redo_button,
            self.fit_button,
            self.out_button,
            self.in_button,
            self.zoom_label,
        ):
            bar.addWidget(widget)
        bar.addStretch(1)
        levels = QHBoxLayout()
        levels.addWidget(self.leave_button)
        levels.addWidget(self.level_label, 1)
        levels.addWidget(self.probe_button)
        levels.addWidget(self.breakpoint_button)
        levels.addWidget(self.enter_button)
        levels.addWidget(self.group_button)
        levels.addWidget(self.store_button)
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
        layout.addLayout(levels)
        layout.addWidget(self.splitter, 1)
        layout.addWidget(self.hint)
        self._show_hint()
        self.canvas.zoom_changed.connect(self._show_zoom)
        self._show_zoom()
        self._show_history()
        self._show_selection()
        self._show_level()

    def set_model(self, model: Model | None, settings: SimulationSettings | None = None) -> None:
        """顯示模型；還沒有位置的模組會自動排列。``settings`` 只用於復原，不顯示在方塊圖上。"""
        self.canvas.set_model(model, settings)

    def set_plan(self, plan: Plan | None) -> None:
        """探針改為顯示另一次模擬的訊號，數值先空白。"""
        self.canvas.diagram.set_plan(plan)

    def show_values(self, values: Sequence[Any]) -> None:
        """更新探針。``values`` 的順序與計畫相同；還沒有值時是空的。"""
        self.canvas.diagram.show_values(values)

    def set_editable(self, editable: bool) -> None:
        """執行中不可增減模組與連線；移動位置不受影響。"""
        if editable != self.canvas.editable:
            self.canvas.editable = editable
            self._show_hint()
            self._show_history()
            self._show_selection()

    def edit_simulation(self) -> None:
        """開啟模擬設定；執行中不可修改。"""
        diagram = self.canvas.diagram
        if diagram.history is None or not self.canvas.editable:
            return
        dialog = SimulationDialog(
            diagram.history.settings,
            plan_to_check(diagram.root),
            diagram.configure_simulation,
            self,
        )
        dialog.exec()
        dialog.deleteLater()

    def edit_block(self, path: str, adjusted: Mapping[str, Any]) -> None:
        """開啟模組的屬性；執行中只能檢視。``adjusted`` 是操作面板目前調整成的值。"""
        diagram = self.canvas.diagram
        *level, block_id = path.split(SEPARATOR)
        diagram.open_level(tuple(level))

        def apply(name: str, params: Mapping[str, Any]) -> None:
            diagram.configure(block_id, name, params)

        dialog = BlockDialog(
            diagram.model,
            block_id,
            apply if self.canvas.editable else None,
            adjusted,
            self,
        )
        dialog.exec()
        dialog.deleteLater()

    def reload_library(self) -> None:
        """重新讀取模組檔：可能由其他程式或其他人改過。模型不變。"""
        if self.library is not None:
            self.library.reload()
            self.palette_view.show_library(self.library)
            self.library_changed.emit()

    def store_module(self) -> None:
        """把選取的子系統存入模組庫。"""
        if not self.canvas.can_store():
            return
        diagram = self.canvas.diagram
        self.reload_library()
        (block_id,) = diagram.selection
        path = diagram.levels.full_id(block_id)
        node = diagram.model.node(block_id)
        use = None if node.library is None else use_of(diagram.root, path, self.library)

        def save(new: bool, name: str, description: str) -> None:
            def write(model: Model, block_id: str) -> UserModule:
                if new:
                    return save_new(model, block_id, self.library, name, description)
                return save_revision(
                    model, block_id, self.library, name=name, description=description
                )

            module = diagram.store(block_id, write)
            self.palette_view.show_library(self.library)
            if not new and module.ref == node.library:
                self.canvas.tell("和模組庫的版本完全相同，沒有存成新版")
            else:
                self.canvas.tell(f"已存入模組庫：「{module.name}」第 {module.revision} 版")

        dialog = StoreDialog(node.name, use, self.library.folder, save, self)
        dialog.exec()
        dialog.deleteLater()

    def update_modules(self) -> list[tuple[str, str]] | None:
        """選擇要更新的使用者模組；回傳連線被刪除的模組與埠，沒有更新時為 None。"""
        diagram, result = self.canvas.diagram, None
        if diagram.root is None or self.library is None or not self.canvas.editable:
            return None
        self.reload_library()

        def apply(chosen: Sequence[Use]) -> None:
            nonlocal result
            result = diagram.update_modules(chosen, self.library)

        dialog = UpdateDialog(uses(diagram.root, self.library), self.library.folder, apply, self)
        dialog.exec()
        dialog.deleteLater()
        return result

    def _show_selection(self) -> None:
        count = len(self.canvas.diagram.selection)
        self.modify_button.setEnabled(count == 1)
        self.enter_button.setEnabled(self.canvas.can_enter())
        self.group_button.setEnabled(self.canvas.editable and count > 0)
        self.store_button.setEnabled(self.canvas.can_store())

    def _show_level(self) -> None:
        levels = self.canvas.diagram.levels
        names = [] if levels is None else levels.names
        text = visible(NAME_SEPARATOR.join(["最上層", *names]))
        self.level_label.setText(f"位置：{text}")
        self.level_label.setToolTip(f"<span>{html.escape(text)}</span>")
        self.leave_button.setEnabled(bool(names))

    def _show_history(self) -> None:
        history = self.canvas.diagram.history
        for button, offset, name, keys in (
            (self.undo_button, -1, "復原", "Ctrl+Z"),
            (self.redo_button, 1, "重做", "Ctrl+Y"),
        ):
            label = None
            if history is not None:
                label = history.undo_label if offset < 0 else history.redo_label
            button.setEnabled(self.canvas.can_go(offset))
            # 模組名稱可能來自別人的檔案，不可被當成 HTML。
            what = "" if label is None else f"：{html.escape(visible(label))}"
            button.setToolTip(f"<span>{name}{what}（{keys}）</span>")

    def _show_hint(self) -> None:
        warning = "" if self.canvas.editable else "執行中不能修改模型，須先停止。"
        self.hint.setText(f"{warning}{_HINT}。")

    def _show_zoom(self) -> None:
        self.zoom_label.setText(f"{self.canvas.zoom:.0%}")
        self.out_button.setEnabled(self.canvas.zoom > MIN_ZOOM)
        self.in_button.setEnabled(self.canvas.zoom < MAX_ZOOM)


def _source_port(tree: Expanded, ref: PortRef) -> PortSpec | None:
    """真正產生 ``ref`` 的訊號的埠，才有單位與列舉的選項；中途沒有接上時為 None。"""
    source = origin(tree, ref)
    if source is None:
        return None
    ports = tree.nodes[source.block_id].block.output_ports
    return next((port for port in ports if port.name == source.port), None)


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
        if node.library is not None:
            lines.append(f"取自使用者模組庫，第 {node.library.revision} 版")
    return "<br>".join(html.escape(visible(line)).replace("\n", "<br>") for line in lines)
