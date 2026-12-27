"""顯示一格影像，並以滑鼠選取位置與範圍。

座標和 ``analysis/tracking.py`` 相同：單位是像素，左上角像素的中心是（0, 0），x 向右、y 向下。
"""

from __future__ import annotations

import enum
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainterPath, QPen, QPixmap, QTransform
from PySide6.QtWidgets import QGraphicsScene, QGraphicsView, QWidget

_WHEEL = 1.0015  # 滾輪每一單位的倍率；一格是 120 單位
_LARGEST = 40.0  # 一個影像的像素最多放大成幾個畫面的像素
_LEAST = 3.0  # 拖曳小於這麼多個影像的像素時，當成按錯


class Pick(enum.Enum):
    """滑鼠左鍵的用途。"""

    NONE = "移動畫面"
    POINT = "一點"
    BOX = "範圍"
    LINE = "兩點"


@dataclass(frozen=True)
class Mark:
    """畫在影像上的標示。``path`` 是（x, y）的線，NaN 處斷開；``label`` 寫在 ``at`` 旁。"""

    color: str
    path: Sequence[tuple[float, float]] = ()
    cross: tuple[float, float] | None = None
    circle: tuple[float, float, float] | None = None  # 中心與半徑
    label: str = ""
    at: tuple[float, float] | None = None


class FrameView(QGraphicsView):
    """滾輪縮放；沒有選取的工作時，以左鍵拖曳移動。

    ``picked`` 傳回一點（x, y），或拖曳的起點與終點（x1, y1, x2, y2）。
    """

    picked = Signal(tuple)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setBackgroundBrush(QColor("#303030"))
        self.setMinimumSize(320, 240)
        self._picture = self.scene().addPixmap(QPixmap())
        self._picture.setOffset(-0.5, -0.5)  # 使像素的中心落在整數的座標
        self._size = (0, 0)
        self._whole = True  # 顯示整個影像，直到使用者自行縮放
        self._items: list = []
        self._pick = Pick.NONE
        self._start: tuple[float, float] | None = None
        self._rubber = self.scene().addPath(QPainterPath(), _pen("#ffffff", 1.5))
        self._rubber.setZValue(3)
        self.set_pick(Pick.NONE)

    def show_image(self, image: np.ndarray) -> None:
        height, width = image.shape[:2]
        picture = QImage(image.data, width, height, 3 * width, QImage.Format.Format_RGB888)
        self._picture.setPixmap(QPixmap.fromImage(picture))  # 會複製內容
        if (width, height) != self._size:
            self._size = (width, height)
            self.scene().setSceneRect(QRectF(-0.5, -0.5, width, height))
            self.show_all()

    def show_marks(self, marks: Sequence[Mark]) -> None:
        for item in self._items:
            self.scene().removeItem(item)
        self._items = []
        for mark in marks:
            path = QPainterPath()
            gap = True
            for x, y in mark.path:
                if math.isnan(x) or math.isnan(y):
                    gap = True
                    continue
                (path.moveTo if gap else path.lineTo)(x, y)
                gap = False
            if mark.circle is not None:
                x, y, radius = mark.circle
                path.addEllipse(QPointF(x, y), radius, radius)
            # 先畫較粗的深色，任何顏色的影像上都看得見
            for color, width, layer in (("#000000", 4.0, 1), (mark.color, 2.0, 2)):
                self._items.append(self.scene().addPath(path, _pen(color, width)))
                self._items[-1].setZValue(layer)
                if mark.cross is not None:
                    self._add_cross(mark.cross, _pen(color, width), layer)
            if mark.label and mark.at is not None:
                self._add_label(mark)

    def _add_cross(self, at: tuple[float, float], pen: QPen, layer: int) -> None:
        """大小不隨縮放改變，中央留空才看得到選取的位置。"""
        path = QPainterPath()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            path.moveTo(3 * dx, 3 * dy)
            path.lineTo(11 * dx, 11 * dy)
        self._add_fixed(self.scene().addPath(path, pen), at, layer)

    def _add_label(self, mark: Mark) -> None:
        text = self.scene().addSimpleText(mark.label)
        text.setBrush(QColor(mark.color))
        box = self.scene().addRect(
            text.boundingRect().adjusted(-3, -1, 3, 1),
            QPen(Qt.PenStyle.NoPen),
            QColor(0, 0, 0, 170),
        )
        text.setParentItem(box)
        x, y = mark.at
        self._add_fixed(box, (x, y), 2)
        # 靠近右側時改寫在左邊，文字才不會超出影像
        width = box.boundingRect().width()
        right = self.mapFromScene(QPointF(x, y)).x() + width + 20 > self.viewport().width()
        box.setTransform(QTransform.fromTranslate(-width - 8 if right else 14, 8))

    def _add_fixed(self, item, at: tuple[float, float], layer: int) -> None:
        item.setFlag(item.GraphicsItemFlag.ItemIgnoresTransformations)
        item.setPos(*at)
        item.setZValue(layer)
        self._items.append(item)

    # --- 縮放 ---

    def show_all(self) -> None:
        self._whole = True
        self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._whole:
            self.show_all()

    def wheelEvent(self, event) -> None:
        factor = _WHEEL ** event.angleDelta().y()
        now = self.transform().m11()
        area, (width, height) = self.viewport(), self._size
        if not width:
            return
        whole = min(area.width() / width, area.height() / height)
        wanted = min(max(now * factor, whole), _LARGEST)
        if wanted <= whole:
            self.show_all()
        else:
            self._whole = False
            at = event.position().toPoint()
            fixed = self.mapToScene(at)
            self.scale(wanted / now, wanted / now)
            moved = self.mapFromScene(fixed) - at  # 游標下的位置不變
            for bar, offset in (
                (self.horizontalScrollBar(), moved.x()),
                (self.verticalScrollBar(), moved.y()),
            ):
                bar.setValue(bar.value() + offset)
        event.accept()

    # --- 選取 ---

    def set_pick(self, pick: Pick) -> None:
        self._pick, self._start = pick, None
        self._rubber.setPath(QPainterPath())
        drag = QGraphicsView.DragMode
        self.setDragMode(drag.ScrollHandDrag if pick is Pick.NONE else drag.NoDrag)
        if pick is not Pick.NONE:
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)

    def _place(self, event) -> tuple[float, float]:
        """游標在影像中的位置，超出時取邊緣。"""
        at = self.mapToScene(event.position().toPoint())
        width, height = self._size
        return min(max(at.x(), -0.5), width - 0.5), min(max(at.y(), -0.5), height - 0.5)

    def mousePressEvent(self, event) -> None:
        if self._pick is Pick.NONE or event.button() is not Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        at = self.mapToScene(event.position().toPoint())
        if not self.sceneRect().contains(at):  # 影像以外的空白
            return
        if self._pick is Pick.POINT:
            self.picked.emit(self._place(event))
        else:
            self._start = self._place(event)

    def mouseMoveEvent(self, event) -> None:
        if self._start is None:
            super().mouseMoveEvent(event)
            return
        (x1, y1), (x2, y2) = self._start, self._place(event)
        path = QPainterPath()
        if self._pick is Pick.BOX:
            path.addRect(QRectF(QPointF(x1, y1), QPointF(x2, y2)).normalized())
        else:
            path.moveTo(x1, y1)
            path.lineTo(x2, y2)
        self._rubber.setPath(path)

    def mouseReleaseEvent(self, event) -> None:
        if self._start is None:
            super().mouseReleaseEvent(event)
            return
        start, end, self._start = self._start, self._place(event), None
        self._rubber.setPath(QPainterPath())
        if math.dist(start, end) >= _LEAST:
            self.picked.emit((*start, *end))


def _pen(color: str, width: float) -> QPen:
    pen = QPen(QColor(color), width)
    pen.setCosmetic(True)  # 粗細不隨縮放改變
    return pen
