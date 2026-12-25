"""方塊圖上的斷點標記：畫在輸出埠右側的連線上。"""

from __future__ import annotations

import html

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import QApplication, QGraphicsItem, QWidget

from labcontrol.core.errors import visible
from labcontrol.core.model import PortRef
from labcontrol.gui.display_base import themed_color

_GAP = 5  # 輸出埠到圓點左緣
_RADIUS, _LARGEST, _PIXELS = 4, 16, 3.5  # 半徑、縮小時最多放大到多少，以及希望在畫面上維持的大小
_RING = 0.6  # 觸發時外圈的寬度是半徑的幾倍；等比例，縮小時才看得見


class BreakpointItem(QGraphicsItem):
    """位置是輸出埠。實心表示有作用，空心表示沒有作用；觸發時加上外圈。"""

    def __init__(self, source: PortRef) -> None:
        super().__init__()
        self.source = source
        self.problem = ""  # 沒有作用的原因
        self.hit = False
        self._radius = float(_RADIUS)  # 上次畫出的半徑
        self.setZValue(2)  # 在模組與探針之上

    def show_state(self, text: str, problem: str, hit: bool) -> None:
        """``text`` 說明在哪裡、什麼條件。"""
        self.problem, self.hit = problem, hit
        # 名稱可能來自別人的檔案，不可被當成 HTML。
        lines = [f"斷點：{text}"] + [f"沒有作用：{problem}"] * bool(problem)
        body = "<br>".join(html.escape(visible(line)).replace("\n", "<br>") for line in lines)
        self.setToolTip(f"<span>{body}</span>")
        self.update()

    def boundingRect(self) -> QRectF:
        ring = _LARGEST * _RING
        size = _LARGEST + ring
        return QRectF(_GAP - ring, -size, 2 * size, 2 * size)

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        path.addEllipse(QPointF(_GAP + self._radius, 0), self._radius, self._radius)
        return path

    def paint(self, painter: QPainter, option, widget: QWidget | None = None) -> None:
        palette = widget.palette() if widget is not None else QApplication.palette()
        zoom = painter.worldTransform().m11()  # 不含螢幕的縮放比例
        self._radius = min(max(_RADIUS, _PIXELS / zoom), _LARGEST)
        center, red = QPointF(_GAP + self._radius, 0), themed_color("red", palette)
        if self.hit:
            size = self._radius * (1 + _RING)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(themed_color("yellow", palette))
            painter.drawEllipse(center, size, size)
        painter.setPen(QPen(red, 1.5))
        painter.setBrush(palette.color(QPalette.ColorRole.Base) if self.problem else red)
        painter.drawEllipse(center, self._radius - 0.75, self._radius - 0.75)
