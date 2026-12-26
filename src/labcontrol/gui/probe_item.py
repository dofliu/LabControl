"""線上探針：在方塊圖的輸出旁邊顯示目前的數值。"""

from __future__ import annotations

import html
import math
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QFontMetricsF, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import QApplication, QGraphicsItem, QWidget

from labcontrol.apps.diagram import GAP_X, WIDTH
from labcontrol.core.errors import visible
from labcontrol.core.model import PortRef
from labcontrol.core.spec import PortSpec
from labcontrol.gui.display_base import sized_font, themed_color
from labcontrol.gui.signal_table import MAX_ELEMENTS, format_value

NO_VALUE = "—"
_LEFT, _BOTTOM = 4, -3  # 相對於輸出埠：在連線的上方
_PADDING = 3
_PIXELS, _LEGIBLE = 10, 6  # 希望在畫面上維持的字的大小，以及能辨識的最小值
_WIDTH, _SIZE = GAP_X - 2 * _LEFT, 16  # 在自動排列的兩個模組之間放得下的大小
# 縮小到方塊內沒有文字時，改畫在自己的方塊內；太長時往右超出，不碰到下一個模組的名稱。
_WIDE, _LARGE, _INSIDE = WIDTH + 36, 28, 2
_CROWDED = 12  # 有兩個以上的輸出時
_LINE = 1.25  # 高度是字的幾倍
_DOT = 4


def short_texts(value: Any, port: PortSpec) -> Iterator[str]:
    """由長到短的寫法：先減少有效位數，再減少列出的元素。

    數值只會四捨五入，不會被截斷：截斷可能失去指數，看起來像另一個數值。
    """
    for digits in (6, 5, 4, 3):
        yield format_value(value, port, digits)
    size = np.size(value)
    if np.ndim(value) == 0:
        yield format_value(value, port, 2)
        return
    for limit in range(min(size, MAX_ELEMENTS) - 1, 0, -1):
        yield format_value(value, port, 3, limit)
    yield f"{'×'.join(map(str, np.shape(value)))} 個元素"


def fitted(value: Any, port: PortSpec, width: float, measure: Callable[[str], float]) -> str:
    """寬度不超過 ``width`` 的第一種寫法；都太長時用最短的。"""
    for text in short_texts(value, port):
        if measure(text) <= width:
            break
    return text


class ProbeItem(QGraphicsItem):
    """一個輸出的探針。位置是輸出埠；``crowded`` 表示這個模組有兩個以上的輸出。"""

    def __init__(self, source: PortRef, name: str, crowded: bool, detail_zoom: float) -> None:
        super().__init__()
        self.source = source
        self._name, self._crowded, self._detail_zoom = name, crowded, detail_zoom
        self._value: Any = None
        self._port: PortSpec | None = None
        self._reason = ""
        self.text = ""  # 完整的內容，數值與單位
        self.shown = ""  # 上次畫出的文字；太小而沒有畫出時是空的
        self._tag = QRectF()  # 上次畫出的範圍
        self.setZValue(1)  # 在模組之上
        self.show_value(None, None)

    def show_value(self, value: Any, port: PortSpec | None, reason: str = "") -> None:
        """``port`` 是產生訊號的埠；沒有數值時兩者都是 None，``reason`` 說明執行後也不會有的原因。"""
        text = NO_VALUE
        if port is not None:
            unit = f" {port.unit}" if port.unit not in (None, "1") else ""
            text = format_value(value, port) + unit
        if (text, reason) == (self.text, self._reason):
            return
        self._value, self._port, self.text, self._reason = value, port, text, reason
        what = reason or "還沒有數值，執行或單步後顯示" if port is None else visible(text)
        # 名稱可能來自別人的檔案，不可被當成 HTML。
        self.setToolTip(f"<span>{html.escape(self._name)}：{html.escape(what)}</span>")
        self.update()

    def boundingRect(self) -> QRectF:
        height = _LARGE * _LINE
        return QRectF(-WIDTH, -height, WIDTH + GAP_X, 2 * height)

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        path.addRect(self._tag)
        return path

    def paint(self, painter: QPainter, option, widget: QWidget | None = None) -> None:
        palette = widget.palette() if widget is not None else QApplication.palette()
        zoom = painter.worldTransform().m11()  # 不含螢幕的縮放比例
        inside = zoom < self._detail_zoom
        width, largest = (_WIDE, _LARGE) if inside else (_WIDTH, _SIZE)
        if self._crowded:
            largest = _CROWDED
        size = math.floor(min(max(_PIXELS, _PIXELS / zoom), largest))
        color = themed_color("green", palette)
        if size * zoom < _LEGIBLE:  # 看不清楚時只標示位置
            self.shown, self._tag = "", QRectF(-_DOT, -_DOT, 2 * _DOT, 2 * _DOT)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawEllipse(QPointF(0, 0), _DOT, _DOT)
            return
        font = sized_font(QApplication.font(), size)
        metrics = QFontMetricsF(font)
        room = width - 2 * _PADDING
        text = NO_VALUE
        if self._port is not None:
            text = fitted(self._value, self._port, room, metrics.horizontalAdvance)
            if self._port.enum is not None:  # 選項的名稱可以截斷
                text = metrics.elidedText(text, Qt.TextElideMode.ElideRight, room)
        self.shown = text
        height, width = size * _LINE, metrics.horizontalAdvance(text) + 2 * _PADDING
        if inside:
            left = max(-_INSIDE - width, _INSIDE - WIDTH)
            self._tag = QRectF(left, -height / 2, width, height)
        else:
            self._tag = QRectF(_LEFT, _BOTTOM - height, width, height)
        painter.setPen(QPen(color, 1))
        painter.setBrush(palette.color(QPalette.ColorRole.Base))
        painter.drawRoundedRect(self._tag, 2, 2)
        painter.setFont(font)
        painter.setPen(palette.color(QPalette.ColorRole.Text))
        flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextDontClip
        painter.drawText(self._tag, flags, text)
