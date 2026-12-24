"""顯示元件的共同部分：顏色、字型、分成底圖與目前值的畫面，以及顯示元件的介面。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPaintEvent, QPalette, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

from labcontrol.apps.binding import SignalBinding, SignalsBinding
from labcontrol.core.spec import ParameterError
from labcontrol.gui.panel_item import PanelItem, is_dark

NO_DATA = "沒有資料"
NOT_A_NUMBER = "不是有效的數值"

# 顏色名稱對應淺色與深色背景使用的顏色。
COLORS = {
    "green": ("#2e7d32", "#66bb6a"),
    "yellow": ("#f9a825", "#ffca28"),
    "red": ("#c62828", "#ef5350"),
    "blue": ("#1565c0", "#42a5f5"),
    "gray": ("#757575", "#9e9e9e"),
}
COLOR_NAMES = {"green": "綠", "yellow": "黃", "red": "紅", "blue": "藍"}


def themed_color(name: str, palette: QPalette) -> QColor:
    return QColor(COLORS[name][is_dark(palette)])


def sized_font(base: QFont, pixels: float) -> QFont:
    font = QFont(base)
    font.setPixelSize(max(int(pixels), 1))
    return font


class Canvas(QWidget):
    """畫面分成不常改變的底圖與目前值。

    底圖存成圖片。計算與介面共用直譯器鎖，每次呼叫 Qt 都可能要等待，更新時呼叫越少越好。
    """

    def __init__(self, hint: QSize, minimum: QSize) -> None:
        super().__init__()
        self._hint, self._minimum = hint, minimum
        self._face = QPixmap()
        self._face_key: tuple = ()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def sizeHint(self) -> QSize:
        return self._hint

    def minimumSizeHint(self) -> QSize:
        return self._minimum

    def paintEvent(self, event: QPaintEvent) -> None:
        palette, ratio = self.palette(), self.devicePixelRatioF()
        group = palette.currentColorGroup()  # 停用時顏色不同
        key = (self.size(), ratio, palette.cacheKey(), group, self.font().key())
        if key != self._face_key:
            self._face_key = key
            self._face = QPixmap(self.size() * ratio)
            self._face.setDevicePixelRatio(ratio)
            self._face.fill(Qt.GlobalColor.transparent)
            painter = QPainter(self._face)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setFont(self.font())
            self.draw_face(painter, palette)
            painter.end()
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._face)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.draw_value(painter, palette)
        painter.end()

    def draw_face(self, painter: QPainter, palette: QPalette) -> None:
        """不隨數值改變的部分。"""

    def draw_value(self, painter: QPainter, palette: QPalette) -> None:
        """目前值。"""
        raise NotImplementedError


class Display(PanelItem):
    """顯示元件的共同介面。"""

    binding_type: ClassVar[type[SignalBinding | SignalsBinding]] = SignalBinding
    accepts_text = False

    def __init__(
        self, properties: Mapping[str, Any] | None = None, parent: QWidget | None = None
    ) -> None:
        super().__init__(properties, parent)
        self._value: Any = None

    @property
    def value(self) -> Any:
        """目前顯示的值；還沒有資料時是 ``None``。"""
        return self._value

    def set_value(self, value: Any) -> None:
        """更新顯示。可用單一數值或布林；``None`` 清除目前值。"""
        if value is not None:
            value = self._single(value)
        self._value = value
        self._show()

    def _single(self, value: Any) -> Any:
        array = np.asarray(value)
        if array.ndim != 0 or array.dtype.kind not in "biuf":
            raise ParameterError(f"{self.label}只能顯示單一數值", fix="選擇向量或矩陣中的一個元素")
        return array.item()

    def _show(self) -> None:
        raise NotImplementedError
