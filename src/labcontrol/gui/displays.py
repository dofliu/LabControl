"""操作面板的顯示元件：指示燈、儀表、液位、數值顯示。

元件不認識模型，由擁有者以 ``set_value`` 提供數值；``None`` 表示還沒有資料。
超出範圍、無限大與 NaN 都照實顯示並註明，不改成範圍內的值。
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Any

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPalette,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

from labcontrol.core.errors import visible
from labcontrol.core.spec import ParameterError, ParamKind, ParamSpec
from labcontrol.gui.panel_item import UNIT_TEXT, PanelItem, Text, format_number, is_dark, round_up

_FILL = 1000  # 圖形的延展比例，遠大於上下的留白
_NO_DATA = "沒有資料"
_NOT_A_NUMBER = "不是有效的數值"
_MIN_FONT = 8  # 刻度文字的最小高度（點）
# 範圍至少要是最大數值的這個比例，刻度的 10 位有效數字才分得出來。
_RESOLUTION = 1e-6

# 顏色名稱對應淺色與深色背景使用的顏色。
_COLORS = {
    "green": ("#2e7d32", "#66bb6a"),
    "yellow": ("#f9a825", "#ffca28"),
    "red": ("#c62828", "#ef5350"),
    "blue": ("#1565c0", "#42a5f5"),
}
_COLOR_NAMES = {"green": "綠", "yellow": "黃", "red": "紅", "blue": "藍"}

_Role = QPalette.ColorRole
_CENTER = Qt.AlignmentFlag.AlignCenter


def _color(name: str, palette: QPalette) -> QColor:
    return QColor(_COLORS[name][is_dark(palette)])


# --- 數值與刻度 ---


def fixed(value: float, decimals: int) -> str:
    """固定小數位數；太大時改用科學記號，捨入為 0 時不留負號。"""
    if not math.isfinite(value):
        return str(value)
    if abs(value) >= 1e12:
        return f"{value:.{decimals}e}"
    return f"{value:z.{decimals}f}"


@dataclass(frozen=True)
class Zone:
    """範圍中的一段，例如警戒區。"""

    low: float
    high: float
    color: str
    text: str


def parse_zones(text: str, minimum: float, maximum: float) -> tuple[Zone, ...]:
    """每行一段「起點 至 終點 = 顏色 說明」，依起點排序。"""
    colors = {name: key for key, name in _COLOR_NAMES.items()}
    zones = []
    for line in filter(None, map(str.strip, text.splitlines())):
        limits, _, rest = line.replace("＝", "=", 1).partition("=")
        # 中文輸入法常輸入全形數字；NFKC 換成半形。說明保留原樣。
        parts = re.split("至|~", unicodedata.normalize("NFKC", limits).replace("−", "-"))
        rest = rest.strip()
        try:
            low, high = map(float, parts)
        except ValueError:
            low = high = math.nan
        if not (math.isfinite(low) and math.isfinite(high)) or rest[:1] not in colors:
            raise ParameterError(
                f"區段「{line}」的寫法不正確",
                fix=f"寫成「8 至 10 = 紅 過高」；顏色可用{'、'.join(colors)}",
            )
        if not minimum <= low < high <= maximum:
            raise ParameterError(
                f"區段「{line}」不在範圍內或起點不小於終點",
                fix=f"起點與終點須在 {format_number(minimum)} 至 {format_number(maximum)} 之間",
            )
        zones.append(Zone(low, high, colors[rest[0]], rest[1:].removeprefix("色").strip()))
    zones.sort(key=lambda zone: zone.low)
    for before, after in zip(zones, zones[1:], strict=False):
        if after.low < before.high:
            raise ParameterError(
                f"從 {format_number(before.low)} 與 {format_number(after.low)} 開始的區段重疊",
                fix="調整起點與終點，讓各段不重疊",
            )
    return tuple(zones)


class Dial:
    """顯示範圍：數值與比例的對應、刻度、區段與數值文字。"""

    def __init__(self, minimum: float, maximum: float, zones: str = "") -> None:
        if minimum >= maximum:
            raise ParameterError("最小值必須小於最大值", fix="調整最小值或最大值")
        self.span, largest = maximum - minimum, max(abs(minimum), abs(maximum))
        if not math.isfinite(self.span):
            raise ParameterError("範圍超出可計算的大小", fix="縮小最小值與最大值的範圍")
        if self.span < _RESOLUTION * largest:
            raise ParameterError("相對於數值的大小，範圍太小而無法分辨刻度", fix="加大範圍")
        self.minimum, self.maximum, self._largest = minimum, maximum, largest
        self.zones = parse_zones(zones, minimum, maximum)
        # 至少分得出範圍的千分之一；位數固定，數值變動時文字才不會左右跳動。
        decimals = -math.floor(math.log10(self.span / 1000))
        self._decimals = max(decimals, 0)
        self._digits = max(math.floor(math.log10(largest)) + decimals + 1, 4)

    def fraction(self, value: float) -> float:
        """在範圍中的比例；超出範圍時是 0 或 1。"""
        if value <= self.minimum:
            return 0.0
        if value >= self.maximum:
            return 1.0
        return (value - self.minimum) / self.span

    def contains(self, value: float) -> bool:
        return self.minimum <= value <= self.maximum

    def ticks(self, count: int) -> list[float]:
        """間隔為 1、2 或 5 乘以 10 的次方的刻度，最多 ``count`` 段。"""
        step = Fraction(str(round_up(self.span / count)))
        first = math.ceil(Fraction(self.minimum) / step)
        last = math.floor(Fraction(self.maximum) / step)
        inside = [float(step * k) for k in range(first, last + 1)]
        # 0.3 之類的端點在二進位略小於 3/10，不可因此少一個刻度。
        ends = (float(step * (first - 1)), float(step * (last + 1)))
        return [
            *([ends[0]] if ends[0] == self.minimum else []),
            *inside,
            *([ends[1]] if ends[1] == self.maximum else []),
        ]

    def zone(self, value: float) -> Zone | None:
        """數值所在的區段。兩段相接處屬於較高的一段；接到範圍端點的區段包含範圍以外。"""
        for zone in reversed(self.zones):
            above = value >= zone.low or zone.low == self.minimum
            below = value < zone.high or zone.high == self.maximum
            if above and below:
                return zone
            # 區段上端的端點本身也屬於該段；相接時較高的一段已先檢查。
            if value == zone.high:
                return zone
        return None

    def format(self, value: float) -> str:
        if self._decimals > 6 or self._largest >= 1e7 or abs(value) > 1000 * self._largest:
            return f"{value:.{self._digits}g}"
        return fixed(value, self._decimals)

    def widest(self) -> str:
        """用來決定字級的文字，字級才不會隨數值改變。"""
        return re.sub(r"\d", "8", max(map(self.format, (self.minimum, self.maximum)), key=len))


# --- 繪圖工具 ---


def _font(base: QFont, pixels: float) -> QFont:
    font = QFont(base)
    font.setPixelSize(max(int(pixels), 1))
    return font


def _fit_font(base: QFont, texts: Sequence[str], width: float, height: float) -> QFont:
    """能讓所有文字都放進指定大小的最大字型。數字不可截斷，因此一直縮小到放得下。"""
    large = QFontMetricsF(_font(base, 100))
    widest = max(large.horizontalAdvance(text) for text in texts)
    pixels = int(100 * min(width / max(widest, 1.0), height / large.height()))
    while pixels > 1:
        metrics = QFontMetricsF(_font(base, pixels))
        if max(metrics.horizontalAdvance(text) for text in texts) <= width:
            break
        pixels -= 1
    return _font(base, pixels)


class _Canvas(QWidget):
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


class _RangeCanvas(_Canvas):
    """儀表與液位的共同部分。``shown`` 是（比例或 None、數值文字、區段顏色）。"""

    def __init__(self, dial: Dial, unit: str, hint: QSize, minimum: QSize) -> None:
        super().__init__(hint, minimum)
        self.dial, self.unit = dial, unit
        self.shown: tuple[float | None, str, str] = (None, "—", "")
        self.label_boxes: list[QRectF] = []

    def show_state(self, state: tuple[float | None, str, str]) -> None:
        if state != self.shown:
            self.shown = state
            self.update()

    def value_color(self, palette: QPalette) -> QColor:
        zone = self.shown[2]
        return _color(zone, palette) if zone else palette.color(_Role.Highlight)

    def _place_labels(
        self, painter: QPainter, pixels: float, counts: Sequence[int], place: Any, *avoid: QRectF
    ) -> list[float]:
        """選出文字互不重疊的最密刻度並寫上數字；都放不下時只傳回刻度，不寫數字。

        ``place`` 由刻度的比例與文字大小算出文字的方框。
        """
        painter.setFont(_font(self.font(), max(pixels, _MIN_FONT)))
        metrics = QFontMetricsF(painter.font())
        self.label_boxes = []
        area = QRectF(self.rect())
        for count in counts:
            ticks = self.dial.ticks(count)
            texts = [format_number(value) for value in ticks]
            boxes = [
                place(self.dial.fraction(v), metrics.horizontalAdvance(text), metrics.height())
                for v, text in zip(ticks, texts, strict=True)
            ]
            others = [*avoid, *boxes]
            clash = any(
                a.adjusted(-3, 0, 3, 0).intersects(b)
                for i, a in enumerate(boxes)
                for b in others[len(avoid) + i + 1 :]
            ) or any(a.intersects(b) for a in boxes for b in avoid)
            if boxes and not clash and all(area.contains(box) for box in boxes):
                self.label_boxes = boxes
                for box, text in zip(boxes, texts, strict=True):
                    painter.drawText(box, Qt.TextFlag.TextDontClip | _CENTER, text)
                return ticks
        return self.dial.ticks(counts[-1])


class _GaugeCanvas(_RangeCanvas):
    """270 度的弧，缺口在下方，寫目前值與單位。"""

    def __init__(self, dial: Dial, unit: str) -> None:
        super().__init__(dial, unit, QSize(160, 160), QSize(96, 96))
        zero = 0.0 if dial.contains(0.0) else dial.minimum
        self._origin = dial.fraction(zero)  # 範圍含正負時，弧線由 0 開始

    def geometry_of(self) -> tuple[QPointF, float]:
        """圓心與外圈半徑。下方只需要容納兩行文字，因此圓心偏下。"""
        radius = min(self.width() / 2, self.height() / 2.06) - 1
        top = (self.height() - 2.06 * radius) / 2
        return QPointF(self.width() / 2, top + radius), radius

    @staticmethod
    def direction(fraction: float) -> QPointF:
        angle = math.radians(225.0 - 270.0 * fraction)
        return QPointF(math.cos(angle), -math.sin(angle))

    def _arc(
        self, painter: QPainter, radius: float, width: float, color: QColor, *ends: float
    ) -> None:
        center, _ = self.geometry_of()
        pen = QPen(color, width)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(pen)
        box = QRectF(center.x() - radius, center.y() - radius, 2 * radius, 2 * radius)
        start, stop = ends
        painter.drawArc(box, round((225 - 270 * start) * 16), round(-270 * (stop - start) * 16))

    def draw_face(self, painter: QPainter, palette: QPalette) -> None:
        center, r = self.geometry_of()
        self._arc(painter, 0.87 * r, 0.1 * r, palette.color(_Role.Mid), 0.0, 1.0)
        for zone in self.dial.zones:
            ends = (self.dial.fraction(zone.low), self.dial.fraction(zone.high))
            self._arc(painter, 0.96 * r, 0.06 * r, _color(zone.color, palette), *ends)

        painter.setPen(palette.color(_Role.WindowText))

        def place(fraction: float, width: float, height: float) -> QRectF:
            # 文字方框剛好碰到半徑 0.75r 的圓，寬窄不同的數字才不會壓到刻度。
            way = self.direction(fraction)
            reach = 0.73 * r - math.hypot(width * way.x(), height * way.y()) / 2
            at = center + way * reach
            return QRectF(at.x() - width / 2, at.y() - height / 2, width, height)

        value_box = QRectF(center.x() - 0.55 * r, center.y() + 0.62 * r, 1.1 * r, 0.4 * r)
        hub = QRectF(center.x() - 0.12 * r, center.y() - 0.12 * r, 0.24 * r, 0.24 * r)
        ticks = self._place_labels(
            painter, min(0.13 * r, 15.0), (10, 8, 6, 5, 4, 3, 2, 1), place, value_box, hub
        )
        painter.setPen(QPen(palette.color(_Role.WindowText), max(0.012 * r, 1.0)))
        lines = []
        for value in ticks:
            way = self.direction(self.dial.fraction(value))
            lines.append(QLineF(center + way * (0.76 * r), center + way * (0.82 * r)))
        painter.drawLines(lines)
        if self.unit:
            box = QRectF(center.x() - 0.6 * r, center.y() + 0.86 * r, 1.2 * r, 0.19 * r)
            painter.setFont(_fit_font(self.font(), ["單位"], box.width(), box.height()))
            mode = Qt.TextElideMode.ElideRight
            text = QFontMetricsF(painter.font()).elidedText(self.unit, mode, box.width())
            painter.drawText(box, _CENTER, text)

    def draw_value(self, painter: QPainter, palette: QPalette) -> None:
        center, r = self.geometry_of()
        fraction, text, _ = self.shown
        ink = palette.color(_Role.WindowText)
        if fraction is not None:
            color = self.value_color(palette)
            self._arc(painter, 0.87 * r, 0.1 * r, color, self._origin, fraction)
            way = self.direction(fraction)
            side = QPointF(-way.y(), way.x()) * (0.035 * r)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(ink)
            # 指針停在刻度數字之內，不蓋住數字。
            painter.drawPolygon(
                QPolygonF([center + side, center + way * (0.42 * r), center - side])
            )
            painter.drawEllipse(center, 0.07 * r, 0.07 * r)
        box = QRectF(center.x() - 0.55 * r, center.y() + 0.62 * r, 1.1 * r, 0.24 * r)
        painter.setFont(
            _fit_font(self.font(), [text, self.dial.widest()], box.width(), box.height())
        )
        painter.setPen(ink)
        painter.drawText(box, _CENTER | Qt.TextFlag.TextDontClip, text)


class _TankCanvas(_RangeCanvas):
    """垂直的容器，右側是區段與刻度，下方寫目前值。"""

    def __init__(self, dial: Dial, unit: str) -> None:
        super().__init__(dial, unit, QSize(120, 180), QSize(80, 96))

    def body(self) -> QRectF:
        """容器內部；液面高度與它的高度成比例。"""
        line = self._line()
        height = self.height() - line - _MIN_FONT * 2
        width = min(0.45 * self.width(), 0.8 * height)
        # 右側留給刻度文字；整體置中。
        total = width + min(0.5 * self.width(), 64.0)
        return QRectF((self.width() - total) / 2 + 2, _MIN_FONT, width, height)

    def _line(self) -> float:
        return min(max(0.14 * self.height(), 16.0), 32.0)

    def draw_face(self, painter: QPainter, palette: QPalette) -> None:
        body = self.body()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(palette.color(_Role.Base))
        painter.drawRect(body)
        strip = max(0.08 * body.width(), 4.0)
        left = body.right() + 4
        for zone in self.dial.zones:
            top = body.bottom() - self.dial.fraction(zone.high) * body.height()
            bottom = body.bottom() - self.dial.fraction(zone.low) * body.height()
            painter.setBrush(_color(zone.color, palette))
            painter.drawRect(QRectF(left, top, strip, bottom - top))
        if self.dial.zones:
            left += strip + 2

        painter.setPen(palette.color(_Role.WindowText))

        def place(fraction: float, width: float, height: float) -> QRectF:
            y = body.bottom() - fraction * body.height()
            return QRectF(left + 9, y - height / 2, width, height)

        pixels = min(0.075 * self.height(), 13.0)
        ticks = self._place_labels(painter, pixels, (10, 8, 6, 5, 4, 3, 2, 1), place)
        lines = []
        for value in ticks:
            y = body.bottom() - self.dial.fraction(value) * body.height()
            lines.append(QLineF(left, y, left + 6, y))
        painter.drawLines(lines)

    def draw_value(self, painter: QPainter, palette: QPalette) -> None:
        body, line = self.body(), self._line()
        fraction, text, _ = self.shown
        if fraction:
            height = fraction * body.height()
            color = self.value_color(palette)
            painter.fillRect(
                QRectF(body.left(), body.bottom() - height, body.width(), height), color
            )
        painter.setPen(QPen(palette.color(_Role.WindowText), 2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        outline = QPainterPath(body.topLeft())  # 上方開口
        for corner in (body.bottomLeft(), body.bottomRight(), body.topRight()):
            outline.lineTo(corner)
        painter.drawPath(outline)
        box = QRectF(2, self.height() - line, self.width() - 4, line)
        _draw_reading(painter, self.font(), box, text, self.unit, self.dial.widest())


def _draw_reading(
    painter: QPainter, base: QFont, box: QRectF, text: str, unit: str, widest: str
) -> None:
    """數值與較小的單位寫在同一行並置中。單位太長時以刪節號表示，數值不截斷。"""
    small = _font(base, min(max(0.55 * box.height(), _MIN_FONT), 20.0))
    metrics = QFontMetricsF(small)
    mode = Qt.TextElideMode.ElideRight
    if unit:
        # 數值至少要有 10 點高；位數很多時由單位讓出空間。
        needed = QFontMetricsF(_font(base, 10)).horizontalAdvance(text)
        share = min(max(1 - needed / box.width(), 0.2), 0.45)
        unit = metrics.elidedText(unit, mode, share * box.width())
    beside = metrics.horizontalAdvance(unit) + 0.12 * box.height() + 2 if unit else 0.0
    large = _fit_font(base, [text, widest], box.width() - beside, box.height())
    width = QFontMetricsF(large).horizontalAdvance(text)
    left = box.left() + (box.width() - width - beside) / 2
    painter.setFont(large)
    # 數值與單位對齊同一條基線。
    ascent, height = QFontMetricsF(large).ascent(), QFontMetricsF(large).height()
    baseline = box.top() + (box.height() - height) / 2 + ascent
    painter.drawText(QPointF(left, baseline), text)
    if unit:
        painter.setFont(small)
        painter.drawText(
            QPointF(left + width + beside - metrics.horizontalAdvance(unit), baseline), unit
        )


class _NumberCanvas(_Canvas):
    def __init__(self, unit: str, widest: str) -> None:
        super().__init__(QSize(160, 48), QSize(96, 28))
        self.unit, self._widest = unit, widest
        self.text, self.numeric = "—", True

    def show_text(self, text: str, numeric: bool) -> None:
        if text != self.text:
            self.text, self.numeric = text, numeric
            self.update()

    def draw_face(self, painter: QPainter, palette: QPalette) -> None:
        painter.setPen(QPen(palette.color(_Role.Mid), 1))
        painter.setBrush(palette.color(_Role.Base))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 4, 4)

    def draw_value(self, painter: QPainter, palette: QPalette) -> None:
        painter.setPen(palette.color(_Role.Text))
        area = QRectF(self.rect()).adjusted(8, 3, -8, -3)
        height = min(area.height(), 96.0)
        box = QRectF(area.left(), area.center().y() - height / 2, area.width(), height)
        if self.numeric:
            _draw_reading(painter, self.font(), box, self.text, self.unit, self._widest)
            return
        # 文字（例如列舉的名稱）可以截斷，因此字級不必一直縮小。
        font = _font(self.font(), min(max(0.5 * height, 10.0), 32.0))
        painter.setFont(font)
        mode = Qt.TextElideMode.ElideRight
        painter.drawText(box, _CENTER, QFontMetricsF(font).elidedText(self.text, mode, box.width()))


class _Lamp(_Canvas):
    """亮時是有光澤的實心圓，不亮時是空心圓，沒有資料時是虛線圓；不只以顏色區分。"""

    def __init__(self, color: str) -> None:
        super().__init__(QSize(48, 48), QSize(24, 24))
        self._color_name = color
        self.state: bool | None = None

    def show_state(self, state: bool | None) -> None:
        if state is not self.state:
            self.state = state
            self.update()

    def draw_value(self, painter: QPainter, palette: QPalette) -> None:
        center = QRectF(self.rect()).center()
        radius = min(self.width(), self.height(), 120) / 2 - 2
        color = _color(self._color_name, palette)
        line = max(0.12 * radius, 2.0)
        if self.state:
            if not self.isEnabled():
                color = palette.color(_Role.Mid)
            painter.setPen(QPen(color.darker(130), line / 2))
            painter.setBrush(color)
            painter.drawEllipse(center, radius - line / 2, radius - line / 2)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 255, 255, 130))
            shine = center - QPointF(0.3 * radius, 0.35 * radius)
            painter.drawEllipse(shine, 0.25 * radius, 0.18 * radius)
            return
        pen = QPen(palette.color(_Role.WindowText if self.state is False else _Role.Mid), line)
        if self.state is None:
            pen.setStyle(Qt.PenStyle.DotLine)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(center, radius - line / 2, radius - line / 2)


# --- 元件 ---


class Display(PanelItem):
    """顯示元件的共同介面。"""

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


class Indicator(Display):
    """值為真（或不等於 0）時亮。"""

    type_id = "indicator"
    label = "指示燈"
    specs = (
        *Display.specs,
        ParamSpec("color", "亮的顏色", "green", ParamKind.CHOICE, choices=_COLOR_NAMES),
        ParamSpec("on_text", "亮的文字", "亮", kind=ParamKind.TEXT),
        ParamSpec("off_text", "不亮的文字", "滅", kind=ParamKind.TEXT),
    )

    def __init__(
        self, properties: Mapping[str, Any] | None = None, parent: QWidget | None = None
    ) -> None:
        super().__init__(properties, parent)
        self.lamp = _Lamp(self.properties["color"])
        self._layout.addWidget(self.lamp, _FILL)
        self.message = Text()
        self._layout.addWidget(self.message)
        self._layout.addStretch(1)
        self._name(self.lamp)
        self._show()

    def _show(self) -> None:
        value = self._value
        if value is None:
            state, text = None, _NO_DATA
        elif math.isnan(value):
            state, text = None, _NOT_A_NUMBER
        else:
            state = bool(value)
            text = self.properties["on_text" if state else "off_text"]
        self.lamp.show_state(state)
        if visible(text) != self.message.full:
            self.message.show_text(text)


class _RangeDisplay(Display):
    """有範圍的顯示元件，可標示區段（例如警戒區）。"""

    specs = (
        *Display.specs,
        ParamSpec("unit", "單位文字", "", kind=ParamKind.TEXT, description=UNIT_TEXT),
        ParamSpec("minimum", "最小值", 0.0),
        ParamSpec("maximum", "最大值", 10.0),
        ParamSpec(
            "zones",
            "區段",
            "",
            kind=ParamKind.TEXT,
            description="每行一段，寫成「8 至 10 = 紅 過高」；顏色可用綠、黃、紅、藍，說明可省略",
            multiline=True,
        ),
    )
    canvas_type: type[_RangeCanvas]

    def __init__(
        self, properties: Mapping[str, Any] | None = None, parent: QWidget | None = None
    ) -> None:
        super().__init__(properties, parent)
        p = self.properties
        self.dial = Dial(p["minimum"], p["maximum"], p["zones"])
        self.canvas = self.canvas_type(self.dial, visible(p["unit"]))
        # 太小而寫不下刻度數字時，仍可由提示得知範圍。
        self._limits = f"{format_number(p['minimum'])} 至 {format_number(p['maximum'])}"
        self.canvas.setToolTip(f"範圍 {self._limits}")
        self._layout.addWidget(self.canvas, _FILL)
        self.message = Text()  # 沒有說明時也保留位置，畫面才不會跳動
        self._message: tuple[str, bool] = ("", False)
        self._layout.addWidget(self.message)
        self._layout.addStretch(1)
        self._name(self.canvas)
        self._show()

    def _show(self) -> None:
        value = self._value
        if value is None or math.isnan(value):
            reading = "—" if value is None else "nan"
            self.canvas.show_state((None, reading, ""))
            self._tell(_NO_DATA if value is None else _NOT_A_NUMBER, value is not None)
            return
        zone = self.dial.zone(value)
        inside = self.dial.contains(value)
        # 比例取到萬分之一，看不出來的變化不重畫。
        fraction = round(self.dial.fraction(value), 4)
        color = zone.color if zone else ""
        self.canvas.show_state((fraction, self.dial.format(value), color))
        parts = [zone.text] if zone and zone.text else []
        if not inside:
            parts.append(f"超出 {self._limits}")
        self._tell("，".join(parts), not inside or color == "red")

    def _tell(self, text: str, problem: bool) -> None:
        if (text, problem) != self._message:
            self._message = (text, problem)
            self.message.show_message(text, problem=problem)


class Gauge(_RangeDisplay):
    type_id = "gauge"
    label = "儀表"
    canvas_type = _GaugeCanvas


class Level(_RangeDisplay):
    type_id = "level"
    label = "液位"
    canvas_type = _TankCanvas


class NumberDisplay(Display):
    """數值顯示。也可以顯示文字，例如列舉的名稱。"""

    type_id = "number_display"
    label = "數值顯示"
    accepts_text = True
    specs = (
        *Display.specs,
        ParamSpec("unit", "單位文字", "", kind=ParamKind.TEXT, description=UNIT_TEXT),
        ParamSpec(
            "format",
            "格式",
            "significant",
            ParamKind.CHOICE,
            choices={"significant": "有效位數", "fixed": "固定小數", "scientific": "科學記號"},
        ),
        ParamSpec(
            "digits",
            "位數",
            5,
            ParamKind.INTEGER,
            minimum=0,
            maximum=15,
            description="有效位數，或小數點後的位數",
        ),
    )

    def __init__(
        self, properties: Mapping[str, Any] | None = None, parent: QWidget | None = None
    ) -> None:
        super().__init__(properties, parent)
        style, digits = self.properties["format"], self.properties["digits"]
        if style == "significant" and digits == 0:
            raise ParameterError("有效位數至少為 1", fix="提高位數，或改用固定小數")
        # 一般大小的數值使用相同字級，不隨位數改變。
        sample = {"significant": -80.0 / 9, "fixed": -8888.0, "scientific": -8.0}[style]
        self.canvas = _NumberCanvas(visible(self.properties["unit"]), self.format(sample))
        self._layout.addWidget(self.canvas, _FILL)
        self._layout.addStretch(1)
        self._name(self.canvas)

    def _single(self, value: Any) -> Any:
        return value if isinstance(value, str) else super()._single(value)

    def format(self, value: float) -> str:
        digits = self.properties["digits"]
        match self.properties["format"]:
            case "fixed":
                return fixed(value, digits)
            case "scientific":
                return f"{value:.{digits}e}"
        return f"{value:.{digits}g}"

    def _show(self) -> None:
        value = self._value
        if value is None:
            text = "—"
        elif isinstance(value, str):
            text = visible(value).replace("\n", " ")
        elif isinstance(value, bool):
            text = "真" if value else "假"
        else:
            text = self.format(value)
        self.canvas.show_text(text, not isinstance(value, (str, bool)))


DISPLAYS: Mapping[str, type[Display]] = MappingProxyType(
    {d.type_id: d for d in (Indicator, Gauge, Level, NumberDisplay)}
)
