"""機構動畫：以基本圖形組成畫面，位置與大小隨訊號改變。

圖形的寫法與座標的計算在 ``apps/drawing.py``。元件不認識模型，由擁有者以 ``set_value`` 提供各
變數的值；``None`` 表示還沒有資料，這時只畫和訊號無關的圖形。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QBrush, QColor, QFontMetricsF, QPainter, QPalette, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from labcontrol.apps.binding import SignalsBinding
from labcontrol.apps.drawing import (
    INK,
    KINDS,
    Arrow,
    Circle,
    Figure,
    Label,
    Lines,
    Point,
    Shape,
    bounds,
    parse_drawing,
    rounded,
)
from labcontrol.core.errors import visible
from labcontrol.core.spec import ParameterError, ParamKind, ParamSpec
from labcontrol.gui.display_base import NO_DATA, Canvas, Display, sized_font, themed_color
from labcontrol.gui.panel_item import Text

_Role = QPalette.ColorRole
_RESOLUTION = 1e-6  # 範圍至少要是最大座標的這個比例，才分得出位置
_LARGEST = 10  # 圓的半徑最大是畫面大小的幾倍；Qt 以曲線近似，更大時誤差明顯
_FARTHEST = 1e6  # 座標離畫面最遠是畫面大小的幾倍；更遠時 Qt 可能畫錯
_EXAMPLE = """\
# 滑車：訊號 x 是位置
線 -2, 0, 2, 0
矩形 x, 0.25, 0.8, 0.3, 顏色=藍
圓 x - 0.25, 0.1, 0.1
圓 x + 0.25, 0.1, 0.1"""


class _Scene(Canvas):
    """依固定的座標範圍畫圖；兩個方向的比例相同，因此圓不會變形。"""

    def __init__(self, area: QRectF, still: Sequence[Figure]) -> None:
        super().__init__(QSize(320, 240), QSize(120, 90))
        self._area, self._still = area, still  # ``still`` 畫在底圖上
        self.figures: tuple[Figure, ...] = ()

    def show_figures(self, figures: tuple[Figure, ...]) -> None:
        if figures != self.figures:
            self.figures = figures
            self.update()

    @property
    def scale(self) -> float:
        """座標中的 1 是畫面上的幾點。"""
        return min(
            (self.width() - 2) / self._area.width(), (self.height() - 2) / self._area.height()
        )

    def at(self, point: Point) -> QPointF:
        """座標換算成畫面上的位置。"""
        scale, center = self.scale, self._area.center()
        x = self.width() / 2 + (point[0] - center.x()) * scale
        y = self.height() / 2 - (point[1] - center.y()) * scale
        return QPointF(x, y)

    def frame(self) -> QRectF:
        width, height = self._area.width() * self.scale, self._area.height() * self.scale
        return QRectF((self.width() - width) / 2, (self.height() - height) / 2, width, height)

    def draw_face(self, painter: QPainter, palette: QPalette) -> None:
        painter.setPen(QPen(palette.color(_Role.Mid), 1))
        painter.setBrush(palette.color(_Role.Base))
        painter.drawRect(self.frame())
        self._draw(painter, palette, self._still)

    def draw_value(self, painter: QPainter, palette: QPalette) -> None:
        self._draw(painter, palette, self.figures)

    def _draw(self, painter: QPainter, palette: QPalette, figures: Sequence[Figure]) -> None:
        painter.setClipRect(self.frame())
        painter.setOpacity(1.0 if self.isEnabled() else 0.5)
        for figure in figures:
            color = self._color(figure.color, palette)
            match figure:
                case Lines():
                    self._pen(painter, color, figure.width, figure.filled)
                    points = QPolygonF([self.at(p) for p in figure.points])
                    draw = painter.drawPolygon if figure.closed else painter.drawPolyline
                    draw(points)
                case Circle():
                    self._pen(painter, color, figure.width, figure.filled)
                    radius = figure.radius * self.scale
                    painter.drawEllipse(self.at(figure.center), radius, radius)
                case Arrow():
                    self._arrow(painter, figure, color)
                case Label():
                    self._label(painter, figure, color)

    @staticmethod
    def _color(name: str, palette: QPalette) -> QColor:
        if name == INK:  # 停用時已經變淡，不再使用停用的顏色
            return palette.color(QPalette.ColorGroup.Active, _Role.Text)
        return themed_color(name, palette)

    @staticmethod
    def _pen(painter: QPainter, color: QColor, width: float, filled: bool) -> None:
        """塗滿的圖形不畫外框，大小才會和座標相同。"""
        pen = QPen(color, width)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(Qt.PenStyle.NoPen if filled else pen)
        painter.setBrush(QBrush(color) if filled else Qt.BrushStyle.NoBrush)

    def _arrow(self, painter: QPainter, figure: Arrow, color: QColor) -> None:
        start, end = self.at(figure.start), self.at(figure.end)
        way = end - start
        length = math.hypot(way.x(), way.y())
        if length < 0.5:
            return  # 長度是 0 時沒有方向
        way /= length
        head = min(4 * figure.width + 4, length)
        side = QPointF(-way.y(), way.x()) * (0.45 * head)
        neck = end - way * head
        self._pen(painter, color, figure.width, False)
        if length > head:
            painter.drawPolyline(QPolygonF([start, neck]))
        self._pen(painter, color, figure.width, True)
        painter.drawPolygon(QPolygonF([end, neck + side, neck - side]))

    def _label(self, painter: QPainter, figure: Label, color: QColor) -> None:
        pixels = figure.size * self.scale
        if pixels < 1:
            return
        painter.setFont(sized_font(self.font(), min(pixels, 1000)))
        text = visible(figure.text)
        metrics = QFontMetricsF(painter.font())
        size = QSize(math.ceil(metrics.horizontalAdvance(text)) + 2, math.ceil(metrics.height()))
        box = QRectF(QPointF(), size.toSizeF())
        box.moveCenter(self.at(figure.center))
        painter.setPen(color)
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextDontClip, text)


class Animation(Display):
    """由使用者描述的圖形組成；``names`` 是圖形用到的變數。"""

    type_id = "animation"
    label = "機構動畫"
    first_size = (320, 260)
    binding_type = SignalsBinding
    specs = (
        *Display.specs,
        ParamSpec(
            "drawing",
            "圖形",
            _EXAMPLE,
            kind=ParamKind.TEXT,
            description="每行一個圖形，數值可以是訊號的算式：\n"
            + "\n".join(f"{name} {kind.usage}" for name, kind in KINDS.items()),
            multiline=True,
        ),
        ParamSpec("left", "左邊界", -2.0),
        ParamSpec("right", "右邊界", 2.0),
        ParamSpec("bottom", "下邊界", -0.5),
        ParamSpec("top", "上邊界", 1.5),
    )

    def __init__(
        self, properties: Mapping[str, Any] | None = None, parent: QWidget | None = None
    ) -> None:
        super().__init__(properties, parent)
        left, right, bottom, top = (self.properties[x] for x in ("left", "right", "bottom", "top"))
        _check_span("左邊界", left, "右邊界", right)
        _check_span("下邊界", bottom, "上邊界", top)
        self._limits = left, bottom, right, top
        self._digits = 5 - math.floor(math.log10(max(right - left, top - bottom)))
        self._shapes = parse_drawing(self.properties["drawing"])
        self.names = frozenset().union(*(shape.names for shape in self._shapes))
        # 最前面和訊號無關的圖形畫在底圖上，每次更新才不必重畫；之後的要維持前後順序。
        count = next((i for i, x in enumerate(self._shapes) if x.names), len(self._shapes))
        for shape in self._shapes:
            if not shape.names and isinstance(reason := self._figure(shape), str):
                raise ParameterError(reason, fix="檢查算式是否除以 0，以及大小是否為負數")
        still = [self._figure(shape) for shape in self._shapes[:count]]
        self._moving = self._shapes[count:]
        self.canvas = _Scene(QRectF(left, bottom, right - left, top - bottom), still)
        self._layout.addWidget(self.canvas, 1000)
        self.message = Text()  # 沒有說明時也保留位置，畫面才不會跳動
        self._message = ("", False)
        self._layout.addWidget(self.message)
        self._layout.addStretch(1)
        self._name(self.canvas)
        self._show()

    def set_value(self, value: Mapping[str, float] | None) -> None:
        """各變數目前的值，須來自同一時刻。"""
        self._value = None if value is None else dict(value)
        self._show()

    def _figure(self, shape: Shape) -> Figure | str:
        """目前的圖形；無法畫出時傳回原因。"""
        figure = shape.figure(self._value or {})
        if isinstance(figure, str):
            return figure
        left, bottom, right, top = self._limits
        x1, y1, x2, y2 = bounds(figure)
        size = max(right - left, top - bottom)
        if isinstance(figure, Circle) and figure.radius > _LARGEST * size:
            return f"第 {shape.line} 行的圓太大，無法畫出"
        if max(left - x1, x2 - right, bottom - y1, y2 - top) > _FARTHEST * size:
            return f"第 {shape.line} 行的{shape.kind}離畫面太遠，無法畫出"
        return figure

    def _show(self) -> None:
        figures, problems, outside = [], [], False
        left, bottom, right, top = self._limits
        for shape in self._moving:
            if shape.names and self._value is None:
                continue
            figure = self._figure(shape)
            if isinstance(figure, str):
                problems.append(figure)
                continue
            x1, y1, x2, y2 = bounds(figure)
            outside |= x2 < left or x1 > right or y2 < bottom or y1 > top
            figures.append(rounded(figure, self._digits))
        self.canvas.show_figures(tuple(figures))
        if self.names and self._value is None:
            self._tell(NO_DATA, False)
        elif problems:
            more = f"（共 {len(problems)} 個圖形）" if len(problems) > 1 else ""
            self._tell(problems[0] + more, True)
        else:
            self._tell("有圖形在畫面以外" if outside else "", outside)

    def _tell(self, text: str, problem: bool) -> None:
        if (text, problem) != self._message:
            self._message = (text, problem)
            self.message.show_message(text, problem=problem)


def _check_span(low_name: str, low: float, high_name: str, high: float) -> None:
    span = high - low
    if span <= 0:
        raise ParameterError(f"{low_name}必須小於{high_name}", fix=f"調整{low_name}或{high_name}")
    if not math.isfinite(span) or span < _RESOLUTION * max(abs(low), abs(high)):
        raise ParameterError(
            f"{low_name}至{high_name}的範圍太大或太小，無法計算位置", fix="調整範圍"
        )
