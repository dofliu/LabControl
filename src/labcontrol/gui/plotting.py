"""波形圖與工作區的圖共用的外觀：顏色、線型、座標軸，以及大量資料的取點。"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import QWidget

# 固定順序；相鄰的顏色在色覺異常時仍可分辨。分別用於淺色與深色背景。
LIGHT = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
DARK = ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263")
# 顏色用完後改變線型，不重複相同的外觀。
STYLES = (
    Qt.PenStyle.SolidLine,
    Qt.PenStyle.DashLine,
    Qt.PenStyle.DotLine,
    Qt.PenStyle.DashDotLine,
)


def plot_colors(widget: QWidget) -> tuple[tuple[str, ...], str, str]:
    """曲線的顏色、文字與格線的顏色，以及背景；依介面是淺色或深色決定。"""
    if widget.palette().base().color().lightness() < 128:
        return DARK, "#c9c9c9", "#191919"
    return LIGHT, "#444444", "#ffffff"


class PlainAxis(pg.AxisItem):
    """橫軸。使用對數時，以一般的數字標示，並只標出不會互相重疊的刻度。"""

    _LABEL = 70  # 每個標示至少占用的寬度（像素）

    def tickValues(self, low: float, high: float, size: float) -> list[tuple[float, list[float]]]:
        """每一組是（間隔, 位置）；對數時，間隔 0 表示只畫格線，不標示。"""
        if not self.logMode:
            return super().tickValues(low, high, size)
        room = max(2, int(size / self._LABEL))
        decades = range(math.floor(low), math.ceil(high) + 1)
        every = [math.log10(m) + k for k in decades for m in range(1, 10)]
        for chosen in ((1, 2, 5), (1, 3), (1,)):
            major = [math.log10(m) + k for k in decades for m in chosen]
            shown = [v for v in major if low <= v <= high]
            if len(shown) <= room and (high - low) / room <= _closest(major):
                break
        else:  # 範圍很大，連每個 10 倍都標示不下
            step = math.ceil((high - low) / room)
            shown = [float(k) for k in decades if k % step == 0 and low <= k <= high]
        if len(shown) < 3:  # 範圍很小，改用等間隔的數值
            start, end = 10**low, 10**high
            step = _round_step((end - start) / min(room, 6))
            while math.ceil(start / step) > math.floor(end / step):
                step /= 2  # 圖很窄時可能剛好沒有刻度
            count = range(math.ceil(start / step), math.floor(end / step) + 1)
            return [(step, [math.log10(k * step) for k in count if k > 0])]
        return [(1, shown), (0, [v for v in every if low <= v <= high and v not in shown])]

    def tickStrings(self, values: list[float], scale: float, spacing: float) -> list[str]:
        if not self.logMode:
            return super().tickStrings(values, scale, spacing)
        return [f"{10**v:.6g}" if spacing else "" for v in values]


def _closest(places: list[float]) -> float:
    return min(b - a for a, b in zip(places, places[1:], strict=False))


def _round_step(step: float) -> float:
    """不小於 ``step`` 的 1、2 或 5 乘以 10 的次方。"""
    unit = 10.0 ** math.floor(math.log10(step))
    return next((m * unit for m in (1, 2, 5) if m * unit >= step), 10 * unit)


def plain_plot(background: str, ink: str) -> pg.PlotWidget:
    """空白的圖。"""
    plot = pg.PlotWidget(background=background, axisItems={"bottom": PlainAxis("bottom")})
    item = plot.getPlotItem()
    item.setMenuEnabled(False)  # 內建選單只有英文，部分功能和介面的操作衝突
    item.hideButtons()
    item.showGrid(x=True, y=True, alpha=0.2)
    for side in ("left", "bottom"):
        axis = item.getAxis(side)
        # 自動加前綴會把 m^2 變成 km^2，意思不同，因此直接顯示數值。
        axis.enableAutoSIPrefix(False)
        axis.setPen(ink)
        axis.setTextPen(ink)
    return plot


def outline(
    time: np.ndarray,
    values: np.ndarray,
    gaps: np.ndarray,
    low: float,
    high: float,
    buckets: int,
    hold: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """``low`` 到 ``high`` 之間要畫的點，NaN 表示斷開。

    點數比 ``buckets`` 多很多時，每一段時間只保留頭、尾、最小與最大值，因此短暫的尖峰不會消失。
    範圍外各多取一點，線才會延伸到邊緣。``gaps`` 是和前一筆不相連的位置；``hold`` 畫成階梯。
    """
    first = max(int(np.searchsorted(time, low)) - 1, 0)
    last = int(np.searchsorted(time, high, side="right")) + 1
    x, y = time[first:last], values[first:last]
    y = np.where(np.isfinite(y), y, np.nan)  # 無限大無法畫出
    breaks = gaps[(gaps > first) & (gaps < first + len(x))] - first
    if len(x) > 4 * buckets:
        # 依時間而不是筆數分段：變步長的資料疏密不一。
        edges = np.searchsorted(x, np.linspace(low, high, buckets + 1))
        starts = np.unique(np.concatenate([[0], edges[edges < len(x)], breaks]))
        ends = np.append(starts[1:], len(x)) - 1
        smallest, largest = np.fmin.reduceat(y, starts), np.fmax.reduceat(y, starts)
        y = np.stack([y[starts], smallest, largest, y[ends]], axis=1).ravel()
        x = np.stack([x[starts], x[starts], x[ends], x[ends]], axis=1).ravel()
        breaks = 4 * np.searchsorted(starts, breaks)
    if len(breaks):
        x, y = np.insert(x, breaks, x[breaks - 1]), np.insert(y, breaks, np.nan)
    if hold and len(x):
        x, y = np.repeat(x, 2)[1:], np.repeat(y, 2)[:-1]
    return x, y


def swatch(color: str, style: Qt.PenStyle) -> QIcon:
    """圖例的線段，和曲線的顏色與線型相同。"""
    pixmap = QPixmap(28, 12)
    pixmap.fill(QColor(0, 0, 0, 0))
    painter = pg.QtGui.QPainter(pixmap)
    painter.setPen(pg.mkPen(color, width=3, style=style))
    painter.drawLine(1, 6, 27, 6)
    painter.end()
    return QIcon(pixmap)
