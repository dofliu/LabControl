"""把工作區的變數畫成圖。"""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from labcontrol.analysis.curves import Curve, Figure, figure, usable_as_axis
from labcontrol.analysis.workspace import Variable
from labcontrol.core.errors import LabControlError, visible
from labcontrol.gui.labels import Hint
from labcontrol.gui.plotting import STYLES, outline, plain_plot, plot_colors, swatch

_NO_GAPS = np.empty(0, int)
_TITLES = ("曲線", "最小", "最大", "平均", "單位")


_MAX_PAIRS = 20_000  # 以另一個變數為橫軸時，一條曲線最多畫出的點數
_GROUP = 4  # 每一段保留的點數


def thinned(x: np.ndarray, y: np.ndarray, limit: int = _MAX_PAIRS) -> tuple[np.ndarray, np.ndarray]:
    """橫軸不依序時減少點數：依先後分段，每段保留兩軸最小與最大的點，順序不變。

    一百萬點直接畫會讓介面停住數秒。沒有兩軸數值的點先換成 NaN，曲線在該處斷開；
    分段的資料中這些點不保留。
    """
    missing = ~(np.isfinite(x) & np.isfinite(y))
    if len(x) <= limit:
        return np.where(missing, np.nan, x), np.where(missing, np.nan, y)
    kept = np.flatnonzero(~missing)
    if len(kept) > limit:
        size = -(-len(kept) * _GROUP // limit)  # 每段的筆數，無條件進位
        whole = len(kept) // size * size
        blocks = kept[:whole].reshape(-1, size)
        rows = np.arange(len(blocks))
        found = [
            blocks[rows, pick(values[blocks], axis=1)]
            for values in (x, y)
            for pick in (np.argmin, np.argmax)
        ]
        kept = np.unique(np.concatenate([*found, kept[whole:]]))
    return x[kept], y[kept]


class Line(Enum):
    """兩筆資料之間的畫法。"""

    STRAIGHT = "直線"
    STEPS = "階梯"
    POINTS = "只畫點"


class VariablePlot(QWidget):
    """顯示選取的變數。橫軸預設是時間或編號，也可以改用另一個變數。"""

    def __init__(self) -> None:
        super().__init__()
        self._chosen: tuple[Variable, ...] = ()
        self._curves: tuple[Curve, ...] = ()
        self._items: list[pg.PlotDataItem] = []
        self._ordered = True
        self._drawing = False  # 由程式改變範圍時不重畫

        self._colors, ink, background = plot_colors(self)
        self.axis_box = QComboBox()
        self.axis_box.setToolTip("以時間、編號或另一個變數為橫軸；筆數與時間相同的變數才能互相對應")
        self.axis_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.axis_box.currentIndexChanged.connect(self._rebuild)
        self.line_box = QComboBox()
        for line in Line:
            self.line_box.addItem(line.value, line)
        self.line_box.setToolTip("布林與列舉一律畫成階梯或點；取樣後保持不變的訊號適合使用階梯")
        self.line_box.currentIndexChanged.connect(self._change_line)
        self.whole_button = QPushButton("顯示全部")
        self.whole_button.setToolTip("回到包含全部資料的範圍；以滑鼠拖曳移動，以滾輪縮放")
        self.whole_button.clicked.connect(self.show_all)
        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        for item in (QLabel("橫軸"), self.axis_box, QLabel("畫法"), self.line_box):
            bar.addWidget(item)
        bar.addWidget(self.whole_button)
        bar.addStretch(1)

        self.plot = plain_plot(background, ink)
        self._view = self.plot.getPlotItem().getViewBox()
        self._view.sigXRangeChanged.connect(self._range_changed)
        self._view.sigResized.connect(self._range_changed)
        self.legend = QTableWidget(0, len(_TITLES))
        self.legend.setHorizontalHeaderLabels(_TITLES)
        self.legend.horizontalHeaderItem(3).setToolTip(
            "各筆數值的平均；間隔不固定時不是對時間的平均"
        )
        self.legend.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.legend.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.legend.verticalHeader().hide()
        self.legend.verticalHeader().setDefaultSectionSize(24)
        self.legend.setMinimumHeight(110)
        header = self.legend.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.legend.itemChanged.connect(self._toggle)
        self.note = Hint()
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.plot)
        splitter.addWidget(self.legend)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 1)
        splitter.setChildrenCollapsible(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(bar)
        layout.addWidget(splitter, 1)
        layout.addWidget(self.note)
        self.show_variables((), ())

    def show_variables(self, every: Sequence[Variable], chosen: Sequence[Variable]) -> None:
        """``every`` 是可以當成橫軸的來源，``chosen`` 是要畫的變數。沿用原本選擇的橫軸。"""
        axis = self.axis_box.currentData()
        self.axis_box.blockSignals(True)
        self.axis_box.clear()
        self.axis_box.addItem("時間或編號", None)
        for variable in every:
            if usable_as_axis(variable):
                self.axis_box.addItem(visible(variable.name), variable)
        names = [v.name for v in every if usable_as_axis(v)]
        kept = axis is not None and axis.name in names
        self.axis_box.setCurrentIndex(names.index(axis.name) + 1 if kept else 0)
        self.axis_box.blockSignals(False)
        self._chosen = tuple(chosen)
        self._rebuild()

    # --- 曲線 ---

    def _rebuild(self) -> None:
        problem = ""
        try:
            found = figure(
                self._chosen, self.axis_box.currentData(), len(self._colors) * len(STYLES)
            )
        except LabControlError as error:
            found, problem = Figure((), "", True, ()), str(error)
        for item in self._items:
            self.plot.removeItem(item)
        self._items = []
        self._curves, self._ordered = found.curves, found.ordered
        self.legend.blockSignals(True)
        self.legend.setRowCount(len(self._curves))
        for row, curve in enumerate(self._curves):
            item = pg.PlotDataItem(connect="finite", antialias=False)
            self.plot.addItem(item)
            self._items.append(item)
            self._describe(row, curve)
        self.legend.blockSignals(False)
        plot = self.plot.getPlotItem()
        plot.setLabel("bottom", _plain(found.label))
        self._label_axis()
        self._style()
        self.show_all()
        notes = list(found.notes)
        if not self._ordered and any(len(curve.x) > _MAX_PAIRS for curve in self._curves):
            notes.append(f"資料很多，每條曲線只畫出約 {_MAX_PAIRS} 個點，包含各段的最小與最大值")
        text = problem or "；".join(notes)
        if not self._chosen:
            text = "在左側選取要畫的變數；按住 Ctrl 或 Shift 可以選取多個"
        self.note.show_text(text, problem=bool(problem))

    def _describe(self, row: int, curve: Curve) -> None:
        texts = ["", "", ""]
        if not curve.discrete and not np.isnan(curve.y).all():
            with np.errstate(invalid="ignore", over="ignore"):  # 無限大的平均可能是 NaN
                numbers = np.nanmin(curve.y), np.nanmax(curve.y), np.nanmean(curve.y)
            texts = [f"{x:.6g}" for x in numbers]
        for column, text in enumerate((visible(curve.name), *texts, visible(curve.unit or ""))):
            self.legend.setItem(row, column, QTableWidgetItem(text))
        item = self.legend.item(row, 0)
        item.setIcon(swatch(*self._look(row)))
        item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Checked)

    def _look(self, row: int) -> tuple[str, Qt.PenStyle]:
        """顏色用完後改變線型。"""
        return self._colors[row % len(self._colors)], STYLES[row // len(self._colors)]

    def _label_axis(self) -> None:
        """顯示中的曲線單位都相同時才標在軸上。"""
        shown = zip(self._curves, self._items, strict=True)
        units = {curve.unit for curve, item in shown if item.isVisible()}
        unit = next(iter(units), None)
        text = "數值" if unit is None else f"數值 ({unit})"
        self.plot.getPlotItem().setLabel(
            "left", "單位不同，見下表" if len(units) > 1 else _plain(text)
        )

    def _style(self) -> None:
        points = self.line_box.currentData() is Line.POINTS
        for row, item in enumerate(self._items):
            color, style = self._look(row)
            item.setPen(None if points else pg.mkPen(color, width=2, style=style))
            item.setSymbol("o" if points else None)
            item.setSymbolSize(5)
            item.setSymbolPen(None)
            item.setSymbolBrush(color)

    def _change_line(self) -> None:
        self._style()
        self.show_all()

    def _toggle(self, item: QTableWidgetItem) -> None:
        if item.column() == 0:
            self._items[item.row()].setVisible(item.checkState() is Qt.CheckState.Checked)
            self._label_axis()
            self._draw()

    # --- 範圍 ---

    def show_all(self) -> None:
        """顯示全部資料。"""
        limits = [_limits(curve.x) for curve in self._curves]
        limits = [x for x in limits if x is not None]
        low = min((x[0] for x in limits), default=0.0)
        high = max((x[1] for x in limits), default=1.0)
        if low == high:  # 只有一筆
            low, high = low - 0.5, high + 0.5
        self._drawing = True
        # 依時間或編號畫線時直到邊緣；其他情形留一點空間，邊緣的點才看得清楚。
        tight = self._ordered and self.line_box.currentData() is not Line.POINTS
        self._view.setXRange(low, high, padding=0.0 if tight else 0.03)
        self._drawing = False
        self._view.enableAutoRange(axis="y")
        self._draw()

    def _range_changed(self, *_: object) -> None:
        if not self._drawing and self._ordered:  # 橫軸不依序時，點和範圍無關
            self._draw()

    def _draw(self) -> None:
        low, high = self._view.viewRange()[0]
        buckets = max(100, int(self._view.width()))
        line = self.line_box.currentData()
        for curve, item in zip(self._curves, self._items, strict=True):
            if not item.isVisible():
                continue
            hold = line is Line.STEPS or (curve.discrete and line is Line.STRAIGHT)
            x, y = curve.x, curve.y.astype(np.float64)
            if self._ordered:
                x, y = outline(x, y, _NO_GAPS, low, high, buckets, hold)
            else:
                x, y = thinned(x, y)
                if hold and len(x):
                    x, y = np.repeat(x, 2)[1:], np.repeat(y, 2)[:-1]
            item.setData(x, y)


def _limits(x: np.ndarray) -> tuple[float, float] | None:
    finite = x[np.isfinite(x)]
    return (float(finite.min()), float(finite.max())) if len(finite) else None


def _plain(text: str) -> str:
    """座標軸的標題會被當成 HTML；名稱與單位可能來自別人的檔案。"""
    return visible(text).replace("&", "&amp;").replace("<", "&lt;")
