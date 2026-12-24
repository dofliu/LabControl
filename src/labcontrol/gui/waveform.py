"""波形圖元件：顯示一個記錄模組的資料，含時間視窗、暫停檢視與游標讀值。"""

from __future__ import annotations

from time import perf_counter

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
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

from labcontrol.core.errors import visible
from labcontrol.core.signals import SignalKind
from labcontrol.engine.recording import NewData, Series
from labcontrol.engine.simulation import Simulation
from labcontrol.gui.signal_table import format_value

# 固定順序；相鄰的顏色在色覺異常時仍可分辨。分別用於淺色與深色背景。
_LIGHT = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
_DARK = ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263")
# 顏色用完後改變線型，不重複相同的外觀。
_STYLES = (
    Qt.PenStyle.SolidLine,
    Qt.PenStyle.DashLine,
    Qt.PenStyle.DotLine,
    Qt.PenStyle.DashDotLine,
)
MAX_CURVES = len(_LIGHT) * len(_STYLES)
MAX_ROWS = 1_000_000
WINDOWS = (None, *(m * 10.0**e for e in range(-5, 4) for m in (1, 2, 5)))
# 畫圖最多占用介面執行緒約四分之一的時間；資料很多時改為降低更新率。
_REST = 3.0
_NAME, _A, _B, _DIFFERENCE, _UNIT = range(5)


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


class History:
    """已讀取的資料，最多保留最近 ``limit`` 筆。"""

    def __init__(self, columns: int, limit: int) -> None:
        self._limit = limit
        self._data = [np.empty(1024) for _ in range(columns + 1)]  # 第一個是時間
        self.clear()

    def clear(self) -> None:
        self._start = self._stop = 0
        self._gaps: list[int] = []
        self.trimmed = False

    def append(self, time: np.ndarray, columns: list[np.ndarray], *, gap: bool) -> None:
        added = len(time)
        if not added:
            return
        if added > self._limit:
            time, columns = time[-self._limit :], [c[-self._limit :] for c in columns]
            self.trimmed, added = True, self._limit
        kept = self._stop - self._start
        if kept + added > self._limit:
            self._start += kept + added - self._limit
            self.trimmed = True
        if self._stop + added > len(self._data[0]):
            self._move(added)
        if gap and self._stop > self._start:
            self._gaps.append(self._stop)
        for target, source in zip(self._data, [time, *columns], strict=True):
            target[self._stop : self._stop + added] = source
        self._stop += added
        self._gaps = [g for g in self._gaps if g > self._start]

    def _move(self, added: int) -> None:
        """搬到新的陣列開頭，並留下和現有資料一樣多的空間，搬動的次數才不會太多。"""
        kept = self._stop - self._start
        capacity = max(1024, 2 * (kept + added))
        for i, old in enumerate(self._data):
            self._data[i] = np.empty(capacity)
            self._data[i][:kept] = old[self._start : self._stop]
        self._gaps = [g - self._start for g in self._gaps]
        self._start, self._stop = 0, kept

    @property
    def time(self) -> np.ndarray:
        return self._data[0][self._start : self._stop]

    def column(self, index: int) -> np.ndarray:
        return self._data[index + 1][self._start : self._stop]

    @property
    def gaps(self) -> np.ndarray:
        return np.array(self._gaps, dtype=int) - self._start


class Waveform(QWidget):
    """顯示 ``Simulation`` 中一個記錄模組的波形。由擁有者定時呼叫 ``refresh``。

    圖只建立一次，切換模型或記錄時只更換曲線。圖例使用表格，同時顯示游標的讀值。
    """

    def __init__(self) -> None:
        super().__init__()
        self._simulation: Simulation | None = None
        self._reader = None
        self._series: list[Series] = []  # 每條曲線的來源
        self._holds: list[bool] = []
        self._curves: list[pg.PlotCurveItem] = []
        self._history = History(0, MAX_ROWS)
        self._omitted = 0
        self._missed = 0
        self._next_draw = 0.0
        self._updating = False  # 由程式改變畫面時，不當成使用者的操作

        dark = self.palette().base().color().lightness() < 128
        self._colors = _DARK if dark else _LIGHT
        self._ink = "#c9c9c9" if dark else "#444444"
        self._build("#191919" if dark else "#ffffff")
        self.set_simulation(None)

    # --- 建立畫面 ---

    def _build(self, background: str) -> None:
        self.record_box = QComboBox()
        self.record_box.setToolTip("要顯示的記錄模組")
        self.record_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.record_box.currentIndexChanged.connect(self._select_record)
        self.window_box = QComboBox()
        for window in WINDOWS:
            self.window_box.addItem(
                "全部" if window is None else f"最近 {_seconds(window)}", window
            )
        self.window_box.setToolTip("顯示多長的時間")
        self.window_box.currentIndexChanged.connect(self._follow)
        self.freeze_button = QPushButton("暫停檢視")
        self.freeze_button.setCheckable(True)
        self.freeze_button.setToolTip("畫面停在目前的範圍，模擬繼續執行；拖曳或縮放圖形時自動啟用")
        self.freeze_button.toggled.connect(self._freeze)
        self.cursor_button = QPushButton("游標")
        self.cursor_button.setCheckable(True)
        self.cursor_button.setToolTip("顯示兩條可拖曳的游標，讀取記錄的數值")
        self.cursor_button.toggled.connect(self._show_cursors)
        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        for item in (self.record_box, self.window_box, self.freeze_button, self.cursor_button):
            bar.addWidget(item)
        bar.addStretch(1)

        self.plot = pg.PlotWidget(background=background)
        item = self.plot.getPlotItem()
        item.setMenuEnabled(False)  # 內建選單只有英文，部分功能和這裡的操作衝突
        item.hideButtons()
        item.showGrid(x=True, y=True, alpha=0.2)
        for side in ("left", "bottom"):
            axis = item.getAxis(side)
            # 自動加前綴會把 m^2 變成 km^2，意思不同，因此直接顯示數值。
            axis.enableAutoSIPrefix(False)
            axis.setPen(self._ink)
            axis.setTextPen(self._ink)
        item.setLabel("bottom", "時間 (s)")
        self._view = item.getViewBox()
        self._view.sigRangeChangedManually.connect(self._moved_by_user)
        self._view.sigXRangeChanged.connect(self._redraw_if_moved)
        self._view.sigResized.connect(self._redraw_if_moved)
        self.cursors = [
            pg.InfiniteLine(
                angle=90,
                movable=True,
                pen=pg.mkPen(self._ink, width=1, style=style),
                hoverPen=pg.mkPen(self._ink, width=3),
                label=name,
                labelOpts={"position": 0.95, "color": self._ink},
            )
            for name, style in (("A", Qt.PenStyle.SolidLine), ("B", Qt.PenStyle.DashLine))
        ]
        for cursor in self.cursors:
            cursor.setVisible(False)
            item.addItem(cursor, ignoreBounds=True)
            cursor.sigPositionChanged.connect(self._cursor_moved)

        self.legend = QTableWidget(0, 5)
        self.legend.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.legend.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.legend.verticalHeader().hide()
        self.legend.verticalHeader().setDefaultSectionSize(24)
        self.legend.setMinimumHeight(110)
        header = self.legend.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(_NAME, QHeaderView.ResizeMode.Stretch)
        self.legend.itemChanged.connect(self._toggle_curve)
        self.note = QLabel()
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        self.note.setWordWrap(True)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.plot)
        splitter.addWidget(self.legend)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 2)
        splitter.setChildrenCollapsible(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(bar)
        layout.addWidget(splitter, 1)
        layout.addWidget(self.note)

    # --- 選擇資料 ---

    def set_simulation(self, simulation: Simulation | None) -> None:
        """改為顯示另一個模擬；None 表示沒有資料。"""
        self._simulation = simulation
        records = () if simulation is None else simulation.result.records
        self.record_box.blockSignals(True)
        self.record_box.clear()
        for record in records:
            self.record_box.addItem(visible(record.name), record.block_id)
        if not records:
            self.record_box.addItem("沒有記錄模組" if simulation is not None else "沒有資料")
        self.record_box.setEnabled(len(records) > 1)
        self.record_box.blockSignals(False)
        self._select_record()

    def _select_record(self) -> None:
        block_id = self.record_box.currentData()
        self._reader = None if block_id is None else self._simulation.reader(block_id)
        first = None if self._reader is None else self._reader.read()
        self._set_series(() if first is None else first.record.series)
        if first is not None:
            self._history = History(len(self._series), min(MAX_ROWS, first.record.recording.limit))
            self._take(first)
        self._follow()

    def _set_series(self, series: tuple[Series, ...]) -> None:
        for curve in self._curves:
            self.plot.removeItem(curve)
        names, self._series, self._holds, self._curves = [], [], [], []
        self._history = History(0, MAX_ROWS)
        steps = (
            {}
            if self._simulation is None
            else {step.block_id: step.sample_time for step in self._simulation.plan.steps}
        )
        for one in series:
            # 離散訊號在兩次取樣之間保持不變，畫成斜線會誤導。
            hold = one.kind is not SignalKind.NUMBER or (
                steps[one.source.block_id].period is not None
            )
            for name, _ in one.elements():
                names.append(name)
                self._series.append(one)
                self._holds.append(hold)
        self._omitted = max(0, len(names) - MAX_CURVES)
        del names[MAX_CURVES:], self._series[MAX_CURVES:], self._holds[MAX_CURVES:]

        self.legend.blockSignals(True)
        self.legend.setRowCount(len(names))
        for row, name in enumerate(names):
            shown = row < len(self._colors)
            color = self._colors[row % len(self._colors)]
            style = _STYLES[row // len(self._colors)]
            curve = pg.PlotCurveItem(
                pen=pg.mkPen(color, width=2, style=style), connect="finite", antialias=False
            )
            curve.setVisible(shown)
            self.plot.addItem(curve)
            self._curves.append(curve)
            texts = (visible(name), "", "", "", visible(self._series[row].unit or ""))
            for column, text in enumerate(texts):
                self.legend.setItem(row, column, QTableWidgetItem(text))
            item = self.legend.item(row, _NAME)
            item.setIcon(_swatch(color, style))
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if shown else Qt.CheckState.Unchecked)
        self.legend.blockSignals(False)
        self._label_axis()
        self._show_readings()

    def _toggle_curve(self, item: QTableWidgetItem) -> None:
        if item.column() == _NAME:
            self._curves[item.row()].setVisible(item.checkState() is Qt.CheckState.Checked)
            self._label_axis()
            self._draw()

    def _label_axis(self) -> None:
        """顯示中的曲線單位都相同時才標在軸上；沒有指定單位時不猜測。"""
        units = {
            one.unit
            for one, curve in zip(self._series, self._curves, strict=True)
            if curve.isVisible()
        }
        if len(units) > 1:
            text = "單位不同，見下表"
        else:
            unit = next(iter(units), None)
            text = "數值" if unit is None else f"數值 ({visible(unit)})"
        self.plot.getPlotItem().setLabel("left", text)

    # --- 更新 ---

    def refresh(self, *, force: bool = False) -> None:
        """讀取新增的資料並更新曲線。資料很多時會略過幾次；``force`` 為 True 時不略過。"""
        if self._reader is None:
            return
        begin = perf_counter()
        if not force and begin < self._next_draw:
            return
        data = self._reader.read()
        if data.restarted or data.missed or len(data.record.time):
            self._take(data)
            self._draw()
        end = perf_counter()
        self._next_draw = end + _REST * (end - begin)

    def _take(self, data: NewData) -> None:
        if data.restarted:
            self._history.clear()
            self._missed = 0
            self.freeze_button.setChecked(False)  # 原本檢視的資料已經不在
        columns = [column for one in data.record.series for _, column in one.elements()]
        # 保留最早的資料時，遺漏的在後面，不會造成中斷。
        gap = data.missed > 0 and data.record.recording.keep == "latest"
        if gap and not data.restarted:
            self._missed += data.missed
        self._history.append(data.record.time, columns[:MAX_CURVES], gap=gap)
        self._show_note()

    def _show_note(self) -> None:
        notes = []
        if self._omitted:
            notes.append(f"只列出前 {MAX_CURVES} 條曲線，另有 {self._omitted} 條沒有列出")
        if self._missed:
            notes.append(f"有 {self._missed} 筆來不及讀取就被覆寫，曲線在該處斷開")
        if self._history.trimmed:
            notes.append(f"只顯示最近 {len(self._history.time)} 筆")
        self.note.setText("；".join(notes))
        self.note.setVisible(bool(notes))

    def _draw(self) -> None:
        """依目前的範圍畫出曲線；沒有暫停檢視時，先移到最新的資料。"""
        time = self._history.time
        self._updating = True
        try:
            if not self.freeze_button.isChecked():
                self._view.setXRange(*self._range(time), padding=0)
            low, high = self._view.viewRange()[0]
            buckets = max(100, int(self._view.width()))
            gaps = self._history.gaps
            for i, curve in enumerate(self._curves):
                if curve.isVisible():
                    column = self._history.column(i)
                    curve.setData(*outline(time, column, gaps, low, high, buckets, self._holds[i]))
        finally:
            self._updating = False
        self._show_readings()

    def _range(self, time: np.ndarray) -> tuple[float, float]:
        window = self.window_box.currentData()
        if not len(time):
            return 0.0, 1.0 if window is None else window
        first, last = float(time[0]), float(time[-1])
        if window is None:
            return first, last if last > first else first + 1.0
        first = max(first, last - window)
        return first, first + window

    # --- 檢視 ---

    def _follow(self) -> None:
        """回到隨最新資料移動的畫面。"""
        if self.freeze_button.isChecked():
            self.freeze_button.setChecked(False)  # 會再呼叫這裡
            return
        self._view.enableAutoRange(axis="y")
        self._draw()

    def _freeze(self, frozen: bool) -> None:
        if frozen:
            self._view.disableAutoRange()
        else:
            self._follow()

    def _moved_by_user(self, *_: object) -> None:
        self.freeze_button.setChecked(True)

    def _redraw_if_moved(self, *_: object) -> None:
        if not self._updating:
            self._draw()

    # --- 游標 ---

    def _show_cursors(self, shown: bool) -> None:
        if shown:
            low, high = self._view.viewRange()[0]
            values = [cursor.value() for cursor in self.cursors]
            # 位置仍在畫面中時保留，否則放到看得到的地方。
            if values[0] == values[1] or not all(low <= v <= high for v in values):
                for cursor, part in zip(self.cursors, (1 / 3, 2 / 3), strict=True):
                    cursor.setValue(low + part * (high - low))
        for cursor in self.cursors:
            cursor.setVisible(shown)
        self._show_readings()

    def _cursor_moved(self, cursor: pg.InfiniteLine) -> None:
        """停在最近的一筆紀錄，讀到的是記錄的數值，不是內插的結果。"""
        row = self._row(cursor.value())
        if row is not None:
            cursor.blockSignals(True)
            cursor.setValue(float(self._history.time[row]))
            cursor.blockSignals(False)
        self._show_readings()

    def _row(self, value: float) -> int | None:
        """最接近的一筆；超出資料範圍時為 None。"""
        time = self._history.time
        if not len(time) or not time[0] <= value <= time[-1]:
            return None
        after = int(np.searchsorted(time, value))
        if after and value - time[after - 1] <= time[after] - value:
            return after - 1
        return after

    def _show_readings(self) -> None:
        shown = self.cursor_button.isChecked()
        for column in (_A, _B, _DIFFERENCE):
            self.legend.setColumnHidden(column, not shown)
        titles = ["曲線", "A", "B", "B − A", "單位"]
        if shown:
            time = self._history.time
            rows = [self._row(cursor.value()) for cursor in self.cursors]
            both = None not in rows
            for column, row in zip((_A, _B), rows, strict=True):
                if row is not None:
                    titles[column] += f"\n{time[row]:.6g} s"
            if both:
                titles[_DIFFERENCE] += f"\n{time[rows[1]] - time[rows[0]]:.6g} s"
            for i, one in enumerate(self._series):
                values = [None if row is None else self._history.column(i)[row] for row in rows]
                texts = ["" if v is None else format_value(v, one) for v in values]
                numeric = both and one.kind is SignalKind.NUMBER
                texts.append(f"{values[1] - values[0]:.6g}" if numeric else "")
                for column, text in zip((_A, _B, _DIFFERENCE), texts, strict=True):
                    self.legend.item(i, column).setText(text)
        self.legend.setHorizontalHeaderLabels(titles)


def _seconds(value: float) -> str:
    for scale, unit in ((1.0, "秒"), (1e-3, "毫秒")):
        if value >= scale:
            return f"{value / scale:g} {unit}"
    return f"{value / 1e-6:g} 微秒"


def _swatch(color: str, style: Qt.PenStyle) -> QIcon:
    """圖例的線段，和曲線的顏色與線型相同。"""
    pixmap = QPixmap(28, 12)
    pixmap.fill(QColor(0, 0, 0, 0))
    painter = pg.QtGui.QPainter(pixmap)
    painter.setPen(pg.mkPen(color, width=3, style=style))
    painter.drawLine(1, 6, 27, 6)
    painter.end()
    return QIcon(pixmap)
