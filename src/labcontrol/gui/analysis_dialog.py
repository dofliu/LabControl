"""運算工作台的對話框：選擇變數與設定，在背景計算，顯示圖、表格與對應的 Python 程式。

各種分析繼承 ``AnalysisDialog``，只需提供設定的欄位、計算與程式。欄位以 ``options``、
``whole`` 與 ``number`` 等函式建立，並交給 ``_watch``，改變時就重新計算。
"""

from __future__ import annotations

import html
from collections.abc import Callable, Sequence
from enum import Enum

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTabBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from pyqtgraph.GraphicsScene.mouseEvents import MouseClickEvent

from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.background import Lookup
from labcontrol.apps.workbench import (
    Chart,
    Outcome,
    SettingsError,
    Trace,
    element_label,
    elements,
    in_range,
)
from labcontrol.core.errors import LabControlError, visible
from labcontrol.gui.console_text import fixed_font
from labcontrol.gui.labels import Hint
from labcontrol.gui.plotting import outline, plain_plot, plot_colors, swatch
from labcontrol.gui.variable_plot import thinned

_POLL_MS = 30
_PAUSE_MS = 600  # 停止輸入多行的文字這麼久之後才計算
_NO_GAPS = np.empty(0, int)
_FLOOR = 1e-12  # 對數的縱軸不顯示比最大值小這麼多倍的值，否則捨入誤差會占滿整張圖


class ChartView(QWidget):
    """顯示 ``Chart``；資料很多時依畫面的寬度取點，保留每一段的最小與最大值。

    在指定範圍的圖（``Chart.focus``）上按一下時送出 ``picked``：兩軸的位置，與一個像素的大小。
    """

    picked = Signal(float, float, float)

    def __init__(self) -> None:
        super().__init__()
        self._chart: Chart | None = None
        self.items: list[pg.PlotDataItem] = []
        self._drawing = False
        self._log_x = False
        self._colors, ink, background = plot_colors(self)
        self.logarithmic = QCheckBox("縱軸使用對數")
        self.logarithmic.toggled.connect(self._change_scale)
        self.whole_button = QPushButton()
        self.whole_button.setAutoDefault(False)
        self.whole_button.clicked.connect(self.show_all)
        self.legend = QHBoxLayout()
        bar = QHBoxLayout()
        bar.addWidget(self.logarithmic)
        bar.addWidget(self.whole_button)
        bar.addStretch(1)
        bar.addLayout(self.legend)
        self.plot = plain_plot(background, ink)
        self._view = self.plot.getPlotItem().getViewBox()
        self._view.sigXRangeChanged.connect(self._range_changed)
        self._view.sigResized.connect(self._range_changed)
        self.plot.scene().sigMouseClicked.connect(self._clicked)
        layout = QVBoxLayout(self)
        layout.addLayout(bar)
        layout.addWidget(self.plot, 1)
        self._describe_button()

    def _describe_button(self) -> None:
        focused = self._chart is not None and self._chart.focus is not None
        self.whole_button.setText("回到原本的範圍" if focused else "顯示全部")
        where = "一開始的範圍" if focused else "包含全部資料的範圍"
        self.whole_button.setToolTip(f"回到{where}；以滑鼠拖曳移動，以滾輪縮放")

    def show_chart(self, chart: Chart | None) -> None:
        """None 表示清空。橫軸的範圍或意義改變時，回到包含全部資料的範圍。"""
        same = (
            chart is not None and self._chart is not None and _frame(chart) == _frame(self._chart)
        )
        before = None if self._chart is None else self._chart.logarithmic
        self._chart = None  # 曲線全部換好之前，範圍改變時不可重畫
        logarithmic = None if chart is None else chart.logarithmic
        self.logarithmic.setEnabled(logarithmic is not None)
        if logarithmic is None or before is not logarithmic:
            self.logarithmic.setChecked(bool(logarithmic))
        self._view.setAspectLocked(chart is not None and chart.focus is not None)
        log_x = chart is not None and chart.log_x
        if log_x is not self._log_x:
            self._log_x = log_x
            self.plot.getPlotItem().setLogMode(log_x, self.logarithmic.isChecked())
            same = False
        for item in self.items:
            self.plot.removeItem(item)
        self.items = []
        while self.legend.count():
            old = self.legend.takeAt(0).widget()
            old.hide()  # 真正刪除之前不可和新的圖例重疊
            old.deleteLater()
        plot = self.plot.getPlotItem()
        plot.setLabel("bottom", _plain(chart.x_label) if chart else "")
        plot.setLabel("left", _plain(chart.y_label) if chart else "")
        if chart is None:
            self._describe_button()
            return
        count = -1
        for trace in chart.traces:
            count += not trace.joined
            color = self._colors[count % len(self._colors)]
            pen = None if trace.marks else pg.mkPen(color, width=2)
            item = pg.PlotDataItem(
                connect="finite",
                antialias=False,
                pen=pen,
                symbol=("x" if trace.cross else "o") if trace.marks else None,
                symbolSize=12 if trace.cross else 9,
                symbolPen=None,
                symbolBrush=color,
            )
            item.setZValue(trace.layer)
            self.plot.addItem(item)
            self.items.append(item)
            if not trace.joined:
                self._add_legend(trace.name, color, trace)
        self._chart = chart
        self._describe_button()
        if same:
            self._draw()
        else:
            self.show_all()

    def _add_legend(self, name: str, color: str, trace: Trace) -> None:
        key = QLabel(("✕" if trace.cross else "●") if trace.marks else "")
        if trace.marks:
            key.setStyleSheet(f"color: {color}")
        else:
            key.setPixmap(swatch(color, Qt.PenStyle.SolidLine).pixmap(28, 12))
        text = QLabel(visible(name))
        text.setTextFormat(Qt.TextFormat.PlainText)
        self.legend.addWidget(key)
        self.legend.addWidget(text)

    def _change_scale(self, logarithmic: bool) -> None:
        low, high = self._view.viewRange()[0]
        self._drawing = True
        self.plot.getPlotItem().setLogMode(self._log_x, logarithmic)  # 也會改變橫軸的範圍
        self._view.setXRange(low, high, padding=0.0)
        self._drawing = False
        self._view.enableAutoRange(axis="y")
        self._draw()

    def show_all(self) -> None:
        if self._chart is None:
            return
        if self._chart.focus is not None:
            left, right, bottom, top = self._chart.focus
            self._drawing = True
            self._view.setRange(xRange=(left, right), yRange=(bottom, top), padding=0.0)
            self._drawing = False
            self._draw()
            return
        low, high = self._shown(np.array(_frame(self._chart)[1:]))
        self._drawing = True
        # 圓點剛好在邊緣時留出空間，否則只看得到一半。
        ends = _frame(self._chart)[1:]
        edge = any(t.marks and len(t.x) and {t.x[0], t.x[-1]} & {*ends} for t in self._chart.traces)
        if high <= low:  # 只有一個位置時放在中央
            half = max(0.5, abs(low) / 10)
            low, high = low - half, high + half
        self._view.setXRange(low, high, padding=0.02 if edge else 0.0)
        self._drawing = False
        self._view.enableAutoRange(axis="y")
        self._draw()

    def _shown(self, x: np.ndarray) -> np.ndarray:
        """橫軸上的位置；使用對數時是以 10 為底的對數。"""
        return np.log10(x) if self._log_x else x

    def _clicked(self, event: MouseClickEvent) -> None:
        """拖曳與滾輪不會呼叫。"""
        if self._chart is None or self._chart.focus is None:
            return
        inside = self._view.sceneBoundingRect().contains(event.scenePos())
        if event.button() is Qt.MouseButton.LeftButton and inside:
            place = self._view.mapSceneToView(event.scenePos())
            self.picked.emit(place.x(), place.y(), self._view.viewPixelSize()[0])

    def _range_changed(self, *_: object) -> None:
        if not self._drawing:
            self._draw()

    def _draw(self) -> None:
        if self._chart is None:
            return
        low, high = self._view.viewRange()[0]
        buckets = max(100, int(self._view.width()))
        for trace, item in zip(self._chart.traces, self.items, strict=True):
            x, y = trace.x, trace.y
            if self.logarithmic.isChecked() and len(y):
                y = np.where(y > _FLOOR * np.max(np.abs(y)), y, np.nan)
            if trace.path:
                x, y = thinned(x, y)
            elif not trace.marks:
                x, y = outline(self._shown(x), y, _NO_GAPS, low, high, buckets, False)
                x = 10**x if self._log_x else x  # setData 會自行換成對數
            item.setData(x, y)


class AnalysisDialog(QDialog):
    """按「加入工作區」後，結果的變數在 ``variables``。

    子類別在 ``_build_settings`` 建立欄位並交給 ``_watch``；``_task`` 依目前的設定傳回計算與程式，
    設定不合規定時丟出錯誤。只顯示和目前的設定有關的欄位時，改寫 ``_show_fields``。
    """

    settings_width = 320
    source_title = "變數"
    element_title = "元素"
    element_tip = "向量與矩陣一次分析一個元素"

    def __init__(
        self,
        title: str,
        every: Sequence[Variable | NamedSystem],
        chosen: Variable | NamedSystem | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1080, 680)
        self.variables: tuple[Variable | NamedSystem, ...] = ()
        self._outcome: Outcome | None = None
        # 同一時間只有一件工作；進行中又改變設定時，只留最後一次的要求。
        self._job: Lookup[Outcome] | None = None
        self._next: Callable[[], Outcome] | None = None
        self._stale = False  # 進行中的工作完成後，結果已經不需要
        self._lines: list[QLineEdit] = []
        self._texts: list[str] = []
        self._pause = QTimer(self)
        self._pause.setSingleShot(True)
        self._pause.setInterval(_PAUSE_MS)
        self._pause.timeout.connect(self.refresh)
        self._build(every)
        if chosen is not None:
            self.source.setCurrentIndex([v is chosen for v in every].index(True))
        self._timer = QTimer(self)
        self._timer.setInterval(_POLL_MS)
        self._timer.timeout.connect(self._poll)
        self._source_changed()
        self.source.currentIndexChanged.connect(self._source_changed)
        self.element.currentIndexChanged.connect(self.refresh)

    def _build(self, every: Sequence[Variable | NamedSystem]) -> None:
        self.source = QComboBox()
        for variable in every:
            self.source.addItem(visible(variable.name), variable)
        self.element = QComboBox()
        self.element.setToolTip(self.element_tip)
        self.form = QFormLayout()
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.form.addRow(self.source_title, self.source)
        self.form.addRow(self.element_title, self.element)
        self._build_settings(self.form)
        self._show_fields()
        self.message = Hint()
        left = QWidget()
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(self.form)
        column.addWidget(self.message)
        column.addStretch(1)

        self.charts = QTabBar()
        self.charts.setExpanding(False)
        self.charts.setDrawBase(False)
        self.charts.currentChanged.connect(self._show_chart)
        self.charts.hide()
        self.chart = ChartView()
        self.drawing = QWidget()
        above = QVBoxLayout(self.drawing)
        above.setContentsMargins(0, 0, 0, 0)
        above.addWidget(self.charts)
        above.addWidget(self.chart, 1)
        self.table = result_table()
        results = QSplitter(Qt.Orientation.Vertical)
        results.addWidget(self.drawing)
        results.addWidget(self.table)
        results.setSizes([400, 200])
        results.setChildrenCollapsible(False)
        self.code = QPlainTextEdit()
        self.code.setReadOnly(True)
        self.code.setFont(fixed_font())
        self.code.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.copy_button = QPushButton("複製程式")
        self.copy_button.setToolTip("貼到 Python 主控台後按 Ctrl+Enter 執行，或存成腳本")
        self.copy_button.setAutoDefault(False)
        self.copy_button.clicked.connect(self.copy_code)
        self.copied = QLabel()
        below = QHBoxLayout()
        below.addWidget(self.copy_button)
        below.addWidget(self.copied, 1)
        page = QWidget()
        rows = QVBoxLayout(page)
        rows.addWidget(self.code, 1)
        rows.addLayout(below)
        self.tabs = QTabWidget()
        self.tabs.addTab(results, "結果")
        self.tabs.addTab(page, "Python 程式")

        parts = QSplitter(Qt.Orientation.Horizontal)
        parts.addWidget(left)
        parts.addWidget(self.tabs)
        parts.setSizes([self.settings_width, 760])
        parts.setStretchFactor(1, 1)
        parts.setChildrenCollapsible(False)
        buttons = self.buttons = QDialogButtonBox()
        # 使用 AcceptRole 會成為預設的按鈕，在欄位中按 Enter 就關閉對話框，而不是套用設定。
        self.add_button = buttons.addButton("加入工作區", QDialogButtonBox.ButtonRole.ActionRole)
        self.add_button.setAutoDefault(False)
        close = buttons.addButton("關閉", QDialogButtonBox.ButtonRole.RejectRole)
        close.setAutoDefault(False)
        self.add_button.clicked.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(parts, 1)
        layout.addWidget(buttons)

    # --- 由子類別提供 ---

    def _build_settings(self, form: QFormLayout) -> None:
        raise NotImplementedError

    def _places(self, variable: Variable) -> tuple[tuple[int, ...], ...]:
        """可以選擇的元素。"""
        return elements(variable)

    def _place_text(self, place: tuple[int, ...]) -> str:
        """選單中顯示的文字。"""
        return element_label(place)

    def _show_fields(self) -> None:
        """依目前的設定顯示或隱藏欄位。"""

    def _task(self, variable: Variable) -> tuple[Callable[[], Outcome], str]:
        """在背景執行的計算，以及對應的程式。計算不可使用畫面的元件。"""
        raise NotImplementedError

    # --- 欄位 ---

    def _watch(self, *fields: QWidget) -> None:
        """欄位改變時更新顯示的欄位並重新計算。"""
        for field in fields:
            if isinstance(field, QComboBox):
                field.currentIndexChanged.connect(self._edited)
            elif isinstance(field, QSpinBox):
                field.valueChanged.connect(self._edited)
            elif isinstance(field, QCheckBox):
                field.toggled.connect(self._edited)
            elif isinstance(field, QPlainTextEdit):
                field.textChanged.connect(self._typing)
            else:
                assert isinstance(field, QLineEdit)
                self._lines.append(field)
                self._texts.append(field.text())
                field.editingFinished.connect(self._line_edited)

    def _edited(self) -> None:
        self._show_fields()
        self.refresh()

    def _line_edited(self) -> None:
        """離開欄位時也會呼叫；內容沒有改變就不重新計算。"""
        if [line.text() for line in self._lines] != self._texts:
            self.refresh()

    def _typing(self) -> None:
        """輸入途中不計算；先前的結果已經不是目前的內容，因此不能加入工作區。"""
        self._outcome = None
        self._next, self._stale = None, True
        self.add_button.setEnabled(False)
        self.copy_button.setEnabled(False)
        self.message.show_text("停止輸入後就會計算")
        self._pause.start()

    # --- 計算 ---

    @property
    def busy(self) -> bool:
        return self._pause.isActive() or self._job is not None

    def _source_changed(self) -> None:
        places = self._places(self.source.currentData())
        self.element.blockSignals(True)
        self.element.clear()
        for place in places:
            self.element.addItem(self._place_text(place), place)
        self.element.blockSignals(False)
        self.form.setRowVisible(self.element, len(places) > 1)
        self.refresh()

    def refresh(self) -> None:
        """依目前的設定重新計算；完成前不能加入工作區。"""
        # 程式也會填入欄位；記住這次使用的內容，之後改回先前的內容時才會重新計算
        self._texts = [line.text() for line in self._lines]
        self._pause.stop()
        self._outcome = None
        self.add_button.setEnabled(False)
        self.copied.clear()
        try:
            action, code = self._task(self.source.currentData())
        except LabControlError as error:
            self._next, self._stale = None, True
            self._fail(error)
            return
        self.code.setPlainText(code)
        self.copy_button.setEnabled(True)
        self.message.show_text("計算中…")
        if self._job is None:
            self._begin(action)
        else:
            self._next = action

    def _begin(self, action: Callable[[], Outcome]) -> None:
        self._job, self._stale = Lookup(action), False
        self._timer.start()

    def _poll(self) -> None:
        if self._job is None or not self._job.done:
            return
        job, self._job = self._job, None
        if self._next is not None:
            action, self._next = self._next, None
            self._begin(action)
            return
        self._timer.stop()
        if self._stale:
            return
        if job.error is not None:
            self._fail(job.error)
        else:
            self._show(job.result)

    def _show(self, outcome: Outcome) -> None:
        self._outcome = outcome
        self.add_button.setEnabled(bool(outcome.rows))
        titles = [chart.title for chart in outcome.charts]
        if titles != [self.charts.tabText(i) for i in range(self.charts.count())]:
            self.charts.blockSignals(True)
            while self.charts.count():
                self.charts.removeTab(0)
            for title in titles:
                self.charts.addTab(title)
            self.charts.blockSignals(False)
        self.charts.setVisible(len(titles) > 1)
        self.drawing.setVisible(bool(titles))  # 沒有圖時，把空間留給表格
        self._show_chart()
        self._fill(outcome.titles, outcome.rows)
        if outcome.problem:
            self.message.show_text(outcome.problem, problem=True)
        else:
            self.message.show_text("\n".join(outcome.notes))

    def _show_chart(self) -> None:
        """只顯示選取的圖；沒有結果時清空。"""
        charts = () if self._outcome is None else self._outcome.charts
        self.chart.show_chart(charts[self.charts.currentIndex()] if charts else None)

    def _fill(self, titles: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
        fill_table(self.table, titles, rows)

    def _fail(self, error: Exception) -> None:
        """清除先前的結果，否則會被當成目前設定的結果。"""
        self.chart.show_chart(None)
        self._fill((), ())
        self.code.clear()
        self.copy_button.setEnabled(False)
        if isinstance(error, LabControlError):
            text = str(error)
        elif isinstance(error, MemoryError):
            text = "記憶體不足\n修正方式：減少資料的筆數"
        elif isinstance(error, (ArithmeticError, np.linalg.LinAlgError)):
            text = (
                f"數值太大或太小，超出能計算的範圍（{type(error).__name__}：{error}）\n"
                "修正方式：檢查欄位與係數的數值；改用較適合的單位，使數值的大小相近"
            )
        else:
            text = (
                f"發生未預期的錯誤：{type(error).__name__}：{error}\n"
                "修正方式：把這段訊息回報給開發者"
            )
        self.message.show_text(text, problem=True)

    # --- 按鈕 ---

    def copy_code(self) -> None:
        text = self.code.toPlainText()
        QApplication.clipboard().setText(text)
        first = "先把變數送入主控台，" if text.startswith("#") else ""  # 沒有用到變數時不需要
        self.copied.setText(f"已複製；{first}貼上後按 Ctrl+Enter 執行")

    def accept(self) -> None:
        if self._outcome is None or not self._outcome.rows:
            return
        self.variables = self._outcome.variables
        super().accept()

    def done(self, result: int) -> None:
        # 進行中的工作不能中斷，完成後結果直接丟棄。
        self._timer.stop()
        self._pause.stop()
        self._job = self._next = None
        super().done(result)


def result_table() -> QTableWidget:
    """只能檢視的表格，各欄平均分配寬度。"""
    table = QTableWidget()
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    table.verticalHeader().hide()
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    return table


def fill_table(table: QTableWidget, titles: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    table.setColumnCount(len(titles))
    table.setHorizontalHeaderLabels([visible(t) for t in titles])
    table.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            item = QTableWidgetItem(visible(text))
            # 內容太長而顯示不完時，可以看到全文；提示會被當成 HTML。
            item.setToolTip(f"<span>{html.escape(visible(text))}</span>" if text else "")
            table.setItem(i, j, item)


def options(kind: type[Enum], default: Enum) -> QComboBox:
    box = QComboBox()
    for member in kind:
        box.addItem(member.value, member)
    box.setCurrentIndex(list(kind).index(default))
    return box


def whole(low: int, high: int, value: int) -> QSpinBox:
    box = QSpinBox()
    box.setRange(low, high)
    box.setValue(value)
    box.setKeyboardTracking(False)  # 輸入到一半時不計算
    return box


def number(name: str, text: str, unit: str = "Hz") -> float | None:
    """欄位中的數字；空白時是 None。"""
    if not text.strip():
        return None
    try:
        return float(text)
    except ValueError:
        raise SettingsError(
            f"{name}「{text}」不是數字", fix=f"填入以 {unit} 為單位的數字"
        ) from None


def seconds(name: str, text: str) -> float | None:
    """欄位中的時間；空白時是 None。"""
    value = number(name, text, "秒")
    return None if value is None else in_range(name, value)


def _frame(chart: Chart) -> tuple[str | float, ...]:
    """橫軸的意義與範圍；這些都相同時，重新計算後保留使用者縮放的範圍。"""
    if chart.focus is not None:
        return (chart.x_label, *chart.focus)
    curves = [t.x for t in chart.traces if len(t.x)]
    return (
        chart.x_label,
        min((float(x[0]) for x in curves), default=0.0),
        max((float(x[-1]) for x in curves), default=1.0),
    )


def _plain(text: str) -> str:
    """座標軸的標題會被當成 HTML；名稱與單位可能來自別人的檔案。"""
    return visible(text).replace("&", "&amp;").replace("<", "&lt;")
