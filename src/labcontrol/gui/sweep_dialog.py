"""參數掃描與公差分析的對話框：選擇參數與指標，按「執行」後在背景模擬，可以取消。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from threading import Event
from time import monotonic, sleep

from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QWidget,
)

from labcontrol.apps.paramtext import format_number
from labcontrol.apps.sweep import MAX_CASES, Measure, Metric, Parameter, Trace
from labcontrol.apps.sweep_tool import (
    Kind,
    MetricEntry,
    ParamChoice,
    StudySettings,
    StudySource,
    TraceChoice,
    analyse,
    check,
    option_names,
    program,
    read_metric,
    read_tolerance,
    read_values,
    tolerance_range,
    usual_unit,
)
from labcontrol.apps.tolerance import Distribution, Toleranced
from labcontrol.core.errors import LabControlError, visible
from labcontrol.gui.analysis_dialog import AnalysisDialog, options, whole
from labcontrol.gui.term_table import EntryTable

_NAME, _CURRENT, _VALUES, _TOLERANCE, _UNIT = range(5)
_PARAM_TITLES = ("參數", "模型中的值", "掃描的數值", "公差", "單位")
_SIGNAL, _MEASURE, _COMMAND, _RESULT_UNIT, _LOW, _HIGH, _START, _STOP, _REMOVE = range(9)
_METRIC_TITLES = ("訊號", "指標", "命令", "單位", "下限", "上限", "開始 (s)", "結束 (s)", "")
_TEXTS = {
    "unit": _RESULT_UNIT,
    "minimum": _LOW,
    "maximum": _HIGH,
    "start": _START,
    "stop": _STOP,
}
_WORK, _REST = 0.005, 0.0005  # 背景每計算多久就讓出多久（秒）
_MOST_LISTED = 6  # 說明中最多列出的參數


@dataclass(frozen=True)
class ParamEntry:
    """一個參數填寫的內容；``unit`` 是 None 時使用模型中的單位。"""

    values: str = ""
    tolerance: str = ""
    unit: str | None = None


@dataclass(frozen=True)
class StudyEntries:
    """填寫的內容，修改模型後再次開啟時恢復；已經不存在的參數與訊號略過。"""

    title: str = ""
    kind: Kind = Kind.SWEEP
    params: Mapping[Parameter, ParamEntry] = field(default_factory=dict)
    metrics: tuple[MetricEntry, ...] | None = None
    distribution: Distribution = Distribution.UNIFORM
    count: int = 200
    seed: int = 1


class _Run:
    """一次執行的進度，由背景執行緒更新；不使用畫面的元件，因此對話框關閉後仍可以安全結束。"""

    def __init__(self) -> None:
        self.cancelled = Event()
        self.finished = 0
        self.started = self._yielded = monotonic()

    def stopped(self) -> bool:
        """在每個時間步呼叫，並定時讓出一小段時間。

        否則畫面每執行一小段都要等待直譯器鎖，開始執行後的重畫會停頓約半秒。
        """
        if monotonic() - self._yielded > _WORK:
            sleep(_REST)
            self._yielded = monotonic()
        return self.cancelled.is_set()

    def count(self) -> None:
        self.finished += 1

    def remaining(self, total: int) -> float:
        """依已經完成的平均時間估計還要幾秒；至少完成一次才能使用。"""
        return (monotonic() - self.started) / self.finished * (total - self.finished)


class StudyDialog(AnalysisDialog):
    """模擬可能很久，因此按「執行」才開始；執行中不能修改設定。"""

    settings_width = 620

    def __init__(
        self,
        source: StudySource,
        entries: StudyEntries | None = None,
        parent: QWidget | None = None,
    ) -> None:
        self.model = source
        same = entries is not None and entries.title == source.title
        self._before = entries if same else StudyEntries()
        self._run = _Run()
        self._settings: StudySettings | None = None  # 目前的設定；不合規定時是 None
        self._used: StudySettings | None = None  # 顯示的結果使用的設定
        super().__init__(f"參數掃描與公差分析：{visible(source.title)}", (), None, parent)
        self.resize(1280, 760)

    def _build_settings(self, form: QFormLayout) -> None:
        before = self._before
        self.kind = options(Kind, before.kind)
        self.kind.setToolTip(
            "掃描：每個參數依填入的數值，模擬全部的組合\n"
            "抽樣：參數在公差內隨機改變，估計合格的比例\n"
            "上下限的組合：只用公差的兩端，次數少，但不保證包含最差的情況"
        )
        self.search = QLineEdit()
        self.search.setPlaceholderText("輸入模組或參數的名稱；填寫過的一直列出")
        self.search.setClearButtonEnabled(True)
        self.params = ParamTable(self.model.params, before.params)
        self.distribution = QComboBox()
        for member in Distribution:
            self.distribution.addItem(member.label, member)
        self.distribution.setCurrentIndex(list(Distribution).index(before.distribution))
        self.distribution.setToolTip(
            "不知道實際的分布時使用均勻分布；常態分布以公差的上下限為 3 倍標準差"
        )
        self.count = whole(1, MAX_CASES - 1, before.count)
        self.count.setToolTip("次數越多，合格比例的誤差越小；200 次約 ±7 個百分點")
        self.seed = whole(0, 2**31 - 1, before.seed)
        self.seed.setToolTip("相同的種子得到相同的結果")
        self.metrics = MetricTable(self.model.traces, before.metrics)
        self.add_metric = QPushButton("加入指標")
        self.run_button = QPushButton("執行")
        self.cancel_button = QPushButton("取消執行")
        for button in (self.add_metric, self.run_button, self.cancel_button):
            button.setAutoDefault(False)
        self.cancel_button.setEnabled(False)
        self.progress = QProgressBar()
        self.progress.setFormat("%v／%m 次")
        self.progress.setAccessibleName("完成的次數")
        adding = QHBoxLayout()
        adding.addWidget(self.add_metric)
        adding.addStretch(1)
        running = QHBoxLayout()
        running.addWidget(self.run_button)
        running.addWidget(self.cancel_button)
        running.addWidget(self.progress, 1)
        form.addRow("方法", self.kind)
        form.addRow("尋找參數", self.search)
        form.addRow(self.params)
        form.addRow("分布", self.distribution)
        form.addRow("抽樣的次數", self.count)
        form.addRow("亂數的種子", self.seed)
        form.addRow(self.metrics)
        form.addRow(adding)
        form.addRow(running)
        self._locked = (
            *(self.kind, self.search, self.params, self.distribution, self.count, self.seed),
            *(self.metrics, self.add_metric),
        )
        self._watch(self.kind, self.distribution, self.count, self.seed)
        self.search.textChanged.connect(self._show_fields)
        self.params.edited.connect(self.refresh)
        self.metrics.edited.connect(self.refresh)
        self.add_metric.clicked.connect(partial(self.metrics.add, None))
        self.run_button.clicked.connect(self.run)
        self.cancel_button.clicked.connect(self.cancel)

    def _show_fields(self) -> None:
        kind = self.kind.currentData()
        self.params.show_for(kind, self.search.text())
        self.form.setRowVisible(self.distribution, kind is Kind.SAMPLING)
        self.form.setRowVisible(self.count, kind is Kind.SAMPLING)
        self.form.setRowVisible(self.seed, kind is Kind.SAMPLING)

    def _source_changed(self) -> None:
        for box in (self.source, self.element):  # 沒有要分析的變數
            self.form.setRowVisible(box, False)
        self.refresh()

    @property
    def entries(self) -> StudyEntries:
        return StudyEntries(
            self.model.title,
            self.kind.currentData(),
            self.params.entries(),
            self.metrics.entries(),
            self.distribution.currentData(),
            self.count.value(),
            self.seed.value(),
        )

    def settings(self) -> StudySettings:
        """目前填寫的設定；不合規定時丟出說明原因的錯誤。"""
        kind = self.kind.currentData()
        columns, items = [], []
        for choice, entry in self.params.filled(kind):
            if kind is Kind.SWEEP:
                values = read_values(choice, entry.values, entry.unit)
                columns.append((choice.parameter, values))
            else:
                tolerance = read_tolerance(choice, entry.tolerance)
                shape = self.distribution.currentData()
                items.append(Toleranced(choice.parameter, tolerance, shape))
        metrics: tuple[Metric, ...] = tuple(map(read_metric, self.metrics.entries()))
        found = StudySettings(
            kind, metrics, tuple(columns), tuple(items), self.count.value(), self.seed.value()
        )
        check(found)
        return found

    # --- 執行 ---

    def refresh(self) -> None:
        """設定改變時只檢查並說明要做什麼，不開始模擬；先前的結果仍然保留。"""
        if self._job is not None:
            return
        self._texts = [line.text() for line in self._lines]
        self.copied.clear()
        self._settings = None
        try:
            settings = self.settings()
            self.code.setPlainText(program(self.model, settings))
        except LabControlError as error:
            self.code.clear()
            text, problem = str(error), True
        else:
            self._settings = settings
            text, problem = self._plan_text(settings), False
        ready = self._settings is not None
        self.run_button.setEnabled(ready)
        self.copy_button.setEnabled(ready)
        self.add_button.setEnabled(self._outcome is not None)
        if self._outcome is None:  # 執行之前顯示需要的次數
            self.progress.setRange(0, settings.total if ready else 1)
            self.progress.setValue(0)
            self.progress.setTextVisible(ready)
        if self._outcome is not None and self._settings != self._used:
            text += "\n圖與表格是修改設定之前的結果。"
        elif self._outcome is not None:
            text, problem = "\n".join(self._outcome.notes), False
        self.message.show_text(text, problem=problem)

    def _plan_text(self, settings: StudySettings) -> str:
        lines = []
        for choice, entry in self.params.filled(settings.kind):
            if settings.kind is Kind.SWEEP:
                values = dict(settings.columns)[choice.parameter]
                lines.append(f"{choice.label}：{len(values)} 個數值")
            else:
                low, high = tolerance_range(choice, read_tolerance(choice, entry.tolerance))
                unit = f" {choice.unit}" if choice.unit else ""
                lines.append(f"{choice.label}：{format_number(low)} 到 {format_number(high)}{unit}")
        if len(lines) > _MOST_LISTED:
            lines[_MOST_LISTED:] = [f"另有 {len(lines) - _MOST_LISTED} 個參數"]
        extra = "（包含標稱值 1 次）" if settings.kind.tolerance else ""
        lines.append(f"需要模擬 {settings.total} 次{extra}，按「執行」開始。")
        return "\n".join([*lines, *self.model.notes])

    def run(self) -> None:
        if self._job is not None or self._settings is None:
            return
        settings, self._used = self._settings, self._settings
        self._run = _Run()
        self._clear()
        self.progress.setRange(0, settings.total)
        self.progress.setValue(0)
        self._lock(True)
        self.message.show_text("執行中…")
        self._begin(partial(analyse, self.model, settings, self._run.stopped, self._run.count))

    def cancel(self) -> None:
        """在目前的時間步結束後停止，已經完成的各次仍然整理成結果。"""
        self._run.cancelled.set()
        self.cancel_button.setEnabled(False)
        if self._job is not None:
            self.message.show_text("取消中…")

    def _lock(self, running: bool) -> None:
        for widget in self._locked:
            widget.setEnabled(not running)
        self.run_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        if running:
            self.cancel_button.setFocus()

    def _clear(self) -> None:
        self._outcome = None
        self.add_button.setEnabled(False)
        self.chart.show_chart(None)
        self._fill((), ())

    def _poll(self) -> None:
        if self._job is None:
            return
        finished, total = self._run.finished, self.progress.maximum()
        if finished != self.progress.value():
            self.progress.setValue(finished)
            if not self._run.cancelled.is_set():
                rest = self._run.remaining(total)
                self.message.show_text(f"執行中…約剩 {rest:.0f} 秒")
        if not self._job.done:
            return
        job, self._job = self._job, None
        self._timer.stop()
        self.progress.setValue(self._run.finished)
        self._lock(False)
        self.run_button.setFocus()
        if job.error is not None:
            code = self.code.toPlainText()
            self._fail(job.error)
            self.code.setPlainText(code)  # 設定沒有改變，程式仍然正確
            self.copy_button.setEnabled(True)
        else:
            self._show(job.result)

    def _fill(self, titles: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
        super()._fill(titles, rows)
        header = self.table.horizontalHeader()
        header.setMaximumSectionSize(420)
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(header.length() < self.table.viewport().width())

    def reject(self) -> None:
        """執行中按 Esc 或「關閉」時先取消，才不會失去已經完成的結果；再按一次就關閉。"""
        if self._job is not None and not self._run.cancelled.is_set():
            self.cancel()
            return
        super().reject()

    def done(self, result: int) -> None:
        self._run.cancelled.set()
        super().done(result)


class ParamTable(EntryTable):
    """每個參數一列，填寫過的才會改變。"""

    def __init__(
        self, choices: Sequence[ParamChoice], before: Mapping[Parameter, ParamEntry]
    ) -> None:
        super().__init__(_PARAM_TITLES, (200, 110, 190, 190, 70), 250)
        self._choices = choices
        self.setRowCount(len(choices))
        for row, choice in enumerate(choices):
            old = before.get(choice.parameter, ParamEntry())
            current = f"{choice.text} {choice.unit}" if choice.unit else choice.text
            self.put(row, _NAME, choice.label)
            self.put(row, _CURRENT, current)
            self.put(row, _VALUES, old.values, editable=True)
            self.put(row, _TOLERANCE, old.tolerance, editable=True)
            unit = choice.unit if old.unit is None else old.unit
            self.put(row, _UNIT, unit, editable=not choice.listed)
            self.item(row, _VALUES).setToolTip(_values_tip(choice))
            self.item(row, _TOLERANCE).setToolTip("例如 5%、±0.1 V 或 -1/+2 %；標稱值是模型中的值")
        self.itemChanged.connect(lambda _: self.edited.emit())

    def show_for(self, kind: Kind, wanted: str) -> None:
        """只列出這個方法可以使用，且名稱符合或已經填寫的參數。"""
        self.setColumnHidden(_VALUES, kind.tolerance)
        self.setColumnHidden(_UNIT, kind.tolerance)
        self.setColumnHidden(_TOLERANCE, not kind.tolerance)
        words = wanted.casefold().split()
        for row, choice in enumerate(self._choices):
            name = choice.label.casefold()
            found = all(word in name for word in words) or self._text(row, _column(kind))
            self.setRowHidden(row, not (choice.suits(kind) and found))

    def _text(self, row: int, column: int) -> str:
        return self.item(row, column).text().strip()

    def _entry(self, row: int) -> ParamEntry:
        unit = self._text(row, _UNIT)
        same = unit == self._choices[row].unit
        return ParamEntry(
            self._text(row, _VALUES), self._text(row, _TOLERANCE), None if same else unit
        )

    def filled(self, kind: Kind) -> list[tuple[ParamChoice, ParamEntry]]:
        """要改變的參數，依表格的順序；``unit`` 是實際使用的單位。"""
        return [
            (
                choice,
                ParamEntry(
                    self._text(row, _VALUES), self._text(row, _TOLERANCE), self._text(row, _UNIT)
                ),
            )
            for row, choice in enumerate(self._choices)
            if choice.suits(kind) and self._text(row, _column(kind))
        ]

    def entries(self) -> dict[Parameter, ParamEntry]:
        """沒有填寫的不記住，模型中的單位改變時才會使用新的。"""
        found = {c.parameter: self._entry(row) for row, c in enumerate(self._choices)}
        return {key: entry for key, entry in found.items() if entry != ParamEntry()}


def _column(kind: Kind) -> int:
    return _TOLERANCE if kind.tolerance else _VALUES


def _values_tip(choice: ParamChoice) -> str:
    if not choice.listed:
        return "例如「1, 2, 4」或「1 到 4，共 7 個」"
    # 提示會被當成 HTML；選項可能來自外掛。
    names = visible("、".join(option_names(choice.spec).values()))
    names = names.replace("&", "&amp;").replace("<", "&lt;")
    return f"<span>填入選項，以逗號分隔：{names}</span>"


class MetricTable(EntryTable):
    """每個指標一列，由右側的按鈕移除。"""

    def __init__(self, traces: Sequence[TraceChoice], before: Sequence[MetricEntry] | None) -> None:
        super().__init__(_METRIC_TITLES, (140, 120, 120, 54, 54, 54, 62, 62, 48), 130)
        self.setMaximumHeight(130)  # 其餘的空間留給參數
        self.horizontalHeader().setStretchLastSection(False)
        self._traces = {t.trace: t for t in traces}
        self._rows: list[_MetricRow] = []
        for entry in (None,) if before is None else before:
            if entry is None or entry.signal in self._traces:
                self.add(entry)
        self._show_command()
        self.itemChanged.connect(lambda _: self.edited.emit())

    def add(self, entry: MetricEntry | None, *_: object) -> None:
        """加在最後；None 表示第一個訊號的最終值。"""
        signal = next(iter(self._traces.values()))
        if entry is None:
            entry = MetricEntry(signal.trace, unit=usual_unit(Measure.FINAL, signal))
        place = self.rowCount()
        line = _MetricRow(self._traces, entry)
        self.blockSignals(True)
        self.insertRow(place)
        self._rows.append(line)
        for column, widget in (
            (_SIGNAL, line.signal),
            (_MEASURE, line.measure),
            (_COMMAND, line.command),
            (_REMOVE, line.remove),
        ):
            self.setCellWidget(place, column, widget)
        for name, column in _TEXTS.items():
            self.put(place, column, getattr(entry, name), editable=True)
        self.item(place, _START).setToolTip("只使用這個時刻之後的資料；步階響應的指標是步階的時刻")
        self.item(place, _STOP).setToolTip("只使用這個時刻之前的資料")
        self.blockSignals(False)
        line.signal.currentIndexChanged.connect(partial(self._chosen, line))
        line.measure.currentIndexChanged.connect(partial(self._chosen, line))
        line.command.currentIndexChanged.connect(lambda _: self.edited.emit())
        line.remove.clicked.connect(partial(self._removed, line))
        self._show_command()
        self.edited.emit()

    def _removed(self, line: _MetricRow, *_: object) -> None:
        place = self._rows.index(line)
        del self._rows[place]
        self.removeRow(place)
        self._show_command()
        self.edited.emit()

    def _chosen(self, line: _MetricRow, *_: object) -> None:
        """改選訊號或指標時，還沒有改過的單位跟著改變。"""
        item = self.item(self._rows.index(line), _RESULT_UNIT)
        before, line.usual = line.usual, usual_unit(line.chosen, self._traces[line.trace])
        if item.text().strip() == before:
            self.blockSignals(True)
            item.setText(line.usual)
            self.blockSignals(False)
        line.show_command()
        self._show_command()
        self.edited.emit()

    def _show_command(self) -> None:
        self.setColumnHidden(_COMMAND, not any(line.chosen.of_step for line in self._rows))

    def entries(self) -> tuple[MetricEntry, ...]:
        return tuple(
            MetricEntry(
                line.trace,
                line.chosen,
                command=line.command.currentData(),
                **{name: self.item(row, column).text() for name, column in _TEXTS.items()},
            )
            for row, line in enumerate(self._rows)
        )


class _MetricRow:
    """一列中的選單與按鈕。"""

    def __init__(self, traces: Mapping[Trace, TraceChoice], entry: MetricEntry) -> None:
        self.signal, self.measure, self.command = QComboBox(), QComboBox(), QComboBox()
        self.command.addItem("沒有", None)
        for trace, choice in traces.items():
            for box in (self.signal, self.command):
                box.addItem(visible(choice.label), trace)
        for measure in Measure:
            self.measure.addItem(measure.label, measure)
        known = list(traces)
        self.signal.setCurrentIndex(known.index(entry.signal))
        self.measure.setCurrentIndex(list(Measure).index(entry.measure))
        if entry.command in known:
            self.command.setCurrentIndex(known.index(entry.command) + 1)
        self.command.setToolTip("由命令改變的時刻開始計算；沒有選擇時，在「開始」填入步階的時刻")
        self.remove = QPushButton("移除")
        self.remove.setAutoDefault(False)
        self.usual = usual_unit(entry.measure, traces[entry.signal])
        self.show_command()

    def show_command(self) -> None:
        self.command.setEnabled(self.chosen.of_step)

    @property
    def trace(self) -> Trace:
        return self.signal.currentData()

    @property
    def chosen(self) -> Measure:
        return self.measure.currentData()
