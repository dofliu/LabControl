"""常微分方程式的對話框。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QLineEdit,
    QPlainTextEdit,
    QTableWidgetItem,
    QWidget,
)

from labcontrol.analysis.workspace import Variable
from labcontrol.apps.ode_tool import (
    Entered,
    Given,
    OdeSettings,
    analyse,
    parameters_in,
    parse_equations,
    program,
    usable_times,
    usable_value,
)
from labcontrol.apps.workbench import Outcome, SettingsError
from labcontrol.core.errors import LabControlError, visible
from labcontrol.core.units import Temperature
from labcontrol.gui.analysis_dialog import AnalysisDialog, number
from labcontrol.gui.console_text import fixed_font
from labcontrol.gui.term_table import TermTable
from labcontrol.gui.variable_dialog import may_be_temperature, temperature_box

_PAUSE_MS = 600  # 停止輸入方程式這麼久之後才計算
_TITLES = ("名稱", "用途", "來源", "數值", "單位", "溫度的種類")
_NAME, _ROLE, _SOURCE, _VALUE, _UNIT, _KIND = range(len(_TITLES))
# 各欄的寬度；顯示溫度的種類時縮小其他欄，全部的欄都看得到。
_WIDTHS = {False: (75, 70, 125, 95, 95, 0), True: (55, 60, 90, 70, 70, 105)}
_START, _PARAMETER = "初始值", "參數"


@dataclass(frozen=True)
class _Row:
    """表格中填過的內容。``source`` 是工作區變數的名稱，空字串表示直接輸入，None 表示沒有選過。"""

    value: str = ""
    unit: str = ""
    source: str | None = None
    kind: Temperature | None = None


@dataclass(frozen=True)
class OdeEntries:
    """對話框中填寫的內容，再次開啟時恢復，修改參數後可以重新計算。"""

    equations: str = ""
    rows: Mapping[str, _Row] = field(default_factory=dict)
    begin: str = f"{OdeSettings.begin:g}"
    end: str = f"{OdeSettings.end:g}"
    step: str = ""
    accuracy: str = ""
    times: str = ""  # 使用哪一個變數的時刻；空字串表示固定的間隔


class OdeDialog(AnalysisDialog):
    """不需要選擇資料；``others`` 是工作區的變數，純量可以當成參數，時間序列可以提供時刻。"""

    settings_width = 470

    def __init__(
        self,
        others: Sequence[Variable] = (),
        entries: OdeEntries | None = None,
        parent: QWidget | None = None,
    ) -> None:
        self._scalars = [v for v in others if usable_value(v)]
        self._clocks = [v for v in others if usable_times(v)]
        self._entries = entries or OdeEntries()
        self._rows = dict(self._entries.rows)  # 名稱暫時從算式消失時，保留填過的內容
        super().__init__("常微分方程式", (), None, parent)
        self.resize(1240, 700)
        self.equations.setFocus()

    def _build_settings(self, form: QFormLayout) -> None:
        before = self._entries
        self._pause = QTimer(self)
        self._pause.setSingleShot(True)
        self._pause.setInterval(_PAUSE_MS)
        self._pause.timeout.connect(self.refresh)
        self.equations = QPlainTextEdit(before.equations)
        self.equations.setFont(fixed_font())
        self.equations.setTabChangesFocus(True)
        self.equations.setPlaceholderText("x' = v\nv' = -(k * x + c * v) / m")
        self.equations.setToolTip(
            "一行一個，左邊是變化率，t 是時間（秒）；高階的方程式拆成多個一階。三角函數的引數是弧度"
        )
        self.equations.setMinimumHeight(90)
        self.equations.setMaximumHeight(130)
        self.equations.textChanged.connect(self._typing)
        self.terms = _Terms()
        self.terms.itemChanged.connect(self._term_edited)
        self.times = QComboBox()
        self.times.setToolTip("使用時間序列的時刻時，結果可以和它逐點比較")
        self.times.addItem("固定的間隔", None)
        for variable in self._clocks:
            self.times.addItem(f"和「{visible(variable.name)}」相同", variable)
            if variable.name == before.times:
                self.times.setCurrentIndex(self.times.count() - 1)
        self.begin, self.end = QLineEdit(before.begin), QLineEdit(before.end)
        self.step, self.accuracy = QLineEdit(before.step), QLineEdit(before.accuracy)
        self.step.setPlaceholderText("分成 1000 等份")
        self.step.setToolTip("結果的間隔，不影響計算的準確度")
        self.accuracy.setPlaceholderText(f"{OdeSettings.accuracy:g}")
        self.accuracy.setToolTip("容許的誤差和各變數最大絕對值的比例，1e-10 到 1e-2")
        form.addRow("方程式", self.equations)
        form.addRow(self.terms)
        form.addRow("時刻", self.times)
        form.addRow("開始 (s)", self.begin)
        form.addRow("結束 (s)", self.end)
        form.addRow("間隔 (s)", self.step)
        form.addRow("準確度", self.accuracy)
        self._watch(self.times, self.begin, self.end, self.step, self.accuracy)

    def _show_fields(self) -> None:
        self.form.setRowVisible(self.terms, self.terms.rowCount() > 0)
        for line in (self.begin, self.end, self.step):
            self.form.setRowVisible(line, self.times.currentData() is None)

    def _source_changed(self) -> None:
        for box in (self.source, self.element):  # 沒有要分析的變數
            self.form.setRowVisible(box, False)
        self.refresh()

    # --- 方程式 ---

    @property
    def busy(self) -> bool:
        return self._pause.isActive() or super().busy

    def _typing(self) -> None:
        """輸入途中不計算；先前的結果已經不是目前的方程式，因此不能加入工作區。"""
        self._outcome = None
        self._next, self._stale = None, True
        self.add_button.setEnabled(False)
        self.copy_button.setEnabled(False)
        self.message.show_text("停止輸入後就會計算")
        self._pause.start()

    def refresh(self) -> None:
        self._pause.stop()
        try:
            rates = parse_equations(self.equations.toPlainText())
            parameters = parameters_in(rates)
        except LabControlError:  # 保留原本的表格；計算時會說明原因
            pass
        else:
            self._list_terms(
                [(name, _START) for name in rates] + [(name, _PARAMETER) for name in parameters]
            )
        super().refresh()

    def done(self, result: int) -> None:
        self._pause.stop()
        super().done(result)

    # --- 初始值與參數 ---

    def _list_terms(self, wanted: list[tuple[str, str]]) -> None:
        terms = self.terms
        if wanted == terms.listed():
            return
        terms.blockSignals(True)
        terms.setRowCount(0)
        for name, role in wanted:
            row = terms.add_name(name)
            before = self._rows.get(name, _Row())
            terms.set_fixed(row, _ROLE, role)
            source = QComboBox()
            source.addItem("直接輸入", None)
            # 沒有選過時，使用工作區中同名的變數。
            chosen = name if before.source is None else before.source
            for variable in self._scalars:
                source.addItem(visible(variable.name), variable)
                if variable.name == chosen:
                    source.setCurrentIndex(source.count() - 1)
            source.currentIndexChanged.connect(partial(self._source_chosen, name))
            terms.setCellWidget(row, _SOURCE, source)
            kind = temperature_box(before.kind)
            kind.currentIndexChanged.connect(partial(self._kind_chosen, name))
            terms.setCellWidget(row, _KIND, kind)
            self._fill_row(row)
        terms.blockSignals(False)
        self._terms_changed()

    def _fill_row(self, row: int) -> None:
        """直接輸入時可以填寫；使用工作區的變數時只顯示它的內容。"""
        chosen = self.terms.cellWidget(row, _SOURCE).currentData()
        before = self._rows.get(self.terms.names()[row], _Row())
        if chosen is None:
            for column, text in ((_VALUE, before.value), (_UNIT, before.unit)):
                self.terms.setItem(row, column, QTableWidgetItem(text))
        else:
            self.terms.set_fixed(row, _VALUE, f"{float(chosen.values):.6g}")
            self.terms.set_fixed(row, _UNIT, visible(chosen.unit or ""))

    def _remember(self, name: str, **changes: object) -> None:
        self._rows[name] = _Row(**{**vars(self._rows.get(name, _Row())), **changes})

    def _source_chosen(self, name: str, *_: object) -> None:
        row = self.terms.names().index(name)
        chosen = self.terms.cellWidget(row, _SOURCE).currentData()
        self._remember(name, source="" if chosen is None else chosen.name)
        self.terms.blockSignals(True)
        self._fill_row(row)
        self.terms.blockSignals(False)
        self._terms_changed()
        self.refresh()

    def _kind_chosen(self, name: str, *_: object) -> None:
        row = self.terms.names().index(name)
        self._remember(name, kind=self.terms.cellWidget(row, _KIND).currentData())
        self.refresh()

    def _term_edited(self, item: QTableWidgetItem) -> None:
        field = "value" if item.column() == _VALUE else "unit"
        self._remember(self.terms.names()[item.row()], **{field: item.text()})
        self._terms_changed()
        self.refresh()

    def _terms_changed(self) -> None:
        """只有用到溫度的單位時，才需要指明種類。"""
        thermal = [self._thermal(row) for row in range(self.terms.rowCount())]
        for row, needed in enumerate(thermal):
            self.terms.cellWidget(row, _KIND).setEnabled(needed)
        self.terms.show_kind(any(thermal))
        self._show_fields()

    def _thermal(self, row: int) -> bool:
        typed = self.terms.cellWidget(row, _SOURCE).currentData() is None
        return typed and may_be_temperature(self.terms.item(row, _UNIT).text().strip() or None)

    def _typed(self, row: int) -> str:
        return self.terms.item(row, _VALUE).text().strip()

    def _given(self, row: int) -> Given:
        name = self.terms.names()[row]
        chosen = self.terms.cellWidget(row, _SOURCE).currentData()
        if chosen is not None:
            return chosen
        text = self._typed(row)
        role = self.terms.item(row, _ROLE).text()
        try:
            value = number(name, text)
        except SettingsError:
            raise SettingsError(
                f"「{name}」的{role}「{text}」不是數字",
                fix="填入數字，例如 0.05 或 5e-2；單位填在另一欄",
            ) from None
        assert value is not None  # 空白的已經列在 settings 的說明
        unit = self.terms.item(row, _UNIT).text().strip() or None
        kind = None
        if self._thermal(row):
            kind = self.terms.cellWidget(row, _KIND).currentData()
            if kind is None:
                raise SettingsError(
                    f"「{name}」的單位「{unit}」可能是溫度或溫差", fix="選擇溫度的種類"
                )
        return Entered(value, unit, kind)

    # --- 計算 ---

    @property
    def entries(self) -> OdeEntries:
        times = self.times.currentData()
        return OdeEntries(
            self.equations.toPlainText(),
            dict(self._rows),
            self.begin.text(),
            self.end.text(),
            self.step.text(),
            self.accuracy.text(),
            "" if times is None else times.name,
        )

    def settings(self) -> OdeSettings:
        text = self.equations.toPlainText()
        parse_equations(text)  # 有錯誤時，表格仍是先前的內容
        names = self.terms.names()
        empty = [name for row, name in enumerate(names) if not self._typed(row)]
        if empty:
            raise SettingsError(
                f"「{'、'.join(empty)}」還沒有數值", fix="在表格填入開始時的值與各參數的值"
            )
        given = {name: self._given(row) for row, name in enumerate(names)}
        accuracy = number("準確度", self.accuracy.text(), "比例")
        common = {
            "equations": text,
            "given": given,
            "accuracy": OdeSettings.accuracy if accuracy is None else accuracy,
        }
        times = self.times.currentData()
        if times is not None:
            return OdeSettings(**common, times=times)
        begin, end = number("開始", self.begin.text(), "s"), number("結束", self.end.text(), "s")
        if end is None:
            raise SettingsError("沒有結束的時刻", fix="填入以 s 為單位的數字")
        step = number("間隔", self.step.text(), "s")
        return OdeSettings(**common, begin=0.0 if begin is None else begin, end=end, step=step)

    def _task(self, variable: Variable | None) -> tuple[Callable[[], Outcome], str]:
        settings = self.settings()
        return partial(analyse, settings), program(settings)


class _Terms(TermTable):
    """每個變數的初始值與每個參數一列。"""

    def __init__(self) -> None:
        super().__init__(_TITLES, _WIDTHS)

    def listed(self) -> list[tuple[str, str]]:
        return [(name, self.item(row, _ROLE).text()) for row, name in enumerate(self.names())]
