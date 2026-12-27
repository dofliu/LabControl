"""常微分方程式的對話框。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial

from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QLineEdit,
    QPlainTextEdit,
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
from labcontrol.gui.analysis_dialog import AnalysisDialog, number
from labcontrol.gui.console_text import fixed_font
from labcontrol.gui.term_table import SourceTable, TypedRow

_TITLES = ("名稱", "用途", "來源", "數值", "單位", "溫度的種類")
_NAME, _ROLE, _SOURCE, _VALUE, _UNIT, _KIND = range(len(_TITLES))
# 各欄的寬度；顯示溫度的種類時縮小其他欄，全部的欄都看得到。
_WIDTHS = {False: (75, 70, 125, 95, 95, 0), True: (55, 60, 90, 70, 70, 105)}
_START, _PARAMETER = "初始值", "參數"


@dataclass(frozen=True)
class OdeEntries:
    """對話框中填寫的內容，再次開啟時恢復，修改參數後可以重新計算。"""

    equations: str = ""
    rows: Mapping[str, TypedRow] = field(default_factory=dict)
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
        super().__init__("常微分方程式", (), None, parent)
        self.resize(1240, 700)
        self.equations.setFocus()

    def _build_settings(self, form: QFormLayout) -> None:
        before = self._entries
        self.equations = QPlainTextEdit(before.equations)
        self.equations.setFont(fixed_font())
        self.equations.setTabChangesFocus(True)
        self.equations.setPlaceholderText("x' = v\nv' = -(k * x + c * v) / m")
        self.equations.setToolTip(
            "一行一個，左邊是變化率，t 是時間（秒）；高階的方程式拆成多個一階。三角函數的引數是弧度"
        )
        self.equations.setMinimumHeight(90)
        self.equations.setMaximumHeight(130)
        self.terms = _Terms(self._scalars, before.rows)
        self.terms.edited.connect(self.refresh)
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
        self._watch(self.equations, self.times, self.begin, self.end, self.step, self.accuracy)

    def _show_fields(self) -> None:
        self.form.setRowVisible(self.terms, self.terms.rowCount() > 0)
        for line in (self.begin, self.end, self.step):
            self.form.setRowVisible(line, self.times.currentData() is None)

    def _source_changed(self) -> None:
        for box in (self.source, self.element):  # 沒有要分析的變數
            self.form.setRowVisible(box, False)
        self.refresh()

    def refresh(self) -> None:
        try:
            rates = parse_equations(self.equations.toPlainText())
            parameters = parameters_in(rates)
        except LabControlError:  # 保留原本的表格；計算時會說明原因
            pass
        else:
            wanted = [(name, _START) for name in rates]
            wanted += [(name, _PARAMETER) for name in parameters]
            if wanted != self.terms.listed():
                names, roles = zip(*wanted, strict=True)
                self.terms.list_names(names, {_ROLE: roles})
                self._show_fields()
        super().refresh()

    # --- 初始值與參數 ---

    def _given(self, row: int) -> Given:
        name = self.terms.names()[row]
        chosen = self.terms.chosen(row)
        if isinstance(chosen, Variable):
            return chosen
        text = self.terms.text(row, _VALUE)
        try:
            value = number(name, text)
        except SettingsError:
            raise SettingsError(
                f"「{name}」的{self.terms.text(row, _ROLE)}「{text}」不是數字",
                fix="填入數字，例如 0.05 或 5e-2；單位填在另一欄",
            ) from None
        assert value is not None  # 空白的已經列在 settings 的說明
        return Entered(value, *self.terms.unit(row))

    # --- 計算 ---

    @property
    def entries(self) -> OdeEntries:
        times = self.times.currentData()
        return OdeEntries(
            self.equations.toPlainText(),
            dict(self.terms.remembered),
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
        empty = [name for row, name in enumerate(names) if not self.terms.text(row, _VALUE)]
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


class _Terms(SourceTable):
    """每個變數的初始值與每個參數一列。"""

    def __init__(self, scalars: Sequence[Variable], before: Mapping[str, TypedRow]) -> None:
        uses = {"直接輸入": (_VALUE, _UNIT)}
        super().__init__(_TITLES, _WIDTHS, uses, (_SOURCE, _VALUE, _UNIT), scalars, before)

    def listed(self) -> list[tuple[str, str]]:
        return [(name, self.item(row, _ROLE).text()) for row, name in enumerate(self.names())]
