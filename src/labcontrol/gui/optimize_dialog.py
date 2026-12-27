"""最佳化的對話框。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial

from PySide6.QtWidgets import QComboBox, QFormLayout, QLineEdit, QPlainTextEdit, QWidget

from labcontrol.analysis.optimization import Range
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.ode_tool import Entered, usable_value
from labcontrol.apps.optimize_tool import (
    OptimizeSettings,
    Term,
    analyse,
    names_used,
    program,
)
from labcontrol.apps.workbench import Outcome, SettingsError
from labcontrol.core.errors import LabControlError
from labcontrol.gui.analysis_dialog import AnalysisDialog, number
from labcontrol.gui.console_text import fixed_font
from labcontrol.gui.term_table import SourceTable, TypedRow

_TITLES = ("名稱", "用途", "數值", "下限", "上限", "單位", "溫度的種類")
_NAME, _USE, _VALUE, _LOW, _HIGH, _UNIT, _KIND = range(len(_TITLES))
# 各欄的寬度；顯示溫度的種類時縮小其他欄，全部的欄都看得到。
_WIDTHS = {False: (90, 95, 75, 70, 70, 85, 0), True: (60, 80, 60, 55, 55, 65, 110)}
_TALLEST = 305  # 表格的高度；名稱更多時捲動
_FIXED, _ADJUSTED = range(2)
_USES = {"固定": (_VALUE, _UNIT), "調整": (_LOW, _HIGH, _UNIT)}


@dataclass(frozen=True)
class OptimizeEntries:
    """對話框中填寫的內容，再次開啟時恢復，修改條件後可以重新計算。"""

    goal: str = ""
    maximize: bool = False
    unit: str = ""
    constraints: str = ""
    rows: Mapping[str, TypedRow] = field(default_factory=dict)


class OptimizeDialog(AnalysisDialog):
    """不需要選擇資料；``others`` 是工作區的變數，純量可以當成固定的值。"""

    settings_width = 510

    def __init__(
        self,
        others: Sequence[Variable] = (),
        entries: OptimizeEntries | None = None,
        parent: QWidget | None = None,
    ) -> None:
        self._scalars = [v for v in others if usable_value(v)]
        self._entries = entries or OptimizeEntries()
        super().__init__("最佳化", (), None, parent)
        self.resize(1240, 720)
        self.goal.setFocus()

    def _build_settings(self, form: QFormLayout) -> None:
        before = self._entries
        self.direction = QComboBox()
        self.direction.addItem("最小", False)
        self.direction.addItem("最大", True)
        self.direction.setCurrentIndex(int(before.maximize))
        self.goal = QLineEdit(before.goal)
        self.goal.setPlaceholderText("例如 密度 * b * h * L")
        self.goal.setToolTip("只寫算式，不寫等號；三角函數的引數是弧度")
        self.unit = QLineEdit(before.unit)
        self.unit.setPlaceholderText("SI 的數值")
        self.unit.setToolTip("目標要使用的單位，例如 g 或 W")
        self.constraints = QPlainTextEdit(before.constraints)
        self.constraints.setFont(fixed_font())
        self.constraints.setTabChangesFocus(True)
        self.constraints.setPlaceholderText("可以空白，例如\n6 * F * L / (b * h**2) <= 應力上限")
        self.constraints.setToolTip(
            "一行一個，以 <=、>= 或 = 連接兩個算式；上下限分成兩行。直接寫出的數字是 SI 的數值"
        )
        self.constraints.setMinimumHeight(75)
        self.constraints.setMaximumHeight(110)
        self.terms = SourceTable(
            _TITLES, _WIDTHS, _USES, (_USE, _VALUE, _UNIT), self._scalars, before.rows
        )
        self.terms.edited.connect(self.refresh)
        form.addRow("求", self.direction)
        form.addRow("目標", self.goal)
        form.addRow("目標的單位", self.unit)
        form.addRow("限制條件", self.constraints)
        form.addRow(self.terms)
        self._watch(self.direction, self.goal, self.unit, self.constraints)

    def _show_fields(self) -> None:
        self.form.setRowVisible(self.terms, self.terms.rowCount() > 0)

    def _source_changed(self) -> None:
        for box in (self.source, self.element):  # 沒有要分析的變數
            self.form.setRowVisible(box, False)
        self.refresh()

    def refresh(self) -> None:
        try:
            names = names_used(self.goal.text(), self.constraints.toPlainText())
        except LabControlError:  # 保留原本的表格；計算時會說明原因
            pass
        else:
            if names != self.terms.names():
                self.terms.list_names(names)
                self.terms.setMinimumHeight(min(max(190, 30 * len(names) + 35), _TALLEST))
                self._show_fields()
        super().refresh()

    # --- 計算 ---

    @property
    def entries(self) -> OptimizeEntries:
        return OptimizeEntries(
            self.goal.text(),
            self.direction.currentData(),
            self.unit.text(),
            self.constraints.toPlainText(),
            dict(self.terms.remembered),
        )

    def settings(self) -> OptimizeSettings:
        goal, constraints = self.goal.text(), self.constraints.toPlainText()
        names = names_used(goal, constraints)  # 有錯誤時，表格仍是先前的內容
        chosen = [self.terms.chosen(row) for row in range(len(names))]
        if _ADJUSTED not in [use for use in chosen if isinstance(use, int)]:
            raise SettingsError(
                "還沒有要調整的參數", fix="在表格把要找出的參數改成「調整」，並填入下限與上限"
            )
        empty = [
            f"「{name}」的{_TITLES[column]}"
            for row, name in enumerate(names)
            for column in self._needed(row)
            if not self.terms.text(row, column)
        ]
        if empty:
            raise SettingsError(f"{'、'.join(empty)}還沒有填寫", fix="在表格填入數字")
        terms = {name: self._term(row, name) for row, name in enumerate(names)}
        return OptimizeSettings(
            goal,
            terms,
            constraints,
            self.direction.currentData(),
            self.unit.text().strip() or None,
        )

    def _needed(self, row: int) -> tuple[int, ...]:
        """必須填寫的欄。"""
        return {_FIXED: (_VALUE,), _ADJUSTED: (_LOW, _HIGH)}.get(self._use(row), ())

    def _use(self, row: int) -> int | None:
        chosen = self.terms.chosen(row)
        return chosen if isinstance(chosen, int) else None

    def _term(self, row: int, name: str) -> Term:
        chosen = self.terms.chosen(row)
        if isinstance(chosen, Variable):
            return chosen
        numbers = [self._number(row, name, column) for column in self._needed(row)]
        unit, kind = self.terms.unit(row)
        if chosen == _FIXED:
            return Entered(numbers[0], unit, kind)
        return Range(*numbers, unit, kind)

    def _number(self, row: int, name: str, column: int) -> float:
        text = self.terms.text(row, column)
        try:
            value = number(name, text)
        except SettingsError:
            raise SettingsError(
                f"「{name}」的{_TITLES[column]}「{text}」不是數字",
                fix="填入數字，例如 0.05 或 5e-2；單位填在另一欄",
            ) from None
        assert value is not None  # 空白的已經列在 settings 的說明
        return value

    def _task(self, variable: Variable | None) -> tuple[Callable[[], Outcome], str]:
        settings = self.settings()
        return partial(analyse, settings), program(settings)
