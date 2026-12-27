"""時間整理的對話框。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QWidget,
)

from labcontrol.analysis.interpolation import Method
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.time_tool import Kind, TimeSettings, analyse, program, usual_step
from labcontrol.apps.workbench import Outcome, SettingsError
from labcontrol.core.errors import visible
from labcontrol.gui.analysis_dialog import AnalysisDialog, number, options

_DATA = Qt.ItemDataRole.UserRole


class TimeDialog(AnalysisDialog):
    """``together`` 是開啟時已經勾選、一起處理的變數。"""

    settings_width = 340

    def __init__(
        self,
        every: Sequence[Variable],
        chosen: Variable | None = None,
        parent: QWidget | None = None,
        together: Sequence[Variable] = (),
    ) -> None:
        self._every = tuple(every)
        self._together = {v.name for v in together}
        super().__init__("時間整理", every, chosen, parent)

    def _build_settings(self, form: QFormLayout) -> None:
        default = TimeSettings()
        self.kind = options(Kind, default.kind)
        self.others = QListWidget()
        self.others.setFixedHeight(110)
        self.others.setToolTip("勾選的變數以相同的方式處理，之後才能一起計算")
        for variable in self._every:
            item = QListWidgetItem(visible(variable.name), self.others)
            item.setData(_DATA, variable)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            checked = variable.name in self._together
            item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        self.others.itemChanged.connect(self._edited)
        self.start, self.stop, self.step = QLineEdit(), QLineEdit(), QLineEdit()
        self.from_zero = QCheckBox("時間重新由 0 開始")
        self.from_zero.setToolTip("減去開始的時間；一起處理的變數減去相同的時間，先後關係不變")
        self.like = QComboBox()
        self.like.setToolTip("只保留全部變數都有資料的時段；這個變數也會列入結果")
        self.method = options(Method, default.method)
        self.method.setToolTip("兩筆資料之間的計算方式；布林與列舉一律沿用前值")
        form.addRow("整理的方式", self.kind)
        form.addRow("一起處理", self.others)
        form.addRow("開始 (s)", self.start)
        form.addRow("結束 (s)", self.stop)
        form.addRow("", self.from_zero)
        form.addRow("間隔 (s)", self.step)
        form.addRow("使用時刻", self.like)
        form.addRow("內插方法", self.method)
        self._used_by = {
            self.start: {Kind.SECTION},
            self.stop: {Kind.SECTION},
            self.from_zero: {Kind.SECTION},
            self.step: {Kind.EVEN},
            self.like: {Kind.ALIGN},
            self.method: {Kind.EVEN, Kind.ALIGN},
        }
        self._watch(self.kind, *self._used_by)

    def _show_fields(self) -> None:
        for field, kinds in self._used_by.items():
            self.form.setRowVisible(field, self.kind.currentData() in kinds)
        self.form.setRowVisible(self.others, len(self._every) > 1)

    def _places(self, variable: Variable) -> tuple[tuple[int, ...], ...]:
        return ((),)  # 向量與矩陣的全部元素一起處理

    def _source_changed(self) -> None:
        source = self.source.currentData()
        for row in range(self.others.count()):
            item = self.others.item(row)
            item.setHidden(item.data(_DATA) is source)
        before = self.like.currentData()
        self.like.blockSignals(True)
        self.like.clear()
        for variable in self._every:
            if variable is not source:
                self.like.addItem(visible(variable.name), variable)
                if variable is before:
                    self.like.setCurrentIndex(self.like.count() - 1)
        self.like.blockSignals(False)
        # 沒有填入時使用的值，顯示在欄位中。
        self.start.setPlaceholderText(f"{source.time[0]:.6g}")
        self.stop.setPlaceholderText(f"{source.time[-1]:.6g}")
        self._usual = usual_step(source)
        self.step.setPlaceholderText("" if self._usual is None else f"{self._usual:.6g}")
        super()._source_changed()

    def settings(self) -> TimeSettings:
        kind, source = self.kind.currentData(), self.source.currentData()
        items = [self.others.item(row) for row in range(self.others.count())]
        others = tuple(
            item.data(_DATA)
            for item in items
            if item.checkState() is Qt.CheckState.Checked and item.data(_DATA) is not source
        )
        # 沒有顯示的欄位即使填錯，也不影響目前的結果。
        if kind is Kind.SECTION:
            return TimeSettings(
                kind,
                others,
                start=number("開始", self.start.text(), "秒"),
                stop=number("結束", self.stop.text(), "秒"),
                from_zero=self.from_zero.isChecked(),
            )
        if kind is Kind.ALIGN:
            like = self.like.currentData()
            return TimeSettings(kind, others, like=like, method=self.method.currentData())
        step = number("間隔", self.step.text(), "秒")
        step = self._usual if step is None else step
        if step is None:
            raise SettingsError("只有一筆資料，不能決定間隔", fix="填入以秒為單位的間隔")
        return TimeSettings(kind, others, step=step, method=self.method.currentData())

    def _task(self, variable: Variable) -> tuple[Callable[[], Outcome], str]:
        settings = self.settings()
        return partial(analyse, variable, settings), program(variable, settings)
