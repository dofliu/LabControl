"""誤差比對的對話框。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

import numpy as np
from PySide6.QtWidgets import QCheckBox, QComboBox, QFormLayout, QLineEdit, QWidget

from labcontrol.analysis.workspace import Variable
from labcontrol.apps.compare_tool import (
    Alignment,
    CompareSettings,
    analyse,
    program,
    usual_reach,
)
from labcontrol.apps.workbench import Outcome, Pick, SettingsError, element, picks
from labcontrol.core.errors import visible
from labcontrol.gui.analysis_dialog import AnalysisDialog, number, options

_ERROR_SUFFIX = "_誤差"  # 影片量測的誤差範圍的名稱


class CompareDialog(AnalysisDialog):
    """``together`` 是在工作區選取的變數：第一個是量測，第二個是模擬。"""

    settings_width = 340
    source_title = "量測"
    element_title = "量測的元素"
    element_tip = "向量與矩陣一次比對一個元素"

    def __init__(
        self,
        every: Sequence[Variable],
        chosen: Variable | None = None,
        parent: QWidget | None = None,
        together: Sequence[Variable] = (),
    ) -> None:
        self._picks = picks(every)
        self._together = tuple(together)
        super().__init__("誤差比對", every, chosen, parent)

    def _build_settings(self, form: QFormLayout) -> None:
        self.simulated = QComboBox()
        self.simulated.setToolTip("誤差是模擬減量測；單位與時刻不同時會自動換算與內插")
        self.uncertainty = QComboBox()
        self.uncertainty.setToolTip("量測的誤差範圍，用來判斷模擬和量測的差異是否明顯")
        self.uncertainty.addItem("沒有", None)
        for pick in self._picks:
            self.simulated.addItem(visible(pick.value.name), pick)
            self.uncertainty.addItem(visible(pick.value.name), pick)
        self.alignment = options(Alignment, Alignment.NONE)
        self.alignment.setToolTip("延遲是量測比模擬晚的時間")
        self.delay, self.low, self.high = QLineEdit(), QLineEdit(), QLineEdit()
        self.delay.setPlaceholderText("0")
        self.at_rest = QCheckBox("模擬開始之前保持初始值")
        self.at_rest.setToolTip("系統在模擬開始之前靜止時才勾選；否則這段時間不比對")
        self.start, self.stop, self.steady = QLineEdit(), QLineEdit(), QLineEdit()
        self.steady.setPlaceholderText("最後 10% 的時間")
        self.steady.setToolTip("由這個時刻到結束的平均誤差是穩態誤差")
        form.addRow("模擬", self.simulated)
        form.addRow("量測的誤差範圍", self.uncertainty)
        form.addRow("時間對齊", self.alignment)
        form.addRow("延遲 (s)", self.delay)
        form.addRow("最小延遲 (s)", self.low)
        form.addRow("最大延遲 (s)", self.high)
        form.addRow("", self.at_rest)
        form.addRow("開始 (s)", self.start)
        form.addRow("結束 (s)", self.stop)
        form.addRow("穩態開始 (s)", self.steady)
        self._watch(
            self.simulated, self.uncertainty, self.alignment, self.delay, self.low, self.high,
            self.at_rest, self.start, self.stop, self.steady,
        )  # fmt: skip

    def _show_fields(self) -> None:
        alignment = self.alignment.currentData()
        self.form.setRowVisible(self.delay, alignment is Alignment.GIVEN)
        for field in (self.low, self.high):
            self.form.setRowVisible(field, alignment is Alignment.SEARCH)

    def _source_changed(self) -> None:
        source = self.source.currentData()
        self._choose(self.simulated, self._usual_simulated(source))
        self._choose(self.uncertainty, self._usual_uncertainty(source))
        self.start.setPlaceholderText(f"{source.time[0]:.6g}")
        self.stop.setPlaceholderText(f"{source.time[-1]:.6g}")
        super()._source_changed()

    @staticmethod
    def _choose(box: QComboBox, index: int) -> None:
        box.blockSignals(True)
        box.setCurrentIndex(index)
        box.blockSignals(False)

    def _usual_simulated(self, source: Variable) -> int:
        """目前的選擇可以使用時保留；否則是一起選取的變數，再來是其他的變數。"""
        now = self.simulated.currentIndex()
        if self.isVisible() and now >= 0 and self._picks[now].variable is not source:
            return now
        others = [i for i, pick in enumerate(self._picks) if pick.variable is not source]
        chosen = [i for i in others if any(self._picks[i].variable is v for v in self._together)]
        usual = [i for i in others if not self._picks[i].variable.name.endswith(_ERROR_SUFFIX)]
        return next(iter([*chosen, *usual, *others]), -1)

    def _usual_uncertainty(self, source: Variable) -> int:
        """影片量測得到的誤差範圍和量測同名，自動使用；其他情形由使用者選擇。"""
        for i, pick in enumerate(self._picks, 1):
            same = pick.variable.name == source.name + _ERROR_SUFFIX
            if same and np.array_equal(pick.variable.time, source.time):
                return i
        return 0

    def settings(self) -> CompareSettings:
        alignment = self.alignment.currentData()
        simulated: Pick | None = self.simulated.currentData()
        delay = low = high = 0.0
        # 沒有顯示的欄位即使填錯，也不影響目前的結果。
        if alignment is Alignment.GIVEN:
            delay = number("延遲", self.delay.text(), "秒") or 0.0
        elif alignment is Alignment.SEARCH and simulated is not None:
            reach = usual_reach(self.source.currentData(), simulated.variable)
            given = number("最小延遲", self.low.text(), "秒")
            low = -reach if given is None else given
            given = number("最大延遲", self.high.text(), "秒")
            high = reach if given is None else given
        return CompareSettings(
            simulated,
            self.element.currentData(),
            self.uncertainty.currentData(),
            alignment,
            delay,
            low,
            high,
            self.at_rest.isChecked(),
            number("開始", self.start.text(), "秒"),
            number("結束", self.stop.text(), "秒"),
            number("穩態開始", self.steady.text(), "秒"),
        )

    def _task(self, variable: Variable) -> tuple[Callable[[], Outcome], str]:
        settings = self.settings()
        if settings.simulated is not None:
            one, other = settings.simulated.value, element(variable, settings.element)
            if settings.simulated.variable is variable and one.name == other.name:
                raise SettingsError(
                    f"量測與模擬都是「{one.name}」", fix="在其中一個欄位選擇另一個變數"
                )
            reach = usual_reach(variable, settings.simulated.variable)
            self.low.setPlaceholderText(f"{-reach:.6g}")
            self.high.setPlaceholderText(f"{reach:.6g}")
        return partial(analyse, variable, settings), program(variable, settings)
