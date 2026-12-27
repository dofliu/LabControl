"""查表換算的對話框。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

import numpy as np
from PySide6.QtWidgets import QCheckBox, QComboBox, QFormLayout, QWidget

from labcontrol.analysis.interpolation import Method
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.table_tool import TableSettings, analyse, program
from labcontrol.apps.workbench import Outcome, Pick, picks, places
from labcontrol.core.errors import LabControlError, visible
from labcontrol.gui.analysis_dialog import AnalysisDialog, options


class TableDialog(AnalysisDialog):
    source_title = "讀值"
    element_title = "讀值的元素"
    element_tip = "向量與矩陣一次換算一個元素"

    def __init__(
        self,
        every: Sequence[Variable],
        chosen: Variable | None = None,
        parent: QWidget | None = None,
    ) -> None:
        self._picks = picks(every)
        super().__init__("查表換算", every, chosen, parent)

    def _build_settings(self, form: QFormLayout) -> None:
        default = TableSettings()
        self.x, self.y = QComboBox(), QComboBox()
        for box in (self.x, self.y):
            for pick in self._picks:
                box.addItem(visible(pick.value.name), pick)
        self.x.setToolTip("校正時記錄的讀值，和要換算的讀值是同一種量")
        self.y.setToolTip("校正時對應的標準值，筆數和上一欄相同")
        self.method = options(Method, default.method)
        self.method.setToolTip("兩個校正點之間的計算方式；每一種都通過全部的校正點")
        self.outside = QCheckBox("超出校正範圍時填入 NaN")
        self.outside.setToolTip("沒有勾選時，有任何讀值超出範圍就不換算；兩者都不外插")
        form.addRow("校正表的讀值", self.x)
        form.addRow("校正表的標準值", self.y)
        form.addRow("內插方法", self.method)
        form.addRow("", self.outside)
        # 先選擇適合的標準值，再計算。
        self.x.currentIndexChanged.connect(self._x_changed)
        self._watch(self.y, self.method, self.outside)

    def _places(self, variable: Variable) -> tuple[tuple[int, ...], ...]:
        return places(variable)

    # --- 選擇校正表 ---

    def _source_changed(self) -> None:
        """目前的校正表不適合新的讀值時，改用最先出現的適合的變數。"""
        if not self._measures(self.x.currentData()):
            usable = [i for i, pick in enumerate(self._picks) if self._measures(pick)]
            # 沒有適合的時保持不變，計算時會說明原因。
            self._select(self.x, usable[0] if usable else self.x.currentIndex())
        self._match_y()
        super()._source_changed()

    def _x_changed(self) -> None:
        self._match_y()
        self.refresh()

    def _match_y(self) -> None:
        """目前的標準值不適合時，改用最先出現的適合的變數；讀值自己通常不是標準值。"""
        x, y, reading = (box.currentData() for box in (self.x, self.y, self.source))
        if x is None or (_paired(x, y) and y.variable is not reading):
            return
        usable = [i for i, pick in enumerate(self._picks) if _paired(x, pick)]
        usable.sort(key=lambda i: self._picks[i].variable is reading)
        self._select(self.y, usable[0] if usable else self.y.currentIndex())

    @staticmethod
    def _select(box: QComboBox, index: int) -> None:
        box.blockSignals(True)
        box.setCurrentIndex(index)
        box.blockSignals(False)

    def _measures(self, pick: Pick | None) -> bool:
        """能否當成校正時的讀值：不是讀值自己、單位可以換算，而且有對應的標準值。"""
        reading = self.source.currentData()
        if pick is None or pick.variable is reading:
            return False
        try:
            reading.matched(pick.variable)
        except LabControlError:
            return False
        return any(_paired(pick, other) and other.variable is not reading for other in self._picks)

    # --- 計算 ---

    def settings(self) -> TableSettings:
        return TableSettings(
            self.x.currentData(),
            self.y.currentData(),
            self.element.currentData(),
            self.method.currentData(),
            self.outside.isChecked(),
        )

    def _task(self, variable: Variable) -> tuple[Callable[[], Outcome], str]:
        settings = self.settings()
        return partial(analyse, variable, settings), program(variable, settings)


def _paired(x: Pick, y: Pick | None) -> bool:
    """是否為同一次校正的兩欄：不同的量，筆數與時刻相同。"""
    if y is None or x.value.name == y.value.name:
        return False
    a, b = x.variable, y.variable
    if a.time is None or b.time is None:
        return a.time is b.time and len(a.values) == len(b.values)
    return np.array_equal(a.time, b.time)
