"""線性代數的對話框。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

from PySide6.QtWidgets import QCheckBox, QComboBox, QFormLayout, QWidget

from labcontrol.analysis.workspace import Variable
from labcontrol.apps.linear_tool import (
    EQUATIONS,
    Kind,
    LinearSettings,
    analyse,
    matches,
    program,
    suggested_kind,
    usable_right_side,
)
from labcontrol.apps.workbench import Outcome
from labcontrol.core.errors import visible
from labcontrol.gui.analysis_dialog import AnalysisDialog, options

_NARROWEST, _WIDEST = 70, 260  # 表格各欄的像素；放不下時捲動，而不是截斷數字


class LinearDialog(AnalysisDialog):
    """``others`` 是可以當成 b 的變數，``together`` 是開啟時選取的，優先使用。"""

    source_title = "矩陣 A"
    settings_width = 340

    def __init__(
        self,
        every: Sequence[Variable],
        chosen: Variable | None = None,
        parent: QWidget | None = None,
        others: Sequence[Variable] = (),
        together: Sequence[Variable] = (),
    ) -> None:
        self._others = [v for v in others if usable_right_side(v)]
        self._together = tuple(together)
        super().__init__("線性代數", every, chosen, parent)

    def _build_settings(self, form: QFormLayout) -> None:
        self.kind = options(Kind, LinearSettings().kind)
        self.b = QComboBox()
        self.b.setToolTip("方程式的右側；有多欄或多個時刻時，各自求解")
        for variable in self._others:
            self.b.addItem(visible(variable.name), variable)
        self.minimum_norm = QCheckBox("取長度最小的解（minimum_norm）")
        self.minimum_norm.setToolTip("資料不足以決定全部的未知數時使用；沒有勾選時不計算，並指出是哪些欄")
        form.addRow("計算", self.kind)
        form.addRow("右側 b", self.b)
        form.addRow("", self.minimum_norm)
        self._opened = False
        self._watch(self.kind, self.b, self.minimum_norm)

    def _show_fields(self) -> None:
        kind = self.kind.currentData()
        self.form.setRowVisible(self.b, kind in EQUATIONS)
        self.form.setRowVisible(self.minimum_norm, kind is Kind.LEAST_SQUARES)

    def _fill(self, titles: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
        super()._fill(titles, rows)
        metrics = self.table.fontMetrics()
        widest = max(
            (metrics.horizontalAdvance(text) for row in (titles, *rows) for text in row), default=0
        )
        width = min(max(widest + 16, _NARROWEST), _WIDEST)
        self.table.horizontalHeader().setMinimumSectionSize(width)

    def _places(self, variable: Variable) -> tuple[tuple[int, ...], ...]:
        return ((),)  # 使用整個矩陣

    def _source_changed(self) -> None:
        """目前的 b 不適合新的 A 時，改用選取的或最先出現的適合的變數。"""
        a = self.source.currentData()
        fitting = [i for i, b in enumerate(self._others) if matches(a, b)]
        if fitting and (not self._opened or not matches(a, self.b.currentData())):
            fitting.sort(key=lambda i: not any(self._others[i] is v for v in self._together))
            self._select(self.b, fitting[0])
        if not self._opened:  # 之後由使用者決定，不自動改變
            self._opened = True
            kind = suggested_kind(a, bool(fitting))
            self._select(self.kind, list(Kind).index(kind))
            self._show_fields()
        super()._source_changed()

    @staticmethod
    def _select(box: QComboBox, index: int) -> None:
        box.blockSignals(True)
        box.setCurrentIndex(index)
        box.blockSignals(False)

    def settings(self) -> LinearSettings:
        kind = self.kind.currentData()
        # 沒有顯示的欄位不影響目前的計算。
        return LinearSettings(
            kind,
            self.b.currentData() if kind in EQUATIONS else None,
            kind is Kind.LEAST_SQUARES and self.minimum_norm.isChecked(),
        )

    def _task(self, variable: Variable) -> tuple[Callable[[], Outcome], str]:
        settings = self.settings()
        return partial(analyse, variable, settings), program(variable, settings)
